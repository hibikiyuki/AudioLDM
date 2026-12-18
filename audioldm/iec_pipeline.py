"""
AudioLDMとIECを統合したパイプライン
"""

import torch
import torch.nn.functional as F
import numpy as np
import soundfile as sf
import torchaudio
from typing import List, Optional, Tuple, Dict
import os
import random

from audioldm.pipeline import build_model, duration_to_latent_t_size
from audioldm.latent_diffusion.ddim import DDIMSampler
from audioldm.audio import wav_to_fbank, TacotronSTFT
from audioldm.utils import default_audioldm_config
from audioldm.iec import (
    AudioGenotype, IECPopulation,
    TransformGenotype, crossover_matrix_uniform, mutate_transform_gaussian,
    LatentZ0Genotype, crossover_z0_slerp, mutate_z0_gaussian, slerp,
    StyleTransferGenotype, crossover_style_transfer, mutate_style_transfer,
    ConditioningGenotype, slerp_conditioning, mutate_conditioning_gaussian,
    mutate_conditioning_micro_slerp, crossover_conditioning_slerp,
    crossover_conditioning_extrapolate, genotype_provenance,
    sample_random_unit_embedding,
    STYLE_WORD_BANK,
)
from audioldm.prompt_pool import PROMPT_POOL, sample_prompts


# 提示する音の大きさの上限（RMS −12 dBFS・A 特性 −16 dB。2026-11-27、study_v10）と下限（A 特性 −40 dB。2026-12-05、study_v12）。
# 中身は audioldm/present_level.py。
# 提示用の音（*_present.wav）だけを下げる。分析に使う全長の音は変えない。3方法・アンケートの音は、どれも
# save_generation_audio の提示用の切り出しを通る
from audioldm.present_level import PRESENT_A_CAP_DB, PRESENT_A_FLOOR_DB, PRESENT_RMS_CAP_DBFS, fit_level  # noqa: E402


class AudioLDM_IEC:
    """
    AudioLDMを用いた対話型進化的音声生成システム
    """
    
    def __init__(
        self,
        model_name: str = "audioldm-s-full-v2",
        ckpt_path: Optional[str] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        population_size: int = 6,
        duration: Optional[float] = None,   # None なら各バックエンドの訓練長
        guidance_scale: Optional[float] = None,   # None なら各バックエンドの既定（backends.DEFAULT_GUIDANCE）
        ddim_steps: int = 200,
        n_candidate_gen_per_text: int = 3,
        ga_mode: str = "latent",
        injection_band: Optional[Tuple[float, float]] = None,
        prompt_pool: Optional[List[str]] = None,
        pool_embeddings: Optional[Dict[str, torch.Tensor]] = None,
        pool_embeddings_path: Optional[str] = None,
        backend: str = "audioldm",
        present_seconds: Optional[float] = None,
        precision: Optional[str] = None,   # None なら各バックエンドの既定（backends.DEFAULT_PRECISION）
    ):
        """
        Args:
            model_name: AudioLDMのモデル名
            ckpt_path: チェックポイントのパス
            device: 使用デバイス
            population_size: 1世代あたりの個体数
            duration: 生成する音声の長さ (秒)
            guidance_scale: ガイダンススケール
            ddim_steps: DDIMサンプリングのステップ数
            precision: 生成の計算精度（"fp32" / "fp16"）。文章の符号化はいつも fp32
            n_candidate_gen_per_text: テキストごとの候補生成数
            ga_mode: "latent" (潜在ノイズGA) または "transform" (変換行列GA)
        """
        self.device = device
        self.population_size = population_size
        # 提示長（秒）。None なら全長を提示する。
        # 生成長は訓練長に固定したまま、聴かせる長さだけを短くするための変数。
        self.present_seconds: Optional[float] = present_seconds
        # 提示用に切り出したファイル → 元の全長ファイル の対応。
        # アウトペインティング等で実音声が必要な場所はここで引き戻す。
        self.presentation_source: Dict[str, str] = {}
        # 提示用の音の大きさの上限・下限（audioldm/present_level.py）と、音量を変えた音の記録（提示用ファイル → かけた dB。下げたら負、上げたら正）
        self.present_rms_cap_dbfs: Optional[float] = PRESENT_RMS_CAP_DBFS
        self.present_a_cap_db: Optional[float] = PRESENT_A_CAP_DB
        self.present_a_floor_db: Optional[float] = PRESENT_A_FLOOR_DB
        self.present_gain_db: Dict[str, float] = {}
        self.guidance_scale = guidance_scale
        self.ddim_steps = ddim_steps
        self.n_candidate_gen_per_text = n_candidate_gen_per_text
        self.ga_mode = ga_mode
        self._shared_base_noise: Optional[torch.Tensor] = None
        self._fn_stft: Optional[TacotronSTFT] = None
        self._style_transfer_sampler: Optional[DDIMSampler] = None
        # conditioning モード用の seed 固定乱数生成器（None の場合はグローバル RNG を使用）
        self._rng: Optional[np.random.Generator] = None
        # initialize_population_conditioning に渡された x_T_seed（履歴記録用）
        self._x_T_seed: Optional[int] = None
        # x_T選択フェーズ（initialize_population_seed_selection）で生成した個体群
        self._seed_selection_population: List[ConditioningGenotype] = []
        # initialize_population_seed_selection に base_embedding (c*) が渡された場合、
        # select_seed_winner で次の conditioning 初期化に引き継ぐための保持変数
        self._seed_selection_base_embedding: Optional[torch.Tensor] = None
        # 初期化フェーズ（per_candidate_c=True）で候補ごとに異なる c を割り当てたか。
        # True の場合、select_seed_winner は勝者自身の embedding を c* として引き継ぐ。
        self._seed_selection_per_candidate_c: bool = False
        # 変異・注入でプールから方向を引くときの類似度帯 (lo, hi)。
        # None なら従来どおりプール全体から一様に引く。
        # 設定すると c* との cos 類似度が帯に入る方向だけを候補にする
        # （オープンキャンパスで確認した第二の課題＝注入が対象ジャンルから逸脱する、への対処）。
        self.injection_band: Optional[Tuple[float, float]] = injection_band
        # プール全体の CLAP embedding キャッシュ（帯の判定に使う。初回のみエンコード）。
        # 事前計算済みの埋め込みを渡せば、初回判定での再エンコード（1,407件で約1分、
        # セッション中の停止として体感される）を回避できる。
        self._pool_embedding_cache: Dict[str, torch.Tensor] = dict(pool_embeddings or {})
        if pool_embeddings:
            print(f"  [プール] 事前計算済み埋め込み {len(pool_embeddings)} 件を読み込みました")
        # 既定の意味方向プール。None なら人手構成の PROMPT_POOL（99語）。
        # scripts/build_semantic_pool.py が生成した MusicCaps 由来のプールを渡せる。
        self.prompt_pool: Optional[List[str]] = prompt_pool
        # initialize_population_conditioning で設定された基準 embedding。
        # evolve_population_conditioning の SLERP B-1/B-2 基準点として世代を通じて保持される
        # （x_TガチャからCLAP-IECに戻った際は c* がここに引き継がれる）
        self._conditioning_c_base: Optional[torch.Tensor] = None
        
        # 生成バックエンドのロード（audioldm / musicldm）。
        # 本手法が要求するのは c と x_T の2入力への独立介入だけなので、
        # その境界だけを抽象化して切り替える（audioldm/backends.py）。
        from audioldm.backends import build_backend

        self.backend_name = (backend or "audioldm").lower()
        self.backend = build_backend(
            backend=self.backend_name, model_name=model_name, device=device,
            duration=duration, guidance_scale=guidance_scale,
            ddim_steps=ddim_steps, ckpt_path=ckpt_path, precision=precision,
        )
        self.duration = self.backend.duration
        self.guidance_scale = self.backend.guidance_scale   # None を渡したときは既定の値に決まっている
        self.precision = self.backend.precision

        # AudioLDM バックエンドのときだけ latent_diffusion を公開する。
        # conditioning モード以外の経路（latent GA / transform GA / スタイル転送 /
        # 長尺生成）は AudioLDM ネイティブのまま動かすため。
        self.latent_diffusion = getattr(self.backend, "latent_diffusion", None)

        # 潜在空間の形状
        self.latent_shape = self.backend.latent_shape

        # 事前計算済みのプール埋め込みを読む。
        # **バックエンド構築後に行う**のが肝で、照合の基準に実際に動いているモデル名
        # （self.backend.model_name）を使える。launcher 側でパスを推測すると、
        # 実モデルを知らないまま別バックエンドの埋め込みを読んでしまう。
        if pool_embeddings_path and not self._pool_embedding_cache:
            import os as _os

            from audioldm.prompt_pool import load_pool_embeddings
            from audioldm.prompt_pool import pool_embeddings_path as _emb_path

            path = _emb_path(pool_embeddings_path, self.backend_name)
            if _os.path.exists(path):
                self._pool_embedding_cache = load_pool_embeddings(
                    path, expect_model=self.backend.model_name)
                print(f"  [プール] 事前計算済み埋め込みを読み込み: {path}"
                      f"（{len(self._pool_embedding_cache)} 件）")
            else:
                print(f"  [プール] ⚠ {path} が無いため、注入帯の初回判定で"
                      f"プール全件のエンコードが走ります（数分かかります）\n"
                      f"    python scripts/build_semantic_pool.py --embed "
                      f"--backend {self.backend_name} で事前計算できます")

        # IEC個体群の初期化
        self.population = IECPopulation(population_size=population_size)
        
        print(f"初期化完了: 個体数={population_size}, 音声長={duration}秒, デバイス={device}, モード={ga_mode}")
        print(f"潜在空間形状: {self.latent_shape}")

    # ------------------------------------------------------------------
    # 共通ヘルパー
    # ------------------------------------------------------------------

    def _get_or_create_base_noise(self, seed: Optional[int] = None) -> torch.Tensor:
        """変換行列モード用の共有ベースノイズを取得・生成する。"""
        if self._shared_base_noise is None:
            if seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(seed)
                self._shared_base_noise = torch.randn(
                    (1,) + self.latent_shape, device=self.device, generator=generator
                )
            else:
                self._shared_base_noise = torch.randn(
                    (1,) + self.latent_shape, device=self.device
                )
            print(f"ベースノイズを生成しました (seed={seed})")
        return self._shared_base_noise

    def _sample_audio(
        self,
        x_T: torch.Tensor,
        text: str = "",
        unconditional_guidance_scale: Optional[float] = None,
        ddim_eta: float = 0.0,
    ) -> np.ndarray:
        """x_T とテキストから音声波形を生成する共通ルーチン。"""
        return self._sample_audio_batch([x_T], text=text,
                                        unconditional_guidance_scale=unconditional_guidance_scale,
                                        ddim_eta=ddim_eta)[0]

    def _sample_audio_batch(
        self,
        x_T_list: List[torch.Tensor],
        text: str = "",
        unconditional_guidance_scale: Optional[float] = None,
        ddim_eta: float = 0.0,
    ) -> List[np.ndarray]:
        """複数のx_Tをバッチ処理して音声波形リストを返す。テキスト条件・DDIMは1回だけ実行。"""
        if unconditional_guidance_scale is None:
            unconditional_guidance_scale = self.guidance_scale

        n = len(x_T_list)

        with self.latent_diffusion.ema_scope("IEC Generation"):
            with torch.no_grad():
                if text:
                    c_single = self.latent_diffusion.cond_stage_model([text, text])
                    c_single = c_single[0:1]
                else:
                    c_single = self.latent_diffusion.cond_stage_model([" ", " "])
                    c_single = c_single[0:1]

                c = torch.cat([c_single] * n, dim=0)

                uc = (
                    self.latent_diffusion.cond_stage_model.get_unconditional_condition(n)
                    if unconditional_guidance_scale != 1.0
                    else None
                )

                x_T_batch = torch.cat(x_T_list, dim=0)

                samples, _ = self.latent_diffusion.sample_log(
                    cond=c,
                    batch_size=n,
                    ddim=True,
                    ddim_steps=self.ddim_steps,
                    eta=ddim_eta,
                    unconditional_guidance_scale=unconditional_guidance_scale,
                    unconditional_conditioning=uc,
                    x_T=x_T_batch,
                )

                if torch.max(torch.abs(samples)) > 1e2:
                    samples = torch.clip(samples, min=-10, max=10)

                mel = self.latent_diffusion.decode_first_stage(samples)
                waveform_batch = self.latent_diffusion.mel_spectrogram_to_waveform(mel)

        return [waveform_batch[i:i+1] for i in range(n)]

    def _generate_audio_from_any_genotype(
        self,
        genotype,
        text: str = "",
        unconditional_guidance_scale: Optional[float] = None,
        ddim_eta: float = 0.0,
    ) -> np.ndarray:
        """AudioGenotype / TransformGenotype / LatentZ0Genotype / ConditioningGenotype を問わず音声を生成するディスパッチャ。"""
        if isinstance(genotype, ConditioningGenotype):
            return self._generate_audio_from_conditioning_genotype(genotype)
        if isinstance(genotype, LatentZ0Genotype):
            return self._generate_audio_from_z0_genotype(genotype)
        if isinstance(genotype, TransformGenotype):
            return self._generate_audio_from_transform_genotype(
                genotype, text=text,
                unconditional_guidance_scale=unconditional_guidance_scale,
                ddim_eta=ddim_eta,
            )
        return self._generate_audio_from_genotype(
            genotype, text=text,
            unconditional_guidance_scale=unconditional_guidance_scale,
            ddim_eta=ddim_eta,
        )

    # ------------------------------------------------------------------
    # 潜在ノイズ GA（既存モード）
    # ------------------------------------------------------------------

    def _generate_audio_from_genotype(
        self,
        genotype: AudioGenotype,
        text: str = "",
        unconditional_guidance_scale: Optional[float] = None,
        ddim_eta: float = 0.0
    ) -> np.ndarray:
        """
        遺伝子型から音声を生成
        
        Args:
            genotype: 音声遺伝子型（潜在ベクトルを含む）
            text: プロンプトテキスト
            unconditional_guidance_scale: ガイダンススケール
            ddim_eta: DDIMサンプリングのeta（確率性を制御）
        
        Returns:
            生成された音声波形 (numpy array)
        """
        if genotype.seed is not None:
            torch.manual_seed(genotype.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(genotype.seed)
            np.random.seed(genotype.seed % (2**32))

        x_T = genotype.latent_noise.to(self.device)
        return self._sample_audio(x_T, text=text,
                                  unconditional_guidance_scale=unconditional_guidance_scale,
                                  ddim_eta=ddim_eta)

    # ------------------------------------------------------------------
    # 変換行列 GA（新モード）
    # ------------------------------------------------------------------

    def _generate_audio_from_transform_genotype(
        self,
        genotype: TransformGenotype,
        text: str = "",
        unconditional_guidance_scale: Optional[float] = None,
        ddim_eta: float = 0.0,
    ) -> np.ndarray:
        """変換行列遺伝子型から音声を生成する。"""
        x_T = genotype.get_transformed_noise().to(self.device)
        return self._sample_audio(x_T, text=text,
                                  unconditional_guidance_scale=unconditional_guidance_scale,
                                  ddim_eta=ddim_eta)

    def initialize_population_transform(
        self,
        prompt: Optional[str] = None,
        base_noise_seed: Optional[int] = None,
    ) -> List[Tuple[TransformGenotype, np.ndarray]]:
        """
        変換行列モードで初期個体群を生成する。

        各個体の変換行列は N(0, I) からサンプルした C×C 行列で初期化する（論文 Sec. C.1 に準拠）。
        ベースノイズ z_T はセッション全体で共有される。
        """
        print(f"[変換行列モード] 第{self.population.generation_number}世代を生成中...")
        if prompt is None:
            prompt = ""

        base_noise = self._get_or_create_base_noise(seed=base_noise_seed)
        C = self.latent_shape[0]

        genotypes: List[TransformGenotype] = []
        for _ in range(self.population_size):
            seed = np.random.randint(0, 2**32 - 1)
            torch.manual_seed(seed)
            M = torch.randn(C, C, device=self.device)  # N(0,I) → QR → ランダム直交行列 (論文準拠)

            g = TransformGenotype(
                transform_matrix=M,
                base_noise=base_noise,
                seed=seed,
                metadata={
                    "ga_mode": "transform",
                    "initialization": "random_gaussian",
                    "prompt": prompt,
                    "base_noise_seed": base_noise_seed,
                }
            )
            g.generation = self.population.generation_number
            genotypes.append(g)

        self.population.current_generation = genotypes
        self.population.history.append([g.clone() for g in genotypes])

        x_T_list = [g.get_transformed_noise().to(self.device) for g in genotypes]
        waveforms = self._sample_audio_batch(x_T_list, text=prompt)
        return list(zip(genotypes, waveforms))

    def evolve_population_transform(
        self,
        selected_indices: List[int],
        mutation_strength: float = 0.1,
        elite_count: int = 1,
    ) -> List[Tuple[TransformGenotype, np.ndarray]]:
        """
        変換行列モードで次世代を生成する。

        交叉: uniform crossover（論文 Sec. B.3, B.5 に準拠）
        突然変異: 行列にガウスノイズを加算（σ = mutation_strength）
        """
        print(f"\n[変換行列モード] 第{self.population.generation_number + 1}世代を生成中...")
        if not selected_indices:
            raise ValueError("少なくとも1つの個体を選択してください")

        selected = [self.population.current_generation[i] for i in selected_indices]
        prompt = selected[0].metadata.get("prompt", "")

        next_gen: List[TransformGenotype] = []

        for i in range(min(elite_count, len(selected))):
            elite = selected[i].clone()
            elite.generation = self.population.generation_number + 1
            elite.metadata["elite"] = True
            elite.metadata["elite_parent_pop_index"] = selected_indices[i]
            next_gen.append(elite)

        while len(next_gen) < self.population_size:
            if len(selected) == 1:
                child = mutate_transform_gaussian(selected[0], mutation_strength)
                child.metadata["parent_pop_index"] = selected_indices[0]
            else:
                pair_idx = np.random.choice(len(selected), size=2, replace=False)
                p1, p2 = selected[pair_idx[0]], selected[pair_idx[1]]
                child = crossover_matrix_uniform(p1, p2)  # uniform crossover (論文 Sec. B.3, B.5)
                crossover_p = child.metadata.get("crossover_p", 0.5)
                child = mutate_transform_gaussian(child, mutation_strength)
                child.metadata.update({
                    "operation": "crossover_then_mutate",
                    "crossover_type": "uniform",
                    "crossover_parent1_pop_index": selected_indices[pair_idx[0]],
                    "crossover_parent2_pop_index": selected_indices[pair_idx[1]],
                    "crossover_parent1_seed": p1.seed,
                    "crossover_parent2_seed": p2.seed,
                    "crossover_p": crossover_p,
                })

            child.generation = self.population.generation_number + 1
            child.metadata["prompt"] = prompt
            next_gen.append(child)

        self.population.generation_number += 1
        self.population.current_generation = next_gen[:self.population_size]
        self.population.history.append([g.clone() for g in self.population.current_generation])

        genotypes = self.population.current_generation
        x_T_list = [g.get_transformed_noise().to(self.device) for g in genotypes]
        waveforms = self._sample_audio_batch(x_T_list, text=prompt)
        return list(zip(genotypes, waveforms))

    # ------------------------------------------------------------------
    # z_0 GA（新モード: DDIM逆拡散で得られた潜在表現を個体とする）
    # ------------------------------------------------------------------

    def _sample_z0_batch(
        self,
        x_T_list: List[torch.Tensor],
        text: str = "",
        unconditional_guidance_scale: Optional[float] = None,
        ddim_eta: float = 0.0,
    ) -> List[torch.Tensor]:
        """複数の z_T から DDIM で z_0 をバッチ生成し、z_0 テンソルのリストを返す。"""
        if unconditional_guidance_scale is None:
            unconditional_guidance_scale = self.guidance_scale
        n = len(x_T_list)
        with self.latent_diffusion.ema_scope("Z0 DDIM Sampling"):
            with torch.no_grad():
                if text:
                    c_single = self.latent_diffusion.cond_stage_model([text, text])[0:1]
                else:
                    c_single = self.latent_diffusion.cond_stage_model([" ", " "])[0:1]
                c = torch.cat([c_single] * n, dim=0)
                uc = (
                    self.latent_diffusion.cond_stage_model.get_unconditional_condition(n)
                    if unconditional_guidance_scale != 1.0 else None
                )
                x_T_batch = torch.cat(x_T_list, dim=0)
                samples, _ = self.latent_diffusion.sample_log(
                    cond=c, batch_size=n, ddim=True,
                    ddim_steps=self.ddim_steps, eta=ddim_eta,
                    unconditional_guidance_scale=unconditional_guidance_scale,
                    unconditional_conditioning=uc, x_T=x_T_batch,
                )
        return [samples[i:i+1] for i in range(n)]

    def _decode_z0_to_audio(self, z0: torch.Tensor) -> np.ndarray:
        """z_0 を VAE デコードして音声波形を返す（DDIM 不要）。"""
        with self.latent_diffusion.ema_scope("Z0 Decode"):
            with torch.no_grad():
                if torch.max(torch.abs(z0)) > 1e2:
                    z0 = torch.clip(z0, min=-10, max=10)
                mel = self.latent_diffusion.decode_first_stage(z0)
                waveform = self.latent_diffusion.mel_spectrogram_to_waveform(mel)
        return waveform[0:1]

    def _decode_z0_batch(self, z0_list: List[torch.Tensor]) -> List[np.ndarray]:
        """複数の z_0 をバッチ VAE デコードして音声波形リストを返す。"""
        with self.latent_diffusion.ema_scope("Z0 Batch Decode"):
            with torch.no_grad():
                z0_batch = torch.cat(z0_list, dim=0)
                if torch.max(torch.abs(z0_batch)) > 1e2:
                    z0_batch = torch.clip(z0_batch, min=-10, max=10)
                mel = self.latent_diffusion.decode_first_stage(z0_batch)
                waveform_batch = self.latent_diffusion.mel_spectrogram_to_waveform(mel)
        n = len(z0_list)
        return [waveform_batch[i:i+1] for i in range(n)]

    def _generate_audio_from_z0_genotype(self, genotype: LatentZ0Genotype) -> np.ndarray:
        """z_0 を直接 VAE デコードして音声生成（DDIM 不要）。"""
        return self._decode_z0_to_audio(genotype.z0.to(self.device))

    def _sdedit_refine_z0_batch(
        self,
        z0_list: List[torch.Tensor],
        text: str = "",
        noise_strength: float = 0.2,
        unconditional_guidance_scale: Optional[float] = None,
    ) -> List[torch.Tensor]:
        """方針A: z0 → z_t（順拡散）→ z0_refined（DDIM逆拡散）。

        交叉で得られたz0を拡散モデルの多様体へ投影して音質を改善する。
        noise_strength が大きいほど多様体への投影が強いが親の特徴が薄れる。
        """
        if unconditional_guidance_scale is None:
            unconditional_guidance_scale = self.guidance_scale
        n = len(z0_list)
        noise_steps = max(1, int(noise_strength * self.ddim_steps))

        with self.latent_diffusion.ema_scope("SDEdit Refine"):
            with torch.no_grad():
                sampler = DDIMSampler(self.latent_diffusion)
                sampler.make_schedule(ddim_num_steps=self.ddim_steps, ddim_eta=0.0, verbose=False)

                if text:
                    c_single = self.latent_diffusion.cond_stage_model([text, text])[0:1]
                else:
                    c_single = self.latent_diffusion.cond_stage_model([" ", " "])[0:1]
                c = torch.cat([c_single] * n, dim=0)
                uc = (
                    self.latent_diffusion.cond_stage_model.get_unconditional_condition(n)
                    if unconditional_guidance_scale != 1.0 else None
                )

                z0_batch = torch.cat(z0_list, dim=0)
                t = torch.full((n,), noise_steps - 1, dtype=torch.long, device=self.device)

                z_t_batch = sampler.stochastic_encode(z0_batch, t)
                z0_refined_batch = sampler.decode(
                    z_t_batch, c, t_start=noise_steps,
                    unconditional_guidance_scale=unconditional_guidance_scale,
                    unconditional_conditioning=uc,
                )
        return [z0_refined_batch[i:i+1] for i in range(n)]

    # ------------------------------------------------------------------
    # スタイル転送ヘルパー
    # ------------------------------------------------------------------

    def _get_stft_instance(self) -> TacotronSTFT:
        """TacotronSTFT インスタンスを遅延生成してキャッシュする。"""
        if self._fn_stft is None:
            config = default_audioldm_config()
            pp = config["preprocessing"]
            self._fn_stft = TacotronSTFT(
                pp["stft"]["filter_length"],
                pp["stft"]["hop_length"],
                pp["stft"]["win_length"],
                pp["mel"]["n_mel_channels"],
                pp["audio"]["sampling_rate"],
                pp["mel"]["mel_fmin"],
                pp["mel"]["mel_fmax"],
            )
        return self._fn_stft

    def _get_style_transfer_sampler(self) -> DDIMSampler:
        """SDEdit 用 DDIMSampler をキャッシュして返す。"""
        if self._style_transfer_sampler is None:
            sampler = DDIMSampler(self.latent_diffusion)
            sampler.make_schedule(
                ddim_num_steps=self.ddim_steps, ddim_eta=0.0, verbose=False)
            self._style_transfer_sampler = sampler
        return self._style_transfer_sampler

    def _load_waveform_for_clap(self, audio_path: str) -> torch.Tensor:
        """WAV ファイルを 16kHz モノラルに読み込み (bs=1, t_samples) テンソルを返す。

        CLAP forward() は (bs, t) を期待する (_random_mute コメント参照)。
        batch_to_list 後に (t,) の 1D テンソルになり get_audio_features に渡る。
        """
        waveform, sr = torchaudio.load(audio_path)
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(0, keepdim=True)
        waveform = waveform / (waveform.abs().max() + 1e-8) * 0.5
        return waveform.float()  # (1, t)

    def encode_audio_to_z0(self, audio_path: str) -> torch.Tensor:
        """WAV ファイルを mel 変換 → VAE エンコードして z0 潜在表現を返す。

        pipeline.style_transfer() の lines 204-213 と同じパターン。
        Returns:
            z0: shape (1, C, T, F) on self.device
        """
        fn_stft = self._get_stft_instance()
        mel, _, _ = wav_to_fbank(
            audio_path,
            target_length=int(self.duration * 102.4),
            fn_STFT=fn_stft,
        )
        mel = mel.unsqueeze(0).unsqueeze(0).to(self.device)
        with self.latent_diffusion.ema_scope("Encode Audio"):
            with torch.no_grad():
                z0 = self.latent_diffusion.get_first_stage_encoding(
                    self.latent_diffusion.encode_first_stage(mel)
                )
        if torch.max(torch.abs(z0)) > 1e2:
            z0 = torch.clip(z0, -10, 10)
        return z0.detach()

    def rank_style_words(
        self,
        audio_path: str,
        style_words: Optional[List[str]] = None,
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """音声Bに対する CLAP コサイン類似度でスタイル語を降順にランキングする。

        Returns:
            [(word, score), ...] 長さ top_k のリスト（降順ソート済み）
        """
        words = style_words if style_words is not None else STYLE_WORD_BANK
        waveform = self._load_waveform_for_clap(audio_path).to(self.device)

        cond = self.latent_diffusion.cond_stage_model
        orig_prob = cond.unconditional_prob
        cond.unconditional_prob = 0.0
        try:
            with torch.no_grad():
                cond.embed_mode = "audio"
                audio_emb = cond(waveform).squeeze(1)  # (1, 512)
                cond.embed_mode = "text"
                text_emb = cond(words).squeeze(1)      # (N, 512)
                sims = F.cosine_similarity(
                    audio_emb.expand(len(words), -1), text_emb, dim=1
                )
        finally:
            cond.embed_mode = "text"
            cond.unconditional_prob = orig_prob

        ranked = sorted(zip(words, sims.cpu().tolist()), key=lambda x: -x[1])
        return ranked[:top_k]

    def rank_differential_style_words(
        self,
        audio_b_path: str,
        audio_a_path: str,
        style_words: Optional[List[str]] = None,
        top_k: int = 5,
        pool_size: int = 10,
    ) -> List[Tuple[str, float]]:
        """B の Top-pool_size スタイル語から A の Top-pool_size スタイル語を除いた B 固有語。

        集合差分: B のトップリストに含まれ A のトップリストに含まれない語を返す。
        両親で共通して高い語（mysterious, ambient 等）は除外され B 固有のシグナルだけが残る。

        Returns:
            [(word, score_b), ...] top_k 件（B スコア降順）
        """
        words = style_words if style_words is not None else STYLE_WORD_BANK
        waveform_a = self._load_waveform_for_clap(audio_a_path).to(self.device)
        waveform_b = self._load_waveform_for_clap(audio_b_path).to(self.device)

        cond = self.latent_diffusion.cond_stage_model
        orig_prob = cond.unconditional_prob
        cond.unconditional_prob = 0.0
        try:
            with torch.no_grad():
                cond.embed_mode = "audio"
                audio_emb_a = cond(waveform_a).squeeze(1)
                audio_emb_b = cond(waveform_b).squeeze(1)
                cond.embed_mode = "text"
                text_emb = cond(words).squeeze(1)
                sims_a = F.cosine_similarity(
                    audio_emb_a.expand(len(words), -1), text_emb, dim=1).cpu().tolist()
                sims_b = F.cosine_similarity(
                    audio_emb_b.expand(len(words), -1), text_emb, dim=1).cpu().tolist()
        finally:
            cond.embed_mode = "text"
            cond.unconditional_prob = orig_prob

        top_b = sorted(zip(words, sims_b), key=lambda x: -x[1])[:pool_size]
        top_a_words = {w for w, _ in sorted(zip(words, sims_a), key=lambda x: -x[1])[:pool_size]}
        exclusive_b = [(w, s) for w, s in top_b if w not in top_a_words]
        return exclusive_b[:top_k]

    def build_style_prompt(
        self,
        base_prompt: str,
        ranked_words: List[Tuple[str, float]],
    ) -> str:
        """ベースプロンプト + スタイル語を結合して合成プロンプトを生成する。"""
        words_str = ", ".join(w for w, _ in ranked_words)
        if base_prompt.strip():
            return f"{base_prompt.strip()}, {words_str}"
        return words_str

    def _sdedit_single(
        self,
        sampler: DDIMSampler,
        z0: torch.Tensor,
        style_prompt: str,
        noise_steps: int,
        guidance_scale: float,
    ) -> torch.Tensor:
        """z0 に noise_steps 分の順拡散を加え、style_prompt で逆拡散する (SDEdit)。"""
        t = torch.full((1,), noise_steps - 1, dtype=torch.long, device=self.device)
        c_single = self.latent_diffusion.cond_stage_model([style_prompt, style_prompt])[0:1]
        uc = (
            self.latent_diffusion.cond_stage_model.get_unconditional_condition(1)
            if guidance_scale != 1.0 else None
        )
        z_t = sampler.stochastic_encode(z0, t)
        z0_out = sampler.decode(
            z_t, c_single, t_start=noise_steps,
            unconditional_guidance_scale=guidance_scale,
            unconditional_conditioning=uc,
        )
        return z0_out

    def generate_style_transfer_audio_batch(
        self,
        genotypes: List[StyleTransferGenotype],
    ) -> List[np.ndarray]:
        """StyleTransferGenotype のリストから SDEdit で音声を生成する。

        各個体の noise_strength / guidance_scale / seed / mask_start / mask_end を尊重して
        per-individual に SDEdit を実行する。
        """
        sampler = self._get_style_transfer_sampler()
        waveforms = []

        with self.latent_diffusion.ema_scope("StyleTransfer Generation"):
            with torch.no_grad():
                for g in genotypes:
                    torch.manual_seed(g.seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed(g.seed)

                    noise_steps = max(1, int(g.noise_strength * self.ddim_steps))
                    z0 = g.z0_content.to(self.device)
                    T = z0.shape[2]

                    if g.mask_start > 0.0 or g.mask_end < 1.0:
                        ts = int(g.mask_start * T)
                        te = max(ts + 1, int(g.mask_end * T))
                        z0_slice = z0[:, :, ts:te, :]
                        slice_T = z0_slice.shape[2]
                        pad_factor = 16
                        pad_to = ((slice_T + pad_factor - 1) // pad_factor) * pad_factor
                        if pad_to != slice_T:
                            z0_slice = F.pad(z0_slice, (0, 0, 0, pad_to - slice_T))
                        z0_slice_refined = self._sdedit_single(
                            sampler, z0_slice, g.style_prompt, noise_steps, g.guidance_scale)
                        z0_slice_refined = z0_slice_refined[:, :, :slice_T, :]
                        z0_out = z0.clone()
                        z0_out[:, :, ts:te, :] = z0_slice_refined
                    else:
                        z0_out = self._sdedit_single(
                            sampler, z0, g.style_prompt, noise_steps, g.guidance_scale)

                    waveforms.append(self._decode_z0_to_audio(z0_out))

        return waveforms

    def _crossover_z0_via_zt_batch(
        self,
        parent_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
        alphas: List[float],
        text: str = "",
        noise_strength: float = 0.2,
        unconditional_guidance_scale: Optional[float] = None,
    ) -> List[torch.Tensor]:
        """方針B: 両親を同一ノイズでz_t空間へ変換 → SLERP → DDIM逆拡散。

        同一ノイズを使うことで z_t = sqrt(α)*z0 + sqrt(1-α)*ε の z0 部分だけが
        異なる状態を作り、z_t 空間での SLERP が有意義になる。
        """
        if unconditional_guidance_scale is None:
            unconditional_guidance_scale = self.guidance_scale
        n = len(parent_pairs)
        noise_steps = max(1, int(noise_strength * self.ddim_steps))

        with self.latent_diffusion.ema_scope("ZT Crossover"):
            with torch.no_grad():
                sampler = DDIMSampler(self.latent_diffusion)
                sampler.make_schedule(ddim_num_steps=self.ddim_steps, ddim_eta=0.0, verbose=False)

                if text:
                    c_single = self.latent_diffusion.cond_stage_model([text, text])[0:1]
                else:
                    c_single = self.latent_diffusion.cond_stage_model([" ", " "])[0:1]
                c = torch.cat([c_single] * n, dim=0)
                uc = (
                    self.latent_diffusion.cond_stage_model.get_unconditional_condition(n)
                    if unconditional_guidance_scale != 1.0 else None
                )

                z_t_children = []
                t = torch.full((1,), noise_steps - 1, dtype=torch.long, device=self.device)
                for (z0_p1, z0_p2), alpha in zip(parent_pairs, alphas):
                    noise = torch.randn_like(z0_p1)
                    z_t_p1 = sampler.stochastic_encode(z0_p1, t, noise=noise)
                    z_t_p2 = sampler.stochastic_encode(z0_p2, t, noise=noise)
                    z_t_child = slerp(z_t_p1, z_t_p2, alpha)
                    z_t_children.append(z_t_child)

                z_t_batch = torch.cat(z_t_children, dim=0)
                z0_batch = sampler.decode(
                    z_t_batch, c, t_start=noise_steps,
                    unconditional_guidance_scale=unconditional_guidance_scale,
                    unconditional_conditioning=uc,
                )
        return [z0_batch[i:i+1] for i in range(n)]

    # ------------------------------------------------------------------
    # Conditioning Vector GA
    # ------------------------------------------------------------------

    # B-2 SLERP 用のデフォルトプロンプトプール
    def _encode_text_single(self, prompt: str) -> torch.Tensor:
        """テキストを CLAP text embedding (1, 1, 512) に変換する（バックエンド経由）。"""
        return self.backend.encode_text(prompt)

    def compute_clap_audio_text_similarity(self, waveform: np.ndarray, text: str) -> float:
        """生成音声とプロンプトの CLAP コサイン類似度（自己整合スコア）を計算する。

        AudioLDM が生成した音声に、指定プロンプトの意味がどれだけ反映されているかの
        代理指標。プロンプトプールの事前評価・フィルタリングに使用する。

        Args:
            waveform: _sample_audio / _sample_audio_batch の出力形式
                (1, samples) または (1, 1, samples)。
            text: 評価対象のプロンプト文字列。
        """
        wf = torch.as_tensor(waveform, device=self.device).float()
        if wf.dim() == 3:
            wf = wf.squeeze(1)  # (1, samples)
        wf = wf / (wf.abs().max() + 1e-8) * 0.5

        cond = self.latent_diffusion.cond_stage_model
        orig_mode = cond.embed_mode
        orig_prob = cond.unconditional_prob
        cond.unconditional_prob = 0.0
        try:
            with torch.no_grad():
                cond.embed_mode = "audio"
                audio_emb = cond(wf).squeeze(1)  # (1, 512)
            text_emb = self._encode_text_single(text).squeeze(1)  # (1, 512)
            sim = F.cosine_similarity(audio_emb, text_emb, dim=1)
        finally:
            cond.embed_mode = orig_mode
            cond.unconditional_prob = orig_prob
        return float(sim.item())

    def _generate_audio_from_conditioning_genotype(
        self, genotype: ConditioningGenotype
    ) -> np.ndarray:
        """ConditioningGenotype (CLAP embedding + 固定 x_T) から音声を生成する。"""
        cond = genotype.embedding.to(self.device)   # (1, 1, 512)
        x_T = genotype.x_T.to(self.device)          # (1, C, T, F)
        with self.latent_diffusion.ema_scope("Conditioning Genotype"):
            with torch.no_grad():
                uc = self.latent_diffusion.cond_stage_model.get_unconditional_condition(1)
                samples, _ = self.latent_diffusion.sample_log(
                    cond=cond,
                    batch_size=1,
                    ddim=True,
                    ddim_steps=self.ddim_steps,
                    eta=0.0,
                    unconditional_guidance_scale=self.guidance_scale,
                    unconditional_conditioning=uc,
                    x_T=x_T,
                )
                if torch.max(torch.abs(samples)) > 1e2:
                    samples = torch.clip(samples, min=-10, max=10)
                mel = self.latent_diffusion.decode_first_stage(samples)
                wf = self.latent_diffusion.mel_spectrogram_to_waveform(mel)
        return wf[0:1]

    def generate_long_audio_from_conditioning_genotype(
        self,
        genotype: "ConditioningGenotype",
        duration: float,
        audio_path: Optional[str] = None,
    ) -> np.ndarray:
        """選択した個体の CLAP 埋め込みを使い、任意の長さで音声を再生成する。

        audio_path が指定された場合はアウトペインティング:
          - 元音声を VAE エンコードして z0 を取得し、先頭 base_t フレームをマスクで固定
          - 残りを DDIM で自由生成する（各ステップで mask 領域を q_sample(z0,t) で上書き）
          - 結果: 先頭 base_t フレームが元音声と完全一致し、以降は自然に続く延長音声

        audio_path が None の場合は seed ベースの決定論的生成にフォールバック。
        latent_t_size を一時的に書き換えて生成後に元に戻す。
        """
        new_t = duration_to_latent_t_size(duration)
        old_t = self.latent_diffusion.latent_t_size
        C, base_t, F = self.latent_shape
        self.latent_diffusion.latent_t_size = new_t
        try:
            cond = genotype.embedding.to(self.device)

            # --- x_T: seed から決定論的生成（先頭 base_t が固定 x_T と一致） ---
            if self._x_T_seed is not None:
                gen = torch.Generator(device=self.device).manual_seed(int(self._x_T_seed))
                x_T_base = torch.randn((1, C, base_t, F), device=self.device, generator=gen)
                if new_t > base_t:
                    x_T_ext = torch.randn(
                        (1, C, new_t - base_t, F), device=self.device, generator=gen)
                    x_T = torch.cat([x_T_base, x_T_ext], dim=2)
                else:
                    x_T = x_T_base[:, :, :new_t, :]
            else:
                x_T = torch.randn((1, C, new_t, F), device=self.device)

            # --- アウトペインティング: 元音声の z0 を先頭に固定 ---
            mask = None
            x0 = None
            if audio_path is not None and new_t > base_t:
                # encode_audio_to_z0 は self.duration 基準でエンコードするため、
                # latent_t_size を new_t に書き換えた後でも base_t の z0 が返る
                z0_short = self.encode_audio_to_z0(audio_path)   # (1, C, base_t, F)
                pad = torch.zeros(1, C, new_t - base_t, F, device=self.device)
                x0 = torch.cat([z0_short, pad], dim=2)            # (1, C, new_t, F)
                mask = torch.zeros(1, 1, new_t, F, device=self.device)
                mask[:, :, :base_t, :] = 1.0                      # 先頭を固定

            with self.latent_diffusion.ema_scope("Long Audio"):
                with torch.no_grad():
                    uc = self.latent_diffusion.cond_stage_model.get_unconditional_condition(1)
                    samples, _ = self.latent_diffusion.sample_log(
                        cond=cond,
                        batch_size=1,
                        ddim=True,
                        ddim_steps=self.ddim_steps,
                        eta=0.0,
                        unconditional_guidance_scale=self.guidance_scale,
                        unconditional_conditioning=uc,
                        x_T=x_T,
                        mask=mask,
                        x0=x0,
                    )
                    if torch.max(torch.abs(samples)) > 1e2:
                        samples = torch.clip(samples, min=-10, max=10)
                    mel = self.latent_diffusion.decode_first_stage(samples)
                    wf = self.latent_diffusion.mel_spectrogram_to_waveform(mel)
            return wf[0:1]
        finally:
            self.latent_diffusion.latent_t_size = old_t

    def _compute_centroid_stability(
        self,
        embeddings_prev: List[torch.Tensor],
        embeddings_curr: List[torch.Tensor],
    ) -> float:
        """選択個体の重心の世代間コサイン距離を返す。

        値が小さいほど重心が安定（収束）している。閾値 ε=0.01 以下で収束警告。
        """
        centroid_prev = torch.stack([e.float().flatten() for e in embeddings_prev]).mean(0)
        centroid_curr = torch.stack([e.float().flatten() for e in embeddings_curr]).mean(0)
        sim = F.cosine_similarity(centroid_prev.unsqueeze(0), centroid_curr.unsqueeze(0)).item()
        return float(1.0 - sim)

    def _compute_population_diversity(
        self,
        embeddings: List[torch.Tensor],
    ) -> float:
        """集団内の平均ペアワイズ余弦距離を返す。

        値が小さいほど集団が均質（多様性消失）。閾値 δ=0.05 以下で多様性消失警告。
        """
        vecs = [e.float().flatten() for e in embeddings]
        dists = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                sim = F.cosine_similarity(vecs[i].unsqueeze(0), vecs[j].unsqueeze(0)).item()
                dists.append(1.0 - sim)
        return float(np.mean(dists)) if dists else 0.0

    def _compute_conditioning_convergence(
        self,
        selected: List[ConditioningGenotype],
        centroid_eps: float = 0.01,
        diversity_delta: float = 0.05,
    ) -> Dict:
        """選択個体の収束状態を計算し、警告フラグと指標を辞書で返す。

        convergence_history に記録し、2世代連続で重心安定なら centroid_converged=True。
        """
        curr_embeddings = [g.embedding for g in self.population.current_generation]
        diversity = self._compute_population_diversity(curr_embeddings)

        centroid_dist = None
        if hasattr(self, "_prev_selected_embeddings") and self._prev_selected_embeddings:
            centroid_dist = self._compute_centroid_stability(
                self._prev_selected_embeddings,
                [g.embedding for g in selected],
            )
        self._prev_selected_embeddings = [g.embedding.clone() for g in selected]

        centroid_stable = centroid_dist is not None and centroid_dist < centroid_eps
        diversity_low = diversity < diversity_delta

        # 連続収束カウント
        if not hasattr(self, "_centroid_stable_streak"):
            self._centroid_stable_streak = 0
        if centroid_stable:
            self._centroid_stable_streak += 1
        else:
            self._centroid_stable_streak = 0

        info = {
            "generation": self.population.generation_number,
            "centroid_dist": centroid_dist,
            "diversity": diversity,
            "centroid_stable": centroid_stable,
            "centroid_stable_streak": self._centroid_stable_streak,
            "diversity_low": diversity_low,
            "centroid_converged": self._centroid_stable_streak >= 2,
        }

        if not hasattr(self.population, "convergence_history"):
            self.population.convergence_history = []
        self.population.convergence_history.append(info)

        return info

    def _make_inpaint_mask(
        self, n: int, x0_ref: torch.Tensor, regen_start: float, regen_end: float
    ) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        """区間インペインティング用の (x0, mask, t_start, t_end) を構築する。

        時間軸の区間 [regen_start, regen_end]（潜在フレーム長 T に対する比率）を
        再生成し、それ以外を x0_ref で固定するマスクを返す。
        本家 generate_sample_masked の time_mask_ratio_start_and_end と同じ規約で、
        1つの区間指定だけで3パターンを表現できる:
          - 先頭固定  : [0.5, 1.0]  → 後半を再生成（両端のうち左だけ固定）
          - 中間塗り  : [0.3, 0.7]  → 中間を再生成（両端が固定される）
          - 末尾固定  : [0.0, 0.5]  → 前半を再生成

        mask==1 の領域が x0 から固定され、mask==0 の領域が自由に生成される
        （ddim_sampling が毎ステップ img_orig*mask + (1-mask)*img でブレンドする）。
        q_sample(x0, ts) は ts が (n,) なので x0 もバッチ n を必要とする。
        """
        C, _, F = self.latent_shape
        T = self.latent_diffusion.latent_t_size
        t_start = max(0, min(int(regen_start * T), T - 1))
        # 最低1フレームは再生成する（区間が潰れるのを防ぐ）
        t_end = max(t_start + 1, min(int(regen_end * T), T))

        x0 = x0_ref.to(self.device).expand(n, -1, -1, -1).contiguous()
        mask = torch.ones(n, 1, T, F, device=self.device)
        mask[:, :, t_start:t_end, :] = 0.0   # この区間を再生成
        return x0, mask, t_start, t_end

    def _generate_audio_batch_conditioning(
        self,
        genotypes: List[ConditioningGenotype],
        inpaint_x0: Optional[torch.Tensor] = None,
        regen_start: Optional[float] = None,
        regen_end: Optional[float] = None,
    ) -> List[np.ndarray]:
        """ConditioningGenotype のバッチを一括処理する（個体ごとの x_T を使用）。

        inpaint_x0 が指定された場合は区間インペインティングを行う: 時間軸の区間
        [regen_start, regen_end] だけを再生成し、それ以外を inpaint_x0 で固定する。
        全個体が固定領域を共有しつつ再生成区間が分岐する「似てるけど少し違う」候補群になる。
        音質を左右する主因は「どこを塗るか」ではなく「どれだけ塗るか」。再生成区間を
        狭くするほど元に近くなる（対照実験では、再生成量を揃えると中間/端の優劣は無し）。

        注意: 固定領域は知覚的にはほぼ一致するが、ビット単位では一致しない。
        マスクブレンドは毎ステップ q_sample() で新しいノイズを引き、さらに
        ブレンド後に最終ステップの UNet 更新が入るため。

        生成された潜在は各個体の .z0 にキャッシュされ、後続のバリエーション
        ガチャの参照 x0 として使われる。
        """
        n = len(genotypes)
        cond_batch = torch.cat([g.embedding.to(self.device) for g in genotypes], dim=0)  # (N,1,512)
        x_T_batch = torch.cat([g.x_T.to(self.device) for g in genotypes], dim=0)  # (N,C,T,F)

        x0 = mask = None
        if inpaint_x0 is not None:
            x0, mask, _, _ = self._make_inpaint_mask(
                n, inpaint_x0,
                regen_start if regen_start is not None else 0.5,
                regen_end if regen_end is not None else 1.0)

        waveforms, samples = self.backend.generate(
            cond_batch, x_T_batch, inpaint_x0=x0, mask=mask)

        # 潜在のキャッシュ。バリエーションガチャの参照 x0 に使う。
        # MusicLDM バックエンド（Phase A）は潜在を返さないので None になる。
        for i, g in enumerate(genotypes):
            g.z0 = samples[i:i+1].detach() if samples is not None else None
        return waveforms

    def initialize_population_seed_selection(
        self,
        prompt: str = "",
        n_candidates: int = 8,
        x_T_seed: Optional[int] = None,
        prompt_pool: Optional[List[str]] = None,
        base_embedding: Optional[torch.Tensor] = None,
        inpaint_x0: Optional[torch.Tensor] = None,
        regen_start: float = 0.5,
        regen_end: float = 1.0,
        base_prompt_label: Optional[str] = None,
        per_candidate_c: bool = False,
    ) -> List[Tuple[ConditioningGenotype, np.ndarray]]:
        """x_T選択フェーズ: 音響テクスチャ (x_T) の選択。

        per_candidate_c=True の場合は**初期化フェーズ**として振る舞う。候補ごとに
        プールから異なるプロンプトを引いて c_i を割り当て、x_T も個体ごとに振る。
        利用者はプロンプトを一度も入力せずに出発点 (c*, x_T*) を選べる。
        select_seed_winner が勝者自身の embedding を c* として第2段階へ引き継ぐ。
        base_embedding が指定されている場合（第1段階＝ガチャへの復帰）は無視される。

        全個体が同一の conditioning（base prompt の CLAP embedding、SLERPなし）を持ち、
        x_T のみが個体ごとに異なる。ユーザーが select_seed_winner() で1個体を選ぶと、
        その x_T が以後の世代で共有される（pure shared mode）。

        「音響テクスチャの選択」と「意味空間の探索（conditioning GA）」を段階分離する
        ための最初のフェーズ。conditioning が全個体で同一なため、x_T の違いだけを
        試聴・比較できる。

        prompt が未指定の場合はプールからランダムに1つ選び、全個体で共有する。

        base_embedding が指定された場合（x_TガチャとCLAP-IECの行き来）、prompt の
        エンコードの代わりにこの CLAP embedding を c_base として使用する。CLAP-IEC で
        収束した個体の embedding を c* として渡すことで、その意味的方向を保ったまま
        音響テクスチャ (x_T) だけを選び直すことができる。select_seed_winner() で
        この c* が次の conditioning 初期化に引き継がれる。

        inpaint_x0 が指定された場合（バリエーションガチャ）、全候補で区間
        [regen_start, regen_end] を再生成し、それ以外を inpaint_x0 で固定する。
        候補は固定領域を共有しつつ再生成区間が分岐するため、気に入った質感の
        周辺を局所的に探索できる。中間区間を指定すれば両端が固定される。

        base_prompt_label は base_embedding 使用時のプロンプト表示名を明示指定する。
        未指定だと "<c*:genN>" という自動ラベルになるため、同一ラウンドの継続である
        バリエーションガチャで元の base_prompt を保つために使う。
        """
        print(f"[x_T選択] {n_candidates}個体の候補を生成中...")

        if x_T_seed is None:
            x_T_seed = int(np.random.randint(0, 2**32 - 1))
        self._rng = np.random.default_rng(x_T_seed)
        self._x_T_seed = x_T_seed
        self._conditioning_x_T = None

        self._seed_selection_per_candidate_c = False

        if base_embedding is None:
            # 新しく始めるので、c* はまだ一度も進化を経ていない
            self.reset_inject_history()
            self._anchor_evolved = False
            self._anchor_returns = 0
            self._anchor_follows = 0
            self._anchor_replaced = 0

        if base_embedding is not None:
            # 第1段階（CLAP-IEC からガチャへ復帰）: c* を全候補で共有する
            c_base = base_embedding.clone().to(self.device)
            effective_prompt = (
                base_prompt_label
                if base_prompt_label
                else f"<c*:gen{self.population.generation_number}>"
            )
            self._seed_selection_base_embedding = c_base.clone()
            c_list = [c_base] * n_candidates
            prompt_list = [effective_prompt] * n_candidates
        elif per_candidate_c:
            # 初期化フェーズ: 候補ごとに異なる c を引く（プロンプト入力なしで開始できる）
            # 初期化では ref_embedding を渡さない＝帯を適用せず、プール全体から広く引く
            # （出発点を決める段階なので、方向を絞る理由がない）
            prompt_list = self._sample_pool_prompts(
                n_candidates, ref_embedding=None, pool=prompt_pool)
            c_list = [self._encode_text_single(p) for p in prompt_list]
            effective_prompt = ""          # 個体ごとに異なるため共通の prompt は持たない
            c_base = None
            self._seed_selection_base_embedding = None
            self._seed_selection_per_candidate_c = True
            print(f"  [初期化] 候補ごとに異なる c を割り当て: {prompt_list}")
        else:
            # 従来の x_Tガチャ: 単一プロンプトの c を全候補で共有する
            pool = self._effective_pool(prompt_pool)
            effective_prompt = prompt if prompt else str(np.random.choice(pool))
            c_base = self._encode_text_single(effective_prompt)
            self._seed_selection_base_embedding = None
            c_list = [c_base] * n_candidates
            prompt_list = [effective_prompt] * n_candidates

        regen_meta: Dict = {}
        if inpaint_x0 is not None:
            T = self.latent_diffusion.latent_t_size
            t_start = max(0, min(int(regen_start * T), T - 1))
            t_end = max(t_start + 1, min(int(regen_end * T), T))
            regen_meta = {
                "phase": "seed_selection_inpaint",
                "regen_start": regen_start,
                "regen_end": regen_end,
                "regen_t_start": t_start,
                "regen_t_end": t_end,
                "regen_seconds": (t_end - t_start) / 25.6,
            }
            # t_start==0 は先頭を再生成＝末尾を固定、t_end>=T は末尾を再生成＝先頭を固定
            kind = ("末尾固定" if t_start == 0 else
                    "先頭固定" if t_end >= T else "中間塗り直し")
            print(f"  [x_T選択] インペイント({kind}): フレーム[{t_start}:{t_end}]を再生成 "
                  f"({(t_end - t_start) / 25.6:.2f}秒, {regen_start:.0%}〜{regen_end:.0%})")

        genotypes: List[ConditioningGenotype] = []
        for i in range(n_candidates):
            ind_x_T, ind_seed = self._make_x_T()
            cand_prompt = prompt_list[i]
            g = ConditioningGenotype(
                embedding=c_list[i].clone(),
                x_T=ind_x_T,
                source_prompt=cand_prompt,
                seed=ind_seed,
                metadata={
                    "ga_mode": "conditioning",
                    "phase": "seed_selection",
                    "initialization": (
                        "initialization_free" if self._seed_selection_per_candidate_c
                        else "seed_selection"
                    ),
                    "per_candidate_c": self._seed_selection_per_candidate_c,
                    "base_prompt": cand_prompt,
                    "prompt": cand_prompt,
                    # プールのどの方向から出発したかを後から辿れるようにする
                    # （「プールに欲しい方向がなかった」ケースの特定に用いる）
                    "pool_prompt": cand_prompt if self._seed_selection_per_candidate_c else None,
                    "x_T_seed": self._x_T_seed,
                    # ガチャ候補を最終音声にした場合も、c が進化個体由来かを辿れるように
                    "anchor_evolved": getattr(self, "_anchor_evolved", False),
                    "anchor_returns": getattr(self, "_anchor_returns", 0),
                    "anchor_follows": getattr(self, "_anchor_follows", 0),
                    "anchor_replaced": getattr(self, "_anchor_replaced", 0),
                    **regen_meta,
                },
            )
            g.generation = -1
            genotypes.append(g)

        self._seed_selection_population = genotypes

        waveforms = self._generate_audio_batch_conditioning(
            genotypes, inpaint_x0=inpaint_x0,
            regen_start=regen_start, regen_end=regen_end)
        print(f"  [x_T選択] {len(genotypes)}個体の音声生成完了")
        return list(zip(genotypes, waveforms))

    def select_seed_winner(
        self,
        winner_index: int,
        slerp_alpha: float = 0.4,
        prompt_pool: Optional[List[str]] = None,
        weighted_b2: bool = False,
    ) -> List[Tuple[ConditioningGenotype, np.ndarray]]:
        """x_T選択フェーズで選ばれた個体の x_T を以後の世代で共有する固定 x_T として
        確定し、IEC初期個体群を pure shared mode で生成する。

        選ばれた個体の seed を x_T_seed として initialize_population_conditioning に
        渡すことで、選ばれた個体と同一の x_T を再現し、x_T_mode="shared" で
        セッション全体に固定する。

        initialize_population_seed_selection に base_embedding (c*) が渡されていた
        場合（x_Tガチャに戻った場合）、その c* を新たな c_base として継承し、
        世代番号を1つ進める（音声ファイル名の衝突を避けるため）。
        """
        if not self._seed_selection_population:
            raise ValueError("先にx_T選択を実行してください")
        if not (0 <= winner_index < len(self._seed_selection_population)):
            raise ValueError(f"無効なx_T選択インデックス: {winner_index}")

        winner = self._seed_selection_population[winner_index]
        prompt = winner.metadata.get("base_prompt", "")
        base_embedding = self._seed_selection_base_embedding
        # 第1段階（ガチャ復帰）かどうか。世代番号を進めるのはこの場合だけで、
        # 初期化フェーズでは進めない（第0世代から始める）。
        returned_from_iec = base_embedding is not None
        # 第2段階を一度でも始めた後に初期化を引き直した場合も世代番号を進める。
        # 進めないと、第2段階の音声ファイルと世代の記録が前のものと重なる
        advance = returned_from_iec or bool(self.population.current_generation)

        if base_embedding is None and self._seed_selection_per_candidate_c:
            # 初期化フェーズ: 勝者自身の c を c* として第2段階へ引き継ぐ
            base_embedding = winner.embedding.clone().to(self.device)
            print(f"[初期化] 出発点を確定: c* = '{prompt}' / x_T seed = {winner.seed}")

        results = self.initialize_population_conditioning(
            prompt=prompt,
            slerp_alpha=slerp_alpha,
            x_T_seed=winner.seed,
            x_T_mode="shared",
            prompt_pool=prompt_pool,
            base_embedding=base_embedding,
            advance_generation=advance,
            weighted_b2=weighted_b2,
        )
        for g, _ in results:
            g.metadata["seed_winner_index"] = winner_index
            g.metadata["seed_winner_seed"] = winner.seed
        # history には initialize_population_conditioning 内で複製済みのため、
        # 同じメタデータを別途反映しておく（save_history で再現情報を残すため）
        if self.population.history:
            for h in self.population.history[-1]:
                h.metadata["seed_winner_index"] = winner_index
                h.metadata["seed_winner_seed"] = winner.seed
        return results

    def start_gacha_from_individual(
        self,
        index: int,
        n_candidates: int = 8,
        x_T_seed: Optional[int] = None,
        regen_start: Optional[float] = None,
        regen_end: Optional[float] = None,
        keep_anchor: bool = False,
    ) -> List[Tuple[ConditioningGenotype, np.ndarray]]:
        """x_TガチャとCLAP-IECの行き来: 現世代の個体のCLAP embeddingを c* として、
        新たな x_T選択フェーズ（initialize_population_seed_selection）を開始する。

        keep_anchor=True（選択非反映条件 N）: 持ち帰った個体を c* にせず、いまの c*
        （N では初期化で選んだ出発点のまま）で x_T だけを引き直す。区間固定もしない
        （持ち帰った個体の音を引き継ぐと、それも選択の反映になるため）。
        False のままだと、持ち帰りが「選んだ音で c* を置き換える」経路になり、
        N でも選択が次の生成に返ってしまう。

        CLAP-IECで収束した個体の意味的方向 (c*) を保ったまま、音響テクスチャ (x_T) を
        選び直すための入口。ユーザーが select_seed_winner() で新たな x_T を選ぶと、
        その c* が次のIEC初期個体群の c_base として継承される。

        regen_start/regen_end を指定すると、その個体の音声のうち区間
        [regen_start, regen_end] だけを再生成し、それ以外を潜在空間で固定したまま
        x_T を振り直す（c* に加えて音響的な内容も部分的に引き継ぐ）。個体の z0 が
        キャッシュされていない場合（ロールバック後など）は通常のガチャにフォールバック。

        Args:
            index: self.population.current_generation 内の個体インデックス（c* の元）
            n_candidates: 生成する x_T 候補数
            x_T_seed: 候補群のノイズ生成に使う seed（None でランダム）
            regen_start/regen_end: 再生成する区間（両方 None でインペイントしない）
        """
        if not (0 <= index < len(self.population.current_generation)):
            raise ValueError(f"無効な個体インデックス: {index}")

        individual = self.population.current_generation[index]
        current = getattr(self, "_conditioning_c_base", None)
        self._anchor_returns = getattr(self, "_anchor_returns", 0) + 1

        if keep_anchor and current is not None:
            # 選択非反映: c* は動かさない。選択の履歴に関する記録も変えない
            c_star = current.clone()
            self._last_return_c_star_changed = False
            regen_start = regen_end = None
        else:
            c_star = individual.embedding.clone()
            # 持ち帰りで c* が実際に置き換わったか（出発点そのものを持ち帰った場合は不変）
            changed = current is None or float(F.cosine_similarity(
                c_star.flatten().float(), current.flatten().float().to(c_star.device),
                dim=0)) < 0.9999
            self._last_return_c_star_changed = changed
            if changed:
                # 利用者が選んだ音で c* を置き換えた＝選択が次の生成に返った。
                # 以後の注入・出発点もこの c* を中心に作るので、選択の履歴を受け継ぐ
                self._anchor_replaced = getattr(self, "_anchor_replaced", 0) + 1
            # 持ち帰った c* が進化の産物か（従来の記録。置き換えとは別に残す）
            self._anchor_evolved = (
                genotype_provenance(individual)["origin"] == "evolved"
                or bool(individual.metadata.get("anchor_evolved", False))
                or (not changed and getattr(self, "_anchor_evolved", False))
            )

        inpaint_x0 = None
        if regen_start is not None or regen_end is not None:
            inpaint_x0 = individual.z0
            if inpaint_x0 is None:
                # 被験者セッション中に落とさない。固定なしで続行する。
                print(f"  [警告] 個体{index}の z0 が未キャッシュのためインペイントをスキップします")

        return self.initialize_population_seed_selection(
            n_candidates=n_candidates,
            x_T_seed=x_T_seed,
            base_embedding=c_star,
            inpaint_x0=inpaint_x0,
            regen_start=regen_start if regen_start is not None else 0.5,
            regen_end=regen_end if regen_end is not None else 1.0,
        )

    # 右（第2段階）の状態のうち、ガチャへ戻ると書き換わるもの（2026-12-10、study_v15）。
    # ガチャ（initialize_population_seed_selection）は、右で共有している x_T・乱数列・持ち帰りの記録を
    # 書き換える。右の個体群（population）と c*（_conditioning_c_base・_conditioning_c_start）には触れない
    STAGE2_STATE_KEYS = ("_rng", "_x_T_seed", "_conditioning_x_T", "_anchor_evolved", "_anchor_returns",
                         "_anchor_follows", "_anchor_replaced", "_last_return_c_star_changed")

    def snapshot_stage2(self) -> Dict:
        """ガチャへ戻る直前の右の状態の控え。左で選ばずに右を続けるとき restore_stage2 で戻す。

        控えないと、戻った後に右で次の世代を作ると、共有の x_T が None（ガチャが消す）のまま進み、
        持ち帰りの記録（c* を置き換えたか）も、実際には置き換えていないのに置き換えたことになる。"""
        import copy
        return {k: copy.deepcopy(getattr(self, k)) for k in self.STAGE2_STATE_KEYS if hasattr(self, k)}

    def restore_stage2(self, snapshot: Dict) -> None:
        """snapshot_stage2 の控えに戻す。左の候補（_seed_selection_*）はそのまま残る。"""
        for k, v in snapshot.items():
            setattr(self, k, v)

    def start_variation_gacha_from_candidate(
        self,
        index: int,
        n_candidates: int = 8,
        regen_start: float = 0.5,
        regen_end: float = 1.0,
        x_T_seed: Optional[int] = None,
    ) -> List[Tuple[ConditioningGenotype, np.ndarray]]:
        """バリエーションガチャ: ガチャ候補の一部区間だけを塗り直して x_T を振り直す。

        気に入った候補のうち区間 [regen_start, regen_end] だけを再生成し、それ以外を
        潜在空間で固定することで「似てるけどちょっと違う」候補群を得る。conditioning は
        元のラウンドと同一（全候補が同じ c_base を持つため anchor.embedding がそのまま
        c_base）なので、質感軸の中での局所探索になる。

        中間区間（0<start<end<1）は両端が固定される。先頭固定は [X, 1.0]、
        末尾固定は [0, X]。なお再生成量を揃えた対照実験では中間/端で音質の優劣は
        確認できず、効くのは区間の位置ではなく「どれだけ塗り直すか」だった。

        Args:
            index: self._seed_selection_population 内の候補インデックス（固定元）
            n_candidates: 生成する x_T 候補数
            regen_start/regen_end: 再生成する区間（Tに対する比率、start<end）。
                再生成区間を狭く（＝固定を多く）すると「似てる」感が強まる。
            x_T_seed: 候補群のノイズ生成に使う seed（None でランダム）
        """
        if not self._seed_selection_population:
            raise ValueError("先にx_T選択を実行してください")
        if not (0 <= index < len(self._seed_selection_population)):
            raise ValueError(f"無効なx_T選択インデックス: {index}")

        anchor = self._seed_selection_population[index]
        if not self.backend.supports_inpaint:
            raise ValueError(
                f"バリエーションガチャは {self.backend.name} バックエンドでは使えません"
                "（区間インペインティングに未対応）。AudioLDM バックエンドで使ってください"
            )
        if anchor.z0 is None:
            raise ValueError(f"候補{index}の潜在表現が未キャッシュです。先にx_T選択を実行してください")

        return self.initialize_population_seed_selection(
            n_candidates=n_candidates,
            x_T_seed=x_T_seed,
            base_embedding=anchor.embedding,
            base_prompt_label=anchor.metadata.get("base_prompt"),
            inpaint_x0=anchor.z0,
            regen_start=regen_start,
            regen_end=regen_end,
        )

    def initialize_population_conditioning(
        self,
        prompt: str,
        slerp_alpha: float = 0.4,
        x_T_seed: Optional[int] = None,
        prompt_pool: Optional[List[str]] = None,
        x_T_mode: str = "inherit",
        base_embedding: Optional[torch.Tensor] = None,
        advance_generation: bool = False,
        weighted_b2: bool = False,
        keep_base: bool = True,
    ) -> List[Tuple[ConditioningGenotype, np.ndarray]]:
        """Conditioning Vector GA の初期個体群を生成する。

        初期多様性の注入: B-2 SLERP（ベースプロンプトのCLAP埋め込みと
        ランダムプロンプトのCLAP埋め込みの間を alpha だけ補間）。
        x_T_mode == "shared" のとき x_T はセッション全体で固定・共有する。
        それ以外は個体ごとに独立した x_T を生成する。

        x_T_seed が指定された場合、x_T の生成は seed に従う専用乱数生成器
        （self._rng）に基づき決定論的に行われる。以後の evolve_population_conditioning
        でもこの生成器が引き継がれる。なお rand_prompt（B-2 SLERP の相手プロンプト）の
        選択は seed に依存せず毎回ランダムに行われる。

        x_T_seed が未指定の場合は乱数で1つ生成し、以後はそのseedに従う
        （self._x_T_seed に記録され、各個体の metadata 経由で履歴に残るため
        後から x_T を再現できる）。

        base_embedding が指定された場合、prompt のエンコードの代わりにこの CLAP
        embedding を c_base として使用する（x_Tガチャから戻った際の c* 継承用）。
        c_base は self._conditioning_c_base に保持され、以後の
        evolve_population_conditioning で SLERP B-1/B-2 の基準点として使われ続ける。

        advance_generation=True の場合、個体群を生成する前に
        self.population.generation_number を1つ進める。x_Tガチャに戻って再初期化
        する際（同じ世代番号への音声ファイル上書きを避けるため）に使用する。

        keep_base=True（既定）かつ c_base が存在する場合、c_base をそのまま個体0
        として個体群に残す（エリート保存と同じ要領）。これが無いと、利用者が
        初期化／第1段階で選んだ音そのものが次の候補群に1つも存在せず、選んだ直後に
        消えてしまう。残す枠を作るため B-2 SLERP 個体は population_size - 1 個になる。
        """
        if advance_generation:
            self.population.generation_number += 1

        print(f"[Conditioning GA] 第{self.population.generation_number}世代を生成中...")
        print(f"  プロンプト: '{prompt}'  alpha={slerp_alpha}")
        # 第2段階の初期個体群を作った α を、以後の毎世代の注入にも使う。
        # 以前は注入が 0.4 固定で、UI のスライダーは初期個体群にしか効いていなかった
        self._inject_alpha = float(slerp_alpha)

        pool = self._effective_pool(prompt_pool)

        if x_T_seed is None:
            x_T_seed = int(np.random.randint(0, 2**32 - 1))

        # seed 固定の乱数生成器を準備（x_T 選択の再現性確保。rand_prompt の選択には使わない）
        self._rng = np.random.default_rng(x_T_seed)
        # 履歴記録用。以後生成される全個体の metadata に引き継がれる
        self._x_T_seed = x_T_seed

        # x_T の準備（"shared" モードのみセッション固定）
        if x_T_mode == "shared":
            gen = torch.Generator(device=self.device).manual_seed(x_T_seed)
            self._conditioning_x_T = torch.randn((1,) + self.latent_shape, device=self.device, generator=gen)
        else:
            self._conditioning_x_T = None

        # ベースembedding/プロンプトを準備（未指定時は SLERP せずプール embedding をそのまま使う）
        if base_embedding is not None:
            c_base = base_embedding.clone().to(self.device)  # (1, 1, 512)
        else:
            c_base = self._encode_text_single(prompt) if prompt else None  # (1, 1, 512) or None
        self._conditioning_c_base = c_base
        # 第2段階を始めた時点の c*。追随で錨がどれだけ動いたかを測る基準
        self._conditioning_c_start = c_base.clone() if c_base is not None else None

        # 出発点 c_base をそのまま残すか（残す場合、注入個体はその分1つ減る）
        keep_base = keep_base and c_base is not None
        n_inject = self.population_size - (1 if keep_base else 0)

        if base_embedding is None:
            # プロンプトから新しく始める（デモ画面）。注入済みの記録を消す
            self.reset_inject_history()

        # rand_prompt の選択は seed に依存させず、毎回グローバル乱数で行う
        if prompt_pool is None:
            sampled_prompts = self._sample_inject_prompts(
                n_inject, weighted=weighted_b2, ref_embedding=c_base)
        else:
            # カスタムプール指定時: 加重なしで np.random.choice
            if len(pool) >= n_inject:
                sampled_prompts = np.random.choice(pool, size=n_inject, replace=False).tolist()
            else:
                sampled_prompts = list(np.random.permutation(pool))
                while len(sampled_prompts) < n_inject:
                    extra = np.random.choice(
                        pool,
                        size=min(len(pool), n_inject - len(sampled_prompts)),
                        replace=False,
                    ).tolist()
                    sampled_prompts.extend(extra)
                sampled_prompts = sampled_prompts[:n_inject]

        genotypes: List[ConditioningGenotype] = []

        # 個体0: 出発点そのまま（改変なし）
        if keep_base:
            if x_T_mode == "shared":
                base_x_T, base_seed = self._conditioning_x_T, x_T_seed
            else:
                base_x_T, base_seed = self._make_x_T()
            base_g = ConditioningGenotype(
                embedding=c_base.clone(),
                x_T=base_x_T,
                source_prompt=prompt,
                seed=base_seed,
                metadata={
                    "ga_mode": "conditioning",
                    "initialization": "base_kept",
                    "born_generation": self.population.generation_number,
                    "anchor_evolved": getattr(self, "_anchor_evolved", False),
                    "anchor_returns": getattr(self, "_anchor_returns", 0),
                    "anchor_follows": getattr(self, "_anchor_follows", 0),
                    "anchor_replaced": getattr(self, "_anchor_replaced", 0),
                    "base_prompt": prompt,
                    "rand_prompt": "",
                    "slerp_alpha": 0.0,
                    "prompt": prompt,
                    "x_T_seed": self._x_T_seed,
                },
            )
            base_g.generation = self.population.generation_number
            genotypes.append(base_g)

        for i, rand_prompt in enumerate(sampled_prompts):
            if x_T_mode == "shared":
                ind_x_T = self._conditioning_x_T
                ind_seed = x_T_seed
            else:
                ind_x_T, ind_seed = self._make_x_T()
            c_rand = self._encode_text_single(rand_prompt)
            if c_base is None:
                # ベースプロンプト未指定: プール embedding をそのまま使う（SLERPなし）
                embedding = c_rand
            elif slerp_alpha > 0.0:
                embedding = slerp_conditioning(c_base, c_rand, slerp_alpha)
            else:
                embedding = c_base.clone()
            g = ConditioningGenotype(
                embedding=embedding,
                x_T=ind_x_T,
                source_prompt=rand_prompt if (c_base is None or slerp_alpha > 0.0) else prompt,
                seed=ind_seed,
                metadata={
                    "ga_mode": "conditioning",
                    "initialization": "slerp_prompt",
                    "born_generation": self.population.generation_number,
                    "anchor_evolved": getattr(self, "_anchor_evolved", False),
                    "anchor_returns": getattr(self, "_anchor_returns", 0),
                    "anchor_follows": getattr(self, "_anchor_follows", 0),
                    "anchor_replaced": getattr(self, "_anchor_replaced", 0),
                    "base_prompt": prompt,
                    "rand_prompt": rand_prompt,
                    "slerp_alpha": slerp_alpha,
                    "prompt": prompt,
                    "x_T_seed": self._x_T_seed,
                },
            )
            g.generation = self.population.generation_number
            genotypes.append(g)

        # 実験用の画面（study_ui）は並べ替える。並べ替えないと、出発点そのまま（base_kept）が
        # 必ず1番目に来る。デモ画面は従来どおり（shuffle_initial を立てない）
        if getattr(self, "shuffle_initial", False):
            self._rng_shuffle(genotypes)

        self.population.current_generation = genotypes
        self.population.history.append([g.clone() for g in genotypes])

        waveforms = self._generate_audio_batch_conditioning(genotypes)
        print(f"  [Conditioning GA] {len(genotypes)}個体の音声生成完了")
        return list(zip(genotypes, waveforms))

    # ------------------------------------------------------------------
    # 意味方向プールのサンプリング（注入・変異の方向を引く）
    # ------------------------------------------------------------------
    def _effective_pool(self, prompt_pool: Optional[List[str]] = None) -> List[str]:
        """使用する意味方向プールを決める。

        優先順位: 呼び出し時の引数 > インスタンス既定 (self.prompt_pool) > PROMPT_POOL。
        """
        return prompt_pool or getattr(self, "prompt_pool", None) or PROMPT_POOL

    def _get_pool_embeddings(
        self, pool: Optional[List[str]] = None
    ) -> Dict[str, torch.Tensor]:
        """プール全体の CLAP text embedding をキャッシュして返す（初回のみエンコード）。"""
        pool = self._effective_pool(pool)
        missing = [p for p in pool if p not in self._pool_embedding_cache]
        if missing:
            print(f"  [プール] {len(missing)}件の埋め込みを計算中...")
            for p in missing:
                self._pool_embedding_cache[p] = self._encode_text_single(p)
        return self._pool_embedding_cache

    # ------------------------------------------------------------------
    # 注入済みの説明文（同じ出発点の間は引き直さない）
    # ------------------------------------------------------------------
    # N は c*・x_T・α が固定なので、同じ説明文を再び注入すると、前に聴いたのと
    # まったく同じ音が出る（帯の中は c* あたり中央値 216 件、6個×5世代で 82% の
    # セッションで起きていた。2026-11-16）。新しい出発点（初期化の引き直し・
    # プロンプトからの開始）で記録を消す。ガチャへの持ち帰りでは消さない。
    def reset_inject_history(self) -> None:
        self._injected_prompts: List[str] = []

    def _inject_exclude(self, *extra: str) -> List[str]:
        used = list(getattr(self, "_injected_prompts", []))
        return used + [p for p in extra if p and p not in used]

    def _note_injected(self, prompts: List[str]) -> None:
        if not hasattr(self, "_injected_prompts"):
            self._injected_prompts = []
        for p in prompts:
            if p not in self._injected_prompts:
                self._injected_prompts.append(p)

    def _sample_inject_prompts(self, n: int, *extra_exclude: str, **kwargs) -> List[str]:
        """注入の説明文を n 件引く。注入済みは除く。プール全体を使い切ったとき
        （実験のプール 1,555 件では起きない。小さな代用プールのテスト用）だけ、
        注入済みからも引いて必ず n 件返す。"""
        picked = self._sample_pool_prompts(n, exclude=self._inject_exclude(*extra_exclude), **kwargs)
        if len(picked) < n:
            more = self._sample_pool_prompts(
                n - len(picked), exclude=list(extra_exclude) + picked, **kwargs)
            print(f"  [注入] 未使用の説明文が {len(picked)} 件のため、{len(more)} 件を使用済みから引く")
            picked = picked + more
        self._note_injected(picked)
        return picked

    def _sample_pool_prompts(
        self,
        n: int,
        exclude: Optional[List[str]] = None,
        weighted: bool = False,
        ref_embedding: Optional[torch.Tensor] = None,
        pool: Optional[List[str]] = None,
    ) -> List[str]:
        """プールから方向（プロンプト）を n 件引く。

        self.injection_band が設定され、かつ ref_embedding（通常は c*）が与えられた
        場合のみ、ref との cos 類似度が帯 [lo, hi] に入る方向だけを候補にする。
        上端は、混ぜても音がほとんど変わらない近すぎる方向を除くためのもの。下端は、
        遠すぎる方向を除く必要があるときに置く（実験では置かない＝lo=-1。
        docs/caption_pool_procedure.md 付録 A.7）。帯が狭すぎて候補が足りない場合は、帯からの距離が近い順に
        補って必ず n 件返す（新しい方向が入らずに探索が停止するのを避けるため）。

        injection_band が None（既定）の場合は従来どおりプール全体から引く。
        """
        if n <= 0:
            return []
        effective = self._effective_pool(pool)
        band = self.injection_band
        if band is None or ref_embedding is None:
            if effective is PROMPT_POOL:
                # 既定プールでは CLAP_SCORES による加重サンプリングが使える
                return sample_prompts(n, exclude=exclude, weighted=weighted)
            candidates = [p for p in effective if p not in (exclude or [])]
            size = min(n, len(candidates))
            return np.random.choice(candidates, size=size, replace=False).tolist()

        lo, hi = band
        candidates = [p for p in effective if p not in (exclude or [])]
        embs = self._get_pool_embeddings(effective)

        ref = torch.nn.functional.normalize(
            ref_embedding.detach().flatten().float(), dim=0)
        sims: List[Tuple[str, float]] = []
        for p in candidates:
            e = torch.nn.functional.normalize(
                embs[p].detach().flatten().float().to(ref.device), dim=0)
            sims.append((p, float(torch.dot(ref, e))))

        in_band = [p for p, s in sims if lo <= s <= hi]
        if len(in_band) >= n:
            picked = np.random.choice(in_band, size=n, replace=False).tolist()
        else:
            # 帯の外から、帯までの距離が近い順に補う
            outside = sorted(
                ((p, min(abs(s - lo), abs(s - hi))) for p, s in sims if p not in in_band),
                key=lambda t: t[1],
            )
            picked = in_band + [p for p, _ in outside[: n - len(in_band)]]
            print(f"  [注入帯] 帯 [{lo:.2f}, {hi:.2f}] 内が {len(in_band)}件のため "
                  f"{n - len(in_band)}件を帯の近傍から補完")
        return picked

    def _make_x_T(self) -> Tuple[torch.Tensor, int]:
        """新規のノイズテンソルと seed を生成して返す（self._rng が設定されていればそれに従う）。"""
        seed = self._rng_randint(0, 2**32 - 1)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        x_T = torch.randn((1,) + self.latent_shape, device=self.device, generator=gen)
        return x_T, seed

    # ------------------------------------------------------------------
    # conditioning モード用の seed 固定乱数ヘルパー
    # self._rng が設定されている場合はそれに従い、未設定ならグローバル RNG を使う。
    # ------------------------------------------------------------------
    def _rng_uniform(self, low: float, high: float) -> float:
        if self._rng is not None:
            return float(self._rng.uniform(low, high))
        return float(np.random.uniform(low, high))

    def _rng_randint(self, low: int, high: int) -> int:
        if self._rng is not None:
            return int(self._rng.integers(low, high))
        return int(np.random.randint(low, high))

    def _rng_random(self) -> float:
        if self._rng is not None:
            return float(self._rng.random())
        return float(np.random.random())

    def _rng_choice(self, a, size=None, replace: bool = True):
        if self._rng is not None:
            return self._rng.choice(a, size=size, replace=replace)
        return np.random.choice(a, size=size, replace=replace)

    def _rng_permutation(self, a):
        if self._rng is not None:
            return self._rng.permutation(a)
        return np.random.permutation(a)

    def _rng_shuffle(self, a: list) -> None:
        if self._rng is not None:
            self._rng.shuffle(a)
        else:
            random.shuffle(a)

    @staticmethod
    def _extrap_alpha_with_anchor(
        away: torch.Tensor,
        toward: torch.Tensor,
        alpha: float,
        c_base: Optional[torch.Tensor],
        anchor_floor: Optional[float],
        max_halvings: int = 6,
    ) -> Tuple[float, Optional[float], bool]:
        """外挿の alpha を、出発点 c* からの逸脱の下限に収める。

        cos(子, c*) < anchor_floor なら alpha を 1.0 に向けて半分ずつ縮める。
        選択個体（alpha = 1.0）自体が下限を下回っている場合は、利用者がそちらへ
        向かっていると見なして縮めない。

        Returns:
            (採用した alpha, その cos(子, c*) または None, 縮めたか)
        """
        if c_base is None:
            return alpha, None, False
        ref = F.normalize(c_base.detach().flatten().float(), dim=0)

        def anchor_cos(a: float) -> float:
            v = slerp_conditioning(away, toward, a).detach().flatten().float()
            return float(torch.dot(F.normalize(v, dim=0), ref.to(v.device)))

        cos = anchor_cos(alpha)
        if anchor_floor is None or cos >= anchor_floor:
            return alpha, cos, False
        if anchor_cos(1.0) < anchor_floor:
            return alpha, cos, False
        a = alpha
        for _ in range(max_halvings):
            a = 1.0 + (a - 1.0) * 0.5
            cos = anchor_cos(a)
            if cos >= anchor_floor:
                break
        else:
            a, cos = 1.0, anchor_cos(1.0)
        return a, cos, True

    def evolve_population_conditioning(
        self,
        selected_indices: List[int],
        mutation_mu_range: Tuple[float, float] = (0.10, 0.25),
        p_mut: float = 0.5,
        elite_count: int = 1,
        random_sample_count: int = 1,
        random_b1_count: int = 0,
        prompt_pool: Optional[List[str]] = None,
        x_T_mode: str = "inherit",
        weighted_b2: bool = False,
        crossover_type: str = "interpolate",
        extrap_alpha_range: Tuple[float, float] = (1.1, 1.5),
        anchor_floor: Optional[float] = 0.45,
        anchor_follow: float = 0.0,
    ) -> Tuple[List[Tuple[ConditioningGenotype, np.ndarray]], Dict]:
        """Conditioning Vector GA の次世代を生成する。

        世代構成（6体標準）:
          - エリート: min(elite_count, len(selected)) 体
          - ランダムサンプル: random_sample_count 体（末尾、SLERP B-1/B-2）
          - 交叉スロット: 残り体数（SLERP 交叉 + round(交叉スロット数 * p_mut) 体に Micro-SLERP 変異）

        crossover_type:
          "interpolate" - 選択個体2体の間を SLERP（alpha ~ Uniform(0.3, 0.7)）。従来の交叉
          "extrapolate" - 非選択個体 → 選択個体 の測地線を選択個体の先へ延長する
                          （alpha ~ Uniform(*extrap_alpha_range)）。alpha = 1.0 は選択個体
                          そのもので、x_T 共有・DDIM 決定的のため**音まで同一**になる。
                          下限を 1.1 にしているのは、変異のかからない枠で選択個体（＝エリート）
                          の事実上の複製が並ぶのを避けるため（1° 未満の子が 3.3% → 0.5%）

        外挿を設ける理由: 内挿だけでは子が常に親の間に入るため、世代ごとに
        個体群が縮む（Slerp の縮約）。選択個体どうしは互いに近いので、その軸の
        外へ出ても大きくは動かない。非選択 → 選択 の軸は「利用者が選ばなかった
        もの」から離れる向きで、内挿では捨てていた選択の情報を使う
        （Interactive Differential Evolution の差分ベクトルと同じ構造）。

        非選択は利用者に改めて選ばせず、選ばれなかった全個体から各スロットで
        無作為に1体を取る。選ばれなかったことは否定を意味しないが、外挿の向きは
        世代をまたいで平均的に合っていればよく、選択の揺れには頑健である
        （代理利用者シミュレーションで確認済み）。

        非選択が1体も無い（全個体を選択）場合、その世代は内挿にフォールバックする。
        選択が1体だけの場合も外挿は成立する（非選択 → その1体）。

        anchor_floor: 外挿した子の cos(子, c*) がこの値を下回ったら、alpha を
          1.0 に向けて縮めて下限内に戻す（出発点からの逸脱の歯止め）。
          選択個体そのもの（alpha = 1.0）が既に下限を下回っている場合は、
          利用者がそちらへ向かっていると見なして縮めない。None で無効。

        anchor_follow: 0 より大きいと、毎世代 c* を選択個体の球面重心へこの割合だけ寄せる
          （0 で固定＝従来）。c* は注入の中心・注入帯と変異の方向を絞る基準・外挿の下限の
          基準なので、c* を固定すると探索が出発点につなぎ止められる。出発点がハズレだと
          そこから離れられない（代理利用者で出発点と最終結果の相関 r = 0.88）。
          追随させると、利用者が選んだ方向にだけ錨が動く。0.3〜0.6 でハズレ出発の
          最終到達度が 0.43 → 0.48〜0.51 に上がった。追随後の注入は選択の履歴を受け継ぐ。

        x_T_mode:
          "shared"     - 全世代・全個体でセッション固定の同一 x_T (self._conditioning_x_T)
          "elite_keep" - エリートは前世代の x_T を保持、その他は新規生成
          "inherit"    - エリート・交叉個体は前世代/親の x_T を継承、ランダムは新規生成（デフォルト）

        交叉: conditioning vector 間の SLERP (alpha ~ Uniform(0.3, 0.7))
        変異: Micro-SLERP（プール embedding 方向へ mu ~ Uniform(*mutation_mu_range) だけ移動）。
          適用個体数は round(交叉スロット数 * p_mut) に固定し、対象スロットはシャッフルで決定する
          （各スロット独立のベルヌーイ試行ではない）。
        ランダムサンプル: プールから新規 CLAP embedding との SLERP B-2 (alpha = 0.4 固定)。
          random_b1_count 体は、超球面一様サンプルとの SLERP B-1 (alpha = 0.4 固定) に置き換える
          （デフォルト 0 体 = 全て B-2）。

        x_T_seed が initialize 時に指定されている場合、x_T の生成・交叉/変異の
        パラメータサンプリングは self._rng（seed固定の乱数生成器）に従い決定論的に
        行われる。ただし pool_prompt/rand_prompt（プールからのプロンプト選択）は
        seed に依存せず毎回ランダムに行われる。

        Returns:
            (個体, 波形) のリストと収束情報辞書
        """
        print(f"\n[Conditioning GA] 第{self.population.generation_number + 1}世代を生成中...")
        if not selected_indices:
            raise ValueError("少なくとも1つの個体を選択してください")

        selected = [self.population.current_generation[i] for i in selected_indices]
        prompt = selected[0].metadata.get("base_prompt", "")

        pool = self._effective_pool(prompt_pool)
        # SLERP B-1/B-2 の基準点。initialize_population_conditioning で設定された
        # ものを世代を通じて保持する（x_TガチャからCLAP-IECに戻った際は c* が
        # ここに引き継がれる）
        c_base = self._conditioning_c_base

        # c* の追随: 選んだ個体の球面重心へ anchor_follow だけ寄せる。
        # クリック順に依存しないよう、上位1体ではなく選択全体の重心を使う
        anchor_cos_to_start = None
        if anchor_follow > 0.0 and c_base is not None:
            centroid = F.normalize(
                torch.stack([F.normalize(g.embedding.flatten().float(), dim=0)
                             for g in selected]).sum(dim=0), dim=0)
            c_base = slerp_conditioning(
                c_base, centroid.reshape(c_base.shape).to(c_base.dtype), anchor_follow)
            self._conditioning_c_base = c_base
            # 錨が選択によって動いたので、以後の注入・出発点は選択の履歴を受け継ぐ
            self._anchor_evolved = True
            self._anchor_follows = getattr(self, "_anchor_follows", 0) + 1
        c_start = getattr(self, "_conditioning_c_start", None)
        if c_base is not None and c_start is not None:
            anchor_cos_to_start = float(F.cosine_similarity(
                c_base.flatten().float(), c_start.flatten().float().to(c_base.device), dim=0))

        next_gen: List[ConditioningGenotype] = []

        # 1. エリート保存
        actual_elite = min(elite_count, len(selected))
        for i in range(actual_elite):
            elite = selected[i].clone()
            elite.generation = self.population.generation_number + 1
            elite.metadata["elite"] = True
            elite.metadata["elite_parent_pop_index"] = selected_indices[i]
            if x_T_mode == "shared":
                elite.x_T = self._conditioning_x_T
                elite.seed = None
            # "elite_keep" / "inherit": 前世代の x_T をそのまま保持（clone済み）
            next_gen.append(elite)

        # 2. 末尾にランダムサンプルスロットを予約（後で埋める）
        actual_random = min(random_sample_count, self.population_size - actual_elite)
        crossover_slots = self.population_size - actual_elite - actual_random

        # 3. 交叉スロットを埋める
        # p_mut に応じて、交叉スロットのうち Micro-SLERP 変異を適用する個体数を固定する
        # （各スロットで独立に確率判定するのではなく、round(交叉スロット数 * p_mut) 体に
        #  変異を適用し、対象スロットはシャッフルでランダムに決める）
        n_mutate = int(round(crossover_slots * p_mut))
        mutate_flags = [True] * n_mutate + [False] * (crossover_slots - n_mutate)
        self._rng_shuffle(mutate_flags)

        # この世代でプールから引いた説明文。変異どうし・変異と注入で同じ説明文を引かない
        # （同じ方向を向く候補が2つ並び、1枠が無駄になる。試聴で 24 世代中 2 回起きていた。2026-11-24）
        drawn_this_gen: List[str] = [prompt]

        def _draw_mutation_prompt() -> str:
            p = self._sample_pool_prompts(
                1, exclude=list(drawn_this_gen), weighted=weighted_b2,
                ref_embedding=c_base, pool=prompt_pool)[0]
            drawn_this_gen.append(p)
            return p

        # 外挿の起点になる非選択個体（利用者がチェックしなかった全個体）
        if crossover_type not in ("interpolate", "extrapolate"):
            raise ValueError(f"未知の crossover_type: {crossover_type}")
        unselected_indices = [
            i for i in range(len(self.population.current_generation))
            if i not in selected_indices
        ]
        use_extrap = crossover_type == "extrapolate" and len(unselected_indices) > 0
        if crossover_type == "extrapolate" and not use_extrap:
            print("  [外挿] 非選択個体が無いため、この世代は内挿にフォールバック")

        while len(next_gen) < actual_elite + crossover_slots:
            slot_idx = len(next_gen) - actual_elite
            if use_extrap:
                from_idx = unselected_indices[self._rng_randint(0, len(unselected_indices))]
                to_k = self._rng_randint(0, len(selected))
                p_away = self.population.current_generation[from_idx]
                p_to = selected[to_k]
                alpha, anchor_cos, clamped = self._extrap_alpha_with_anchor(
                    p_away.embedding, p_to.embedding,
                    self._rng_uniform(*extrap_alpha_range), c_base, anchor_floor)
                child = crossover_conditioning_extrapolate(p_away, p_to, alpha)
                # 親（選択個体）から clone() で引き継いだ古い情報を除去する
                for k in ("initialization", "slerp_alpha", "elite", "elite_parent_pop_index",
                          "parent_pop_index", "crossover_parent1_pop_index",
                          "crossover_parent2_pop_index", "mu", "pool_prompt",
                          "crossover_type"):
                    child.metadata.pop(k, None)
                extrap_meta = {
                    "extrap_from_pop_index": from_idx,              # 非選択（離れる側）
                    "extrap_to_pop_index": selected_indices[to_k],  # 選択（向かう側）
                    "crossover_alpha": alpha,
                    "anchor_cos": anchor_cos,
                    "anchor_clamped": clamped,
                }
                child.metadata.update(extrap_meta)
                if mutate_flags[slot_idx]:
                    pool_prompt = _draw_mutation_prompt()
                    c_pool = self._encode_text_single(pool_prompt)
                    mu = self._rng_uniform(*mutation_mu_range)
                    child = mutate_conditioning_micro_slerp(child, c_pool, mu=mu)
                    child.metadata.update({
                        **extrap_meta,
                        "operation": "extrapolate_then_mutate",
                        "mu": mu,
                        "pool_prompt": pool_prompt,
                    })
                # x_T は向かう側（選択個体）から引き継ぐ
                p1, p2 = p_to, None
            elif len(selected) == 1:
                # 選択個体が1体の場合は Micro-SLERP のみ
                # （プール側プロンプトの選択は seed に依存させない）
                pool_prompt = _draw_mutation_prompt()
                c_pool = self._encode_text_single(pool_prompt)
                child = mutate_conditioning_micro_slerp(
                    selected[0],
                    c_pool,
                    mu=self._rng_uniform(*mutation_mu_range),
                )
                child.metadata.pop("initialization", None)
                child.metadata.pop("slerp_alpha", None)
                # 親が前世代のエリートだった場合、elite フラグが clone() 経由で
                # 引き継がれてしまうため、新規個体として除去する
                child.metadata.pop("elite", None)
                child.metadata.pop("elite_parent_pop_index", None)
                child.metadata["parent_pop_index"] = selected_indices[0]
                p1 = selected[0]
                p2 = None
            else:
                pair_idx = self._rng_choice(len(selected), size=2, replace=False)
                p1, p2 = selected[pair_idx[0]], selected[pair_idx[1]]
                alpha = self._rng_uniform(0.3, 0.7)
                child = crossover_conditioning_slerp(p1, p2, alpha)
                child.metadata.pop("initialization", None)
                # 親から引き継いだ古い slerp_alpha が残っていると、この交叉自身の
                # crossover_alpha 表示を覆い隠してしまうため除去する
                child.metadata.pop("slerp_alpha", None)
                # 親（p1）が前世代のエリートだった場合、elite フラグが clone() 経由で
                # 引き継がれてしまい、新規の交叉個体が「⭐ エリート保存」と誤表示されるため除去する
                child.metadata.pop("elite", None)
                child.metadata.pop("elite_parent_pop_index", None)
                child.metadata["crossover_parent1_pop_index"] = selected_indices[pair_idx[0]]
                child.metadata["crossover_parent2_pop_index"] = selected_indices[pair_idx[1]]
                # p_mut に応じて固定数の個体に Micro-SLERP 変異を適用
                if mutate_flags[slot_idx]:
                    # プール側プロンプトの選択は seed に依存させない
                    pool_prompt = _draw_mutation_prompt()
                    c_pool = self._encode_text_single(pool_prompt)
                    mu = self._rng_uniform(*mutation_mu_range)
                    child = mutate_conditioning_micro_slerp(child, c_pool, mu=mu)
                    child.metadata.pop("initialization", None)
                    child.metadata.pop("slerp_alpha", None)
                    child.metadata.update({
                        "operation": "crossover_then_mutate",
                        "crossover_type": "slerp",
                        "crossover_parent1_pop_index": selected_indices[pair_idx[0]],
                        "crossover_parent2_pop_index": selected_indices[pair_idx[1]],
                        "crossover_alpha": alpha,
                        "mu": mu,
                        "pool_prompt": pool_prompt,
                    })
            # x_T の割り当て
            if x_T_mode == "shared":
                child.x_T = self._conditioning_x_T
                child.seed = None
            elif x_T_mode == "inherit" and p1 is not None:
                candidates = [p for p in [p1, p2] if p is not None]
                if len(candidates) > 1:
                    parent_for_xT = candidates[self._rng_randint(0, len(candidates))]
                else:
                    parent_for_xT = candidates[0]
                child.x_T = parent_for_xT.x_T
                child.seed = getattr(parent_for_xT, "seed", None)
            else:  # "elite_keep"
                child.x_T, child.seed = self._make_x_T()
            child.generation = self.population.generation_number + 1
            # 生まれた世代。エリートとして複製されても引き継がれるので、
            # 最終音声が「いつ・どの操作で」生まれたかを事後に辿れる
            child.metadata["born_generation"] = self.population.generation_number + 1
            child.metadata["base_prompt"] = prompt
            child.metadata["prompt"] = prompt
            next_gen.append(child)

        # 4. ランダムサンプルスロット: SLERP B-1（超球面一様, random_b1_count体）
        #    + SLERP B-2（プロンプトプール由来, 残り）。alpha は第2段階の初期個体群と同じ値
        #    （initialize_population_conditioning の slerp_alpha。未初期化なら従来の 0.4）。
        alpha_rand = getattr(self, "_inject_alpha", 0.4)
        actual_b1 = min(random_b1_count, actual_random)
        actual_b2 = actual_random - actual_b1
        ref_embedding = c_base if c_base is not None else selected[0].embedding
        # SLERP B-2 のプロンプト選択は seed に依存させない。
        # injection_band が設定されていれば c* との類似度帯で候補を絞る。
        # 同じ出発点の間に一度注入した説明文は引かない（c* が動かない N では、引けば
        # 前に聴いたのとまったく同じ音がもう一度出るため。P・N 共通の規則）。
        # この世代の変異で引いた説明文も除く
        rs_prompts = self._sample_inject_prompts(
            actual_b2, *drawn_this_gen, weighted=weighted_b2,
            ref_embedding=ref_embedding, pool=prompt_pool)
        for slot in range(actual_random):
            if slot < actual_b1:
                # SLERP B-1: 超球面上の一様サンプルとの SLERP
                gen = torch.Generator(device=self.device).manual_seed(self._rng_randint(0, 2**32 - 1))
                c_rand = sample_random_unit_embedding(
                    ref_embedding.shape, device=self.device, dtype=ref_embedding.dtype, generator=gen
                )
                rs_prompt = "<random_unit_vector>"
                op_label = "random_sample_b1"
            else:
                # SLERP B-2: プロンプトプール由来
                rs_prompt = rs_prompts[slot - actual_b1]
                c_rand = self._encode_text_single(rs_prompt)
                op_label = "random_sample"
            if c_base is not None:
                embedding = slerp_conditioning(c_base, c_rand, alpha_rand)
            else:
                embedding = c_rand
            if x_T_mode == "shared":
                rs_x_T = self._conditioning_x_T
                rs_seed = None
            else:
                rs_x_T, rs_seed = self._make_x_T()
            child = ConditioningGenotype(
                embedding=embedding,
                x_T=rs_x_T,
                source_prompt=rs_prompt,
                seed=rs_seed,
                metadata={
                    "ga_mode": "conditioning",
                    "initialization": "random_sample",
                    "operation": op_label,
                    "born_generation": self.population.generation_number + 1,
                    "anchor_evolved": getattr(self, "_anchor_evolved", False),
                    "anchor_returns": getattr(self, "_anchor_returns", 0),
                    "anchor_follows": getattr(self, "_anchor_follows", 0),
                    "anchor_replaced": getattr(self, "_anchor_replaced", 0),
                    "base_prompt": prompt,
                    "prompt": prompt,
                    "rand_prompt": rs_prompt,
                    "slerp_alpha": alpha_rand,
                    "x_T_seed": self._x_T_seed,
                },
            )
            child.generation = self.population.generation_number + 1
            next_gen.append(child)

        # 5. 順序をシャッフルしてエリート・交叉・ランダムの並びを隠す
        self._rng_shuffle(next_gen)

        self.population.generation_number += 1
        self.population.current_generation = next_gen[:self.population_size]
        self.population.history.append([g.clone() for g in self.population.current_generation])

        # 6. 収束情報を計算
        convergence_info = self._compute_conditioning_convergence(selected)
        # 実際に使った交叉（外挿指定でも非選択が無ければ内挿にフォールバックしている）
        convergence_info["crossover_type"] = "extrapolate" if use_extrap else "interpolate"
        # 錨（c*）が第2段階の開始時からどれだけ動いたか（追随なしなら常に 1.0）
        convergence_info["anchor_cos_to_start"] = anchor_cos_to_start
        convergence_info["inject_alpha"] = alpha_rand

        waveforms = self._generate_audio_batch_conditioning(self.population.current_generation)
        return list(zip(self.population.current_generation, waveforms)), convergence_info

    def generate_random_baseline_population(
        self,
        prompt: Optional[str] = None,
        alpha_range: Tuple[float, float] = (0.3, 0.6),
        prompt_pool: Optional[List[str]] = None,
        x_T_seed: Optional[int] = None,
    ) -> List[Tuple[ConditioningGenotype, np.ndarray]]:
        """ランダム生成ベースライン（進化なし）。

        Exp 5 のユーザスタディで IEC 駆動の進化と比較する対照条件として、
        毎ラウンド独立にプールからプロンプトをサンプリングし新規個体群を生成する。
        選択履歴・前世代の情報は一切参照しない（淘汰・交叉・変異を行わない）。

        prompt が与えられた場合は SLERP B-2（base ↔ ランダムプロンプト, alpha~Uniform(*alpha_range)）
        で意味的なアンカーを保ちつつ多様性を持たせる。prompt が None の場合は
        プールのプロンプト embedding をそのまま用いる。

        x_T_seed を指定すると、x_T選択フェーズで選んだノイズと同一の x_T を
        この対照条件でも再利用できる（「x_T を制御した上で進化計算の有無だけが
        異なる」比較のため）。未指定の場合はランダムなseedを自動生成し、
        各個体の metadata["x_T_seed"] に記録する。
        """
        pool = self._effective_pool(prompt_pool)

        if x_T_seed is None:
            x_T_seed = int(np.random.randint(0, 2**32 - 1))
        gen = torch.Generator(device=self.device).manual_seed(x_T_seed)
        x_T = torch.randn((1,) + self.latent_shape, device=self.device, generator=gen)

        if len(pool) >= self.population_size:
            sampled_prompts = np.random.choice(pool, size=self.population_size, replace=False).tolist()
        else:
            sampled_prompts = list(np.random.permutation(pool))
            while len(sampled_prompts) < self.population_size:
                extra = np.random.choice(
                    pool,
                    size=min(len(pool), self.population_size - len(sampled_prompts)),
                    replace=False,
                ).tolist()
                sampled_prompts.extend(extra)
            sampled_prompts = sampled_prompts[:self.population_size]

        c_base = self._encode_text_single(prompt) if prompt else None

        genotypes: List[ConditioningGenotype] = []
        for rand_prompt in sampled_prompts:
            seed = int(np.random.randint(0, 2**32 - 1))
            c_rand = self._encode_text_single(rand_prompt)
            if c_base is not None:
                alpha = float(np.random.uniform(*alpha_range))
                embedding = slerp_conditioning(c_base, c_rand, alpha)
            else:
                alpha = None
                embedding = c_rand.clone()
            g = ConditioningGenotype(
                embedding=embedding,
                x_T=x_T,
                source_prompt=rand_prompt,
                seed=seed,
                metadata={
                    "ga_mode": "random_baseline",
                    "initialization": "random_baseline",
                    "operation": "random_baseline_sample",
                    "base_prompt": prompt,
                    "rand_prompt": rand_prompt,
                    "slerp_alpha": alpha,
                    "x_T_seed": x_T_seed,
                },
            )
            g.generation = 0
            genotypes.append(g)

        waveforms = self._generate_audio_batch_conditioning(genotypes)
        return list(zip(genotypes, waveforms))

    def generate_text_baseline_population(
        self,
        prompt: str,
    ) -> List[Tuple[ConditioningGenotype, np.ndarray]]:
        """テキスト手打ちベースライン用の生成（ユーザスタディ条件B相当）。

        入力プロンプト1つを全個体の条件ベクトル c として共有し（意味は手打ちテキストが決める）、
        各個体は独立なランダム x_T を持つ（毎回新しい seed、テクスチャは制御不能に変わる）。
        進化・選択履歴・プールサンプリングは一切行わない純粋な text-to-audio であり、
        n_candidate による best-of 選別も行わない raw な1発生成（提案手法の各個体と同じ扱い）。

        全個体が同一プロンプトの c を共有し x_T のみ異なるため、「1プロンプトで
        population_size 個の候補（テクスチャ違い）を提示」する標準的な text-to-x の
        バッチ生成に相当する。
        """
        if not prompt or not prompt.strip():
            raise ValueError("テキストベースラインにはプロンプトが必要です")

        c = self._encode_text_single(prompt.strip())  # (1, 1, 512)

        genotypes: List[ConditioningGenotype] = []
        for _ in range(self.population_size):
            seed = int(np.random.randint(0, 2**32 - 1))
            gen = torch.Generator(device=self.device).manual_seed(seed)
            x_T = torch.randn((1,) + self.latent_shape, device=self.device, generator=gen)
            g = ConditioningGenotype(
                embedding=c.clone(),
                x_T=x_T,
                source_prompt=prompt.strip(),
                seed=seed,
                metadata={
                    "ga_mode": "text_baseline",
                    "initialization": "text_baseline",
                    "operation": "text_prompt_generation",
                    "prompt": prompt.strip(),
                    "x_T_seed": seed,
                },
            )
            g.generation = self.population.generation_number
            genotypes.append(g)

        waveforms = self._generate_audio_batch_conditioning(genotypes)
        return list(zip(genotypes, waveforms))

    def initialize_population_z0(
        self,
        prompt: Optional[str] = None,
    ) -> List[Tuple[LatentZ0Genotype, np.ndarray]]:
        """
        z_0 モードの初期個体群を生成する。

        各個体: ランダム z_T → DDIM サンプリング → z_0 を個体として保持。
        以降の子個体の評価は VAE decode のみで済む（DDIM 不要）。
        """
        print(f"[z0モード] 第{self.population.generation_number}世代を生成中...")
        if prompt is None:
            prompt = ""

        x_T_list = []
        seeds = []
        for _ in range(self.population_size):
            seed = np.random.randint(0, 2**32 - 1)
            seeds.append(seed)
            generator = torch.Generator(device=self.device).manual_seed(seed)
            x_T = torch.randn((1,) + self.latent_shape, device=self.device, generator=generator)
            x_T_list.append(x_T)

        print(f"  DDIM サンプリングで z_0 を生成中 (個体数={self.population_size})...")
        z0_list = self._sample_z0_batch(x_T_list, text=prompt)

        genotypes = []
        for z0, seed in zip(z0_list, seeds):
            g = LatentZ0Genotype(
                z0=z0,
                seed=seed,
                metadata={"initialization": "ddim_sampling", "prompt": prompt, "ga_mode": "z0"}
            )
            g.generation = self.population.generation_number
            genotypes.append(g)

        self.population.current_generation = genotypes
        self.population.history.append([g.clone() for g in genotypes])

        print(f"  VAE デコードで音声を生成中...")
        waveforms = self._decode_z0_batch([g.z0.to(self.device) for g in genotypes])
        return list(zip(genotypes, waveforms))

    def evolve_population_z0(
        self,
        selected_indices: List[int],
        mutation_strength: float = 0.15,
        elite_count: int = 1,
        fresh_count: int = 1,
        crossover_mode: str = "z0",
        sdedit_strength: float = 0.0,
    ) -> List[Tuple[LatentZ0Genotype, np.ndarray]]:
        """
        z_0 空間での交叉・変異 → VAE デコードで音声生成。

        Args:
            crossover_mode: "z0" = z0空間でSLERP後にオプションでSDEdit（方針A）、
                            "zt" = z_t空間でSLERP→逆拡散（方針B）。
            sdedit_strength: 0.0 = 無効。>0 のとき:
                             方針A: 交叉後z0にSDEditを適用するノイズ量 (ddim_stepsの割合)。
                             方針B: z_t空間交叉のノイズ量。
            fresh_count: 毎世代 DDIM で完全新規生成する個体数。
        """
        print(f"\n[z0モード] 第{self.population.generation_number + 1}世代を生成中...")
        if not selected_indices:
            raise ValueError("少なくとも1つの個体を選択してください")

        selected = [self.population.current_generation[i] for i in selected_indices]
        prompt = selected[0].metadata.get("prompt", "")

        next_gen: List[LatentZ0Genotype] = []

        # エリート保存
        for i in range(min(elite_count, len(selected))):
            elite = selected[i].clone()
            elite.generation = self.population.generation_number + 1
            elite.metadata["elite"] = True
            elite.metadata["elite_parent_pop_index"] = selected_indices[i]
            next_gen.append(elite)

        # DDIM 新鮮注入: slerp だけだと全子が親の「間」に収束するため、
        # 完全ランダムな z_T から DDIM で生成した個体を混入して多様性を維持する。
        actual_fresh = min(fresh_count, self.population_size - len(next_gen))
        if actual_fresh > 0:
            print(f"  DDIM 新鮮注入: {actual_fresh} 体を DDIM で新規生成中...")
            fresh_x_T_list = []
            fresh_seeds = []
            for _ in range(actual_fresh):
                seed = np.random.randint(0, 2**32 - 1)
                fresh_seeds.append(seed)
                generator = torch.Generator(device=self.device).manual_seed(seed)
                x_T = torch.randn((1,) + self.latent_shape, device=self.device, generator=generator)
                fresh_x_T_list.append(x_T)
            fresh_z0_list = self._sample_z0_batch(fresh_x_T_list, text=prompt)
            for z0, seed in zip(fresh_z0_list, fresh_seeds):
                g = LatentZ0Genotype(
                    z0=z0, seed=seed,
                    metadata={"operation": "ddim_fresh_injection", "prompt": prompt,
                               "ga_mode": "z0", "generation": self.population.generation_number + 1}
                )
                g.generation = self.population.generation_number + 1
                next_gen.append(g)

        # 交叉 + 突然変異で残りを埋める
        if crossover_mode == "zt" and len(selected) >= 2 and sdedit_strength > 0:
            # 方針B: z_t空間での交叉（ペアを先にまとめてバッチ逆拡散）
            print(f"  方針B: z_t空間交叉 (noise_strength={sdedit_strength})...")
            pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            alphas_list: List[float] = []
            pair_meta: List[dict] = []
            while len(next_gen) + len(pairs) < self.population_size:
                pair_idx = np.random.choice(len(selected), size=2, replace=False)
                p1, p2 = selected[pair_idx[0]], selected[pair_idx[1]]
                alpha = np.random.uniform(0.1, 0.9)
                pairs.append((p1.z0.to(self.device), p2.z0.to(self.device)))
                alphas_list.append(alpha)
                pair_meta.append({
                    "operation": "crossover_zt_slerp",
                    "crossover_mode": "zt",
                    "crossover_type": "zt_slerp",
                    "crossover_parent1_pop_index": selected_indices[pair_idx[0]],
                    "crossover_parent2_pop_index": selected_indices[pair_idx[1]],
                    "crossover_parent1_seed": p1.seed,
                    "crossover_parent2_seed": p2.seed,
                    "crossover_alpha": alpha,
                    "sdedit_strength": sdedit_strength,
                    "prompt": prompt,
                })
            z0_children = self._crossover_z0_via_zt_batch(
                pairs, alphas_list, text=prompt, noise_strength=sdedit_strength
            )
            for z0_child, meta in zip(z0_children, pair_meta):
                child = LatentZ0Genotype(
                    z0=z0_child,
                    seed=np.random.randint(0, 2**32 - 1),
                    metadata=meta,
                )
                child.generation = self.population.generation_number + 1
                next_gen.append(child)
        else:
            # 方針A: z0空間でSLERP交叉（既存ロジック）
            while len(next_gen) < self.population_size:
                if len(selected) == 1:
                    child = mutate_z0_gaussian(selected[0], mutation_strength)
                    child.metadata["parent_pop_index"] = selected_indices[0]
                else:
                    pair_idx = np.random.choice(len(selected), size=2, replace=False)
                    p1, p2 = selected[pair_idx[0]], selected[pair_idx[1]]
                    alpha = np.random.uniform(0.1, 0.9)
                    child = crossover_z0_slerp(p1, p2, alpha)
                    child = mutate_z0_gaussian(child, mutation_strength)
                    child.metadata.update({
                        "operation": "crossover_then_mutate",
                        "crossover_type": "slerp",
                        "crossover_parent1_pop_index": selected_indices[pair_idx[0]],
                        "crossover_parent2_pop_index": selected_indices[pair_idx[1]],
                        "crossover_parent1_seed": p1.seed,
                        "crossover_parent2_seed": p2.seed,
                        "crossover_alpha": alpha,
                    })
                child.generation = self.population.generation_number + 1
                child.metadata["prompt"] = prompt
                next_gen.append(child)

            # 方針A: SDEdit後処理（sdedit_strength > 0 のとき交叉子を精製）
            if sdedit_strength > 0:
                crossover_children = [
                    g for g in next_gen
                    if g.metadata.get("operation") == "crossover_then_mutate"
                ]
                if crossover_children:
                    print(f"  方針A: SDEdit精製中 (strength={sdedit_strength}, {len(crossover_children)}体)...")
                    refined_list = self._sdedit_refine_z0_batch(
                        [g.z0.to(self.device) for g in crossover_children],
                        text=prompt, noise_strength=sdedit_strength,
                    )
                    for g, z0_refined in zip(crossover_children, refined_list):
                        g.z0 = z0_refined
                        g.metadata["sdedit_strength"] = sdedit_strength

        self.population.generation_number += 1
        self.population.current_generation = next_gen[:self.population_size]
        self.population.history.append([g.clone() for g in self.population.current_generation])

        print(f"  VAE デコードで音声を生成中...")
        waveforms = self._decode_z0_batch(
            [g.z0.to(self.device) for g in self.population.current_generation]
        )
        return list(zip(self.population.current_generation, waveforms))

    # ------------------------------------------------------------------
    # 公開 API（モードディスパッチ）
    # ------------------------------------------------------------------

    def initialize_population(
        self,
        prompt: Optional[str] = None,
        variation_strength: float = 0.3,
        ga_mode: Optional[str] = None,
        base_noise_seed: Optional[int] = None,
    ) -> List[Tuple]:
        """
        初期個体群を生成する。ga_mode を渡すと self.ga_mode を上書きできる。

        Args:
            prompt: 初期プロンプト (None で無条件生成)
            variation_strength: 未使用（互換性のため残存）
            ga_mode: "latent" または "transform"（省略時は self.ga_mode を使用）
            base_noise_seed: 変換行列モード用ベースノイズの seed
        """
        if ga_mode is not None:
            self.ga_mode = ga_mode
            # モード切替時はベースノイズをリセット
            self._shared_base_noise = None

        if self.ga_mode == "conditioning":
            return self.initialize_population_conditioning(prompt=prompt or "")

        if self.ga_mode == "transform":
            return self.initialize_population_transform(
                prompt=prompt, base_noise_seed=base_noise_seed
            )

        if self.ga_mode == "z0":
            return self.initialize_population_z0(prompt=prompt)

        print(f"[潜在ノイズモード] 第{self.population.generation_number}世代の個体群を生成中...")
        
        if prompt is None:
            prompt = ""
            print("ランダム（無条件）生成")
        else:
            print(f"プロンプト: '{prompt}'")
        
        # プロンプトベースの初期個体群を生成
        if prompt:
            # テキスト条件付けベクトルを取得（全個体で共通）
            # 通常のAudioLDMと同じ方法：単一テキストは2つ複製してから1つ取る
            text_embedding = self.latent_diffusion.cond_stage_model([prompt, prompt])
            text_embedding = text_embedding[0:1]
            
            genotypes = []
            for _ in range(self.population_size):
                # 各個体に完全に独立したseedを生成
                seed = np.random.randint(0, 2**32 - 1)

                # seedを使用してランダムノイズを生成
                generator = torch.Generator(device=self.device).manual_seed(seed)
                latent_noise = torch.randn((1,) + self.latent_shape, device=self.device, generator=generator)

                genotype = AudioGenotype(
                    latent_noise=latent_noise,
                    conditioning=text_embedding,  # 条件付けは共通（ノイズを加えない）
                    seed=seed,
                    metadata={"initialization": "from_prompt", "prompt": prompt}
                )
                genotype.generation = self.population.generation_number
                genotypes.append(genotype)
        else:
            # ランダム初期化（各個体に完全に独立したランダムノイズ）
            genotypes = []
            for _ in range(self.population_size):
                # 各個体に完全に独立したseedを生成
                seed = np.random.randint(0, 2**32 - 1)
                
                # seedを使用してランダムノイズを生成
                generator = torch.Generator(device=self.device).manual_seed(seed)
                latent_noise = torch.randn((1,) + self.latent_shape, device=self.device, generator=generator)
                
                genotype = AudioGenotype(
                    latent_noise=latent_noise,
                    conditioning=None,
                    seed=seed,
                    metadata={"initialization": "random", "prompt": prompt}
                )
                genotype.generation = self.population.generation_number
                genotypes.append(genotype)
        
        self.population.current_generation = genotypes
        self.population.history.append([g.clone() for g in genotypes])

        x_T_list = [g.latent_noise.to(self.device) for g in genotypes]
        waveforms = self._sample_audio_batch(x_T_list, text=prompt)
        return list(zip(genotypes, waveforms))

    def evolve_population(
        self,
        selected_indices: List[int],
        mutation_rate: float = 0.3,
        mutation_strength: float = 0.15,
        elite_count: int = 1,
        fresh_count: int = 1,
        crossover_mode: str = "z0",
        sdedit_strength: float = 0.0,
    ) -> List[Tuple]:
        """選択された個体から次世代を生成する（モードに応じてディスパッチ）。"""
        if self.ga_mode == "conditioning":
            results, _convergence_info = self.evolve_population_conditioning(
                selected_indices,
                elite_count=elite_count,
            )
            return results

        if self.ga_mode == "transform":
            return self.evolve_population_transform(
                selected_indices,
                mutation_strength=mutation_strength,
                elite_count=elite_count,
            )

        if self.ga_mode == "z0":
            return self.evolve_population_z0(
                selected_indices,
                mutation_strength=mutation_strength,
                elite_count=elite_count,
                fresh_count=fresh_count,
                crossover_mode=crossover_mode,
                sdedit_strength=sdedit_strength,
            )

        print(f"\n[潜在ノイズモード] 第{self.population.generation_number + 1}世代を生成中...")
        print(f"選択された個体: {selected_indices}")

        if not selected_indices:
            raise ValueError("少なくとも1つの個体を選択してください")

        selected = [self.population.current_generation[i] for i in selected_indices]
        prompt = selected[0].metadata.get("prompt", "")

        from audioldm.iec import crossover_slerp, mutate_gaussian

        next_generation = []

        for i in range(min(elite_count, len(selected))):
            elite = selected[i].clone()
            elite.generation = self.population.generation_number + 1
            elite.metadata["elite"] = True
            elite.metadata["elite_parent_pop_index"] = selected_indices[i]
            next_generation.append(elite)

        while len(next_generation) < self.population_size:
            if len(selected) == 1:
                child = mutate_gaussian(selected[0], mutation_rate, mutation_strength)
                child.metadata["parent_pop_index"] = selected_indices[0]
            else:
                pair_idx = np.random.choice(len(selected), size=2, replace=False)
                parent1, parent2 = selected[pair_idx[0]], selected[pair_idx[1]]
                alpha = np.random.uniform(0.3, 0.7)
                child = crossover_slerp(parent1, parent2, alpha)
                child.metadata["crossover_parent1_pop_index"] = selected_indices[pair_idx[0]]
                child.metadata["crossover_parent2_pop_index"] = selected_indices[pair_idx[1]]
                if np.random.random() < mutation_rate:
                    child = mutate_gaussian(child, 1.0, mutation_strength)
                    child.metadata.update({
                        "operation": "crossover_then_mutate",
                        "crossover_type": "slerp",
                        "crossover_parent1_pop_index": selected_indices[pair_idx[0]],
                        "crossover_parent2_pop_index": selected_indices[pair_idx[1]],
                        "crossover_parent1_seed": parent1.seed,
                        "crossover_parent2_seed": parent2.seed,
                        "crossover_alpha": alpha,
                    })

            child.generation = self.population.generation_number + 1
            child.metadata["prompt"] = prompt
            next_generation.append(child)

        self.population.generation_number += 1
        self.population.current_generation = next_generation[:self.population_size]
        self.population.history.append([g.clone() for g in self.population.current_generation])

        genotypes = self.population.current_generation
        x_T_list = [g.latent_noise.to(self.device) for g in genotypes]
        waveforms = self._sample_audio_batch(x_T_list, text=prompt)
        return list(zip(genotypes, waveforms))
    
    def save_generation_audio(
        self,
        generation_results: List[Tuple[AudioGenotype, np.ndarray]],
        output_dir: str,
        prefix: str = "gen"
    ) -> List[str]:
        """
        世代の音声を保存
        
        Args:
            generation_results: (遺伝子型, 音声波形) のリスト
            output_dir: 出力ディレクトリ
            prefix: ファイル名のプレフィックス
        
        Returns:
            保存されたファイルパスのリスト
        """
        os.makedirs(output_dir, exist_ok=True)
        
        saved_paths = []
        gen_num = self.population.generation_number

        # 既存のファイルは上書きしない。ガチャへの復帰・初期化の引き直し・ロールバックで
        # 同じ世代番号の候補群が再び保存されると、履歴やログが指す前の音が消えてしまう。
        # 重なるときは候補群ごとプレフィックスに `_v2`, `_v3` … を付ける
        # （`<prefix>_v2_gen000_ind00.wav`。分析の走査正規表現 `_gen\d+_ind\d+\.wav$` に合う）
        def _names(pfx: str) -> List[str]:
            return [os.path.join(output_dir, f"{pfx}_gen{gen_num:03d}_ind{i:02d}{ext}")
                    for i in range(len(generation_results))
                    for ext in (".wav", "_present.wav")]
        k = 1
        while any(os.path.exists(p) for p in _names(prefix if k == 1 else f"{prefix}_v{k}")):
            k += 1
        if k > 1:
            prefix = f"{prefix}_v{k}"

        for i, (_, waveform) in enumerate(generation_results):
            filename = f"{prefix}_gen{gen_num:03d}_ind{i:02d}.wav"
            filepath = os.path.join(output_dir, filename)
            
            # waveformの形状: (batch, samples) または (batch, 1, samples)
            # モノラル音声として保存
            if len(waveform.shape) == 3:
                # (batch, 1, samples) -> (samples,)
                audio_data = waveform[0, 0, :]
            elif len(waveform.shape) == 2:
                # (batch, samples) -> (samples,)
                audio_data = waveform[0, :]
            else:
                # すでに1次元の場合
                audio_data = waveform
            
            sf.write(filepath, audio_data, samplerate=16000)

            # 提示長の切り出し。
            # **生成長・提示長・保存長は別の変数である。**
            #   生成長: 訓練長に固定する（短く生成すると品質が落ちる）
            #   保存長: 常に全長。客観分析（MFCC）は全長で算出する
            #   提示長: 利用者に聴かせる長さ。探索コストに直接効く
            # 切り出し版は `_present` を付けた別ファイルにする。
            # 分析スクリプトの走査正規表現は `_gen\\d+_ind\\d+\\.wav$` なので、
            # この接尾辞が付いたファイルは**集計対象から自動的に外れる**。
            present = self.present_seconds
            if present and len(audio_data) > int(present * 16000):
                cut = audio_data[: int(present * 16000)]
                present_path = os.path.join(
                    output_dir,
                    f"{prefix}_gen{gen_num:03d}_ind{i:02d}_present.wav")
                # 大きすぎる音は上限まで下げ、小さすぎる音は下限まで上げる（提示用だけ。全長の分析用はそのまま）
                cut, gain_db = fit_level(np.asarray(cut), 16000, getattr(self, "present_rms_cap_dbfs", None),
                                         getattr(self, "present_a_cap_db", None),
                                         getattr(self, "present_a_floor_db", None))
                if gain_db != 0:
                    self.present_gain_db[present_path] = gain_db
                sf.write(present_path, cut, samplerate=16000)
                self.presentation_source[present_path] = filepath
                saved_paths.append(present_path)
            else:
                saved_paths.append(filepath)

        print(f"音声を保存しました: {output_dir}"
              + (f"（提示は先頭 {self.present_seconds} 秒）" if self.present_seconds else ""))
        return saved_paths
    
    # ------------------------------------------------------------------
    # スタイル転送 公開 API
    # ------------------------------------------------------------------

    def initialize_style_transfer_population(
        self,
        audio_a_path: str,
        audio_b_path: str,
        base_prompt: str = "",
        top_k_styles: int = 5,
        population_size: Optional[int] = None,
        noise_strength_range: Tuple[float, float] = (0.1, 0.4),
        guidance_scale_range: Tuple[float, float] = (3.0, 10.0),
        z0_content: Optional[torch.Tensor] = None,
        style_words_override: Optional[List[str]] = None,
    ) -> Tuple[List[Tuple[StyleTransferGenotype, np.ndarray]], List[Tuple[str, float]]]:
        """スタイル転送の初期個体群を生成する。

        1. 音声Aを VAE エンコードして z0_content を取得
        2. 音声Bの CLAP スコアでスタイル語をランキング
        3. 合成プロンプトを構築
        4. noise_strength / guidance_scale を等間隔サンプリングして個体群を初期化
        5. SDEdit で全個体の音声を生成

        Returns:
            (results, ranked_words):
                results: List[(genotype, waveform)]
                ranked_words: [(word, score), ...] — UI 表示用
        """
        pop_size = population_size or self.population_size

        print("音声Aをエンコード中...")
        if z0_content is None:
            z0_content = self.encode_audio_to_z0(audio_a_path)

        print("音声Bのスタイル語をCLAPでランキング中...")
        ranked_words = self.rank_style_words(
            audio_b_path, style_words=style_words_override, top_k=top_k_styles)
        style_prompt = self.build_style_prompt(base_prompt, ranked_words)
        print(f"スタイルプロンプト: {style_prompt}")

        ns_vals = np.linspace(noise_strength_range[0], noise_strength_range[1], pop_size)
        gs_vals = np.linspace(guidance_scale_range[0], guidance_scale_range[1], pop_size)
        np.random.shuffle(gs_vals)

        genotypes = []
        for i in range(pop_size):
            g = StyleTransferGenotype(
                z0_content=z0_content,
                style_prompt=style_prompt,
                noise_strength=float(ns_vals[i]),
                guidance_scale=float(gs_vals[i]),
                seed=int(np.random.randint(0, 2**32 - 1)),
                mask_start=0.0,
                mask_end=1.0,
                metadata={"prompt": style_prompt, "initialization": "style_transfer"},
            )
            genotypes.append(g)

        self.population.current_generation = genotypes
        self.population.generation_number = 0
        self.population.history = [list(genotypes)]

        print(f"スタイル転送音声を生成中 (個体数={pop_size})...")
        waveforms = self.generate_style_transfer_audio_batch(genotypes)
        results = list(zip(genotypes, waveforms))
        return results, ranked_words

    def evolve_style_transfer_population(
        self,
        selected_indices: List[int],
        mutation_noise_sigma: float = 0.05,
        mutation_gs_sigma: float = 1.0,
        mutation_mask_sigma: float = 0.05,
        elite_count: int = 1,
    ) -> List[Tuple[StyleTransferGenotype, np.ndarray]]:
        """スタイル転送個体群を進化させる。

        選択個体から crossover_style_transfer + mutate_style_transfer で次世代を生成。
        """
        current = self.population.current_generation
        if not selected_indices:
            selected_indices = list(range(min(2, len(current))))

        parents = [current[i] for i in selected_indices if i < len(current)]
        if not parents:
            parents = [current[0]]

        next_gen: List[StyleTransferGenotype] = []

        for i in range(min(elite_count, len(parents))):
            elite = parents[i].clone()
            elite.metadata["elite"] = True
            next_gen.append(elite)

        while len(next_gen) < self.population_size:
            if len(parents) == 1:
                child = mutate_style_transfer(
                    parents[0], noise_sigma=mutation_noise_sigma,
                    gs_sigma=mutation_gs_sigma, mask_sigma=mutation_mask_sigma)
            else:
                p1, p2 = parents[np.random.randint(len(parents))], \
                          parents[np.random.randint(len(parents))]
                child = crossover_style_transfer(p1, p2)
                child = mutate_style_transfer(
                    child, noise_sigma=mutation_noise_sigma,
                    gs_sigma=mutation_gs_sigma, mask_sigma=mutation_mask_sigma)
            next_gen.append(child)

        next_gen = next_gen[:self.population_size]
        self.population.generation_number += 1
        self.population.current_generation = next_gen
        self.population.history.append(list(next_gen))

        waveforms = self.generate_style_transfer_audio_batch(next_gen)
        return list(zip(next_gen, waveforms))

    def get_generation_info(self) -> Dict:
        """
        現在の世代情報を取得
        
        Returns:
            世代情報の辞書
        """
        return {
            "generation_number": self.population.generation_number,
            "population_size": self.population_size,
            "history_length": len(self.population.history),
            "best_count": len(self.population.best_individuals)
        }


def run_iec_session(
    prompt: Optional[str] = None,
    model_name: str = "audioldm-s-full-v2",
    population_size: int = 6,
    duration: float = 5.0,
    output_dir: str = "./output/iec_session",
    max_generations: int = 10
):
    """
    IECセッションを実行 (CLIベース)
    
    Args:
        prompt: 初期プロンプト
        model_name: モデル名
        population_size: 個体数
        duration: 音声長
        output_dir: 出力ディレクトリ
        max_generations: 最大世代数
    """
    # システムの初期化
    iec_system = AudioLDM_IEC(
        model_name=model_name,
        population_size=population_size,
        duration=duration
    )
    
    # 初期個体群を生成
    results = iec_system.initialize_population(prompt=prompt)
    
    # 音声を保存
    saved_paths = iec_system.save_generation_audio(
        results,
        output_dir=output_dir,
        prefix="initial"
    )
    
    print(f"\n初期個体群を生成しました: {len(saved_paths)}個")
    print("音声を聴いて、気に入った個体の番号を選択してください (スペース区切り)")
    
    for _ in range(max_generations):
        print(f"\n--- 第{iec_system.population.generation_number}世代 ---")
        for i, path in enumerate(saved_paths):
            print(f"  [{i}] {os.path.basename(path)}")
        
        # ユーザー入力
        user_input = input("\n選択する個体番号 (例: 0 2 3): ").strip()
        
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("セッションを終了します。")
            break
        
        try:
            selected_indices = [int(x) for x in user_input.split()]
            
            if len(selected_indices) == 0:
                print("少なくとも1つの個体を選択してください。")
                continue
            
            # 次世代を生成
            results = iec_system.evolve_population(selected_indices)
            
            # 音声を保存
            saved_paths = iec_system.save_generation_audio(
                results,
                output_dir=output_dir,
                prefix=f"gen{iec_system.population.generation_number}"
            )
            
        except ValueError as e:
            print(f"エラー: {e}")
            continue
    
    # 履歴を保存
    history_path = os.path.join(output_dir, "iec_history.json")
    iec_system.population.save_history(history_path)
    
    print(f"\n=== IECセッション完了 ===")
    print(f"総世代数: {iec_system.population.generation_number}")
    print(f"出力ディレクトリ: {output_dir}")


if __name__ == "__main__":
    # テスト実行
    run_iec_session(
        prompt="爆発音",
        population_size=4,
        duration=3.0,
        max_generations=5
    )
