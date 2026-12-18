"""生成バックエンド（AudioLDM / MusicLDM）の抽象化。

本手法が生成モデルに要求するのは、条件ベクトル $c$ と初期ノイズ $x_T$ の2入力へ
**独立に介入できること**だけである。その境界を4つの操作に絞って抽象化し、
AudioLDM と MusicLDM を切り替えられるようにする。

    latent_shape      : (C, T, F) — x_T を作るための形
    encode_text       : プロンプト → CLAP text embedding (1, 1, 512)
    get_unconditional : CFG 用の無条件条件（バックエンドが内部で作る場合は None）
    generate          : (c のバッチ, x_T のバッチ) → 波形のリスト

**Phase A の制約（2026-10-07）**
  MusicLDM バックエンドは diffusers の `MusicLDMPipeline.__call__` を使う。
  これは `latents` と `prompt_embeds` を受けるので2入力介入は成立するが、
  生成途中の潜在を取り出せないため次の2つが使えない。
    - 潜在のキャッシュ（`genotype.z0`）
    - 区間インペインティング（バリエーションガチャ）
  どちらも評価対象ではないので Phase A では落とす。
  Phase B でコンポーネント（unet/vae/text_encoder/vocoder/scheduler）を直接使う
  自前 denoise ループに差し替えれば両方戻せる。この抽象化の境界は変わらない。

**`MusicLDMPipeline` は diffusers 0.33.1 で deprecated** であり、バグ修正も機能追加も
入らない。将来削除される可能性があるため `requirements_iec.txt` でバージョンを固定する。
壊れているわけではなく（スパイクで動作確認済み）、非推奨なのはパイプラインという
薄いラッパーだけで、中身の UNet / VAE / CLAP / ボコーダは標準クラスである。
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import torch

# ── 音声長・ステップ数の3つの軸（混同しないこと）──────────────────
#
#   1) 生成長   : 訓練長に固定する。短く生成すると訓練分布から外れて品質が落ちる
#                 （2026-10-06 試聴で確認：長さが同じでも、訓練長で生成して
#                  切り出した方が明らかに良い。潜在格子との整合は無関係だった）
#   2) 提示長   : 利用者に聴かせる長さ。探索コストに直接効く。生成長とは独立に決める
#                 （`AudioLDM_IEC(present_seconds=...)`。保存は常に全長）
#   3) ステップ数: 生成時間にほぼ比例する。品質とコストのトレードオフ
#                 （実測：6個体で 200→19.2秒 / 100→9.9秒 / 50→5.2秒 / 25→2.8秒。
#                  試聴で 50 と 200 の差は聴き取れず、50 を採用）
#
# 採用設定（2026-10-13）: 生成 10.24 秒 / 提示 5.12 秒 / 50 steps
#   → 1世代6個体の生成 5.2 秒、1世代のコスト約 36 秒（旧 80 秒）
#
# 各バックエンドの訓練時の潜在時間長（= 既定の音声長）。
# なお AudioLDM の `duration_to_latent_t_size` は `int(duration * 25.6)` だが、
# 実際の潜在レートは 25 フレーム毎秒（mel 100 fps ÷ vae_scale 4）である。
# 25.6 = 256/10 は「T=256 は 10 秒」と丸めて逆算された定数で、2.4% ずれている。
# そのため duration=10.0 を要求すると T=256 となり、**実際の出力は 10.24 秒**になる
# （duration=2.5 なら 2.56 秒）。下の 10.0 はこのずれを前提に T=256 を得るための値。
# AudioLDM の「音声長は 2.5 秒の倍数のみ」という制約も、この 25.6 の産物である。
TRAINING_DURATION = {
    "audioldm": 10.0,    # latent_t_size=256 / 25.6 フレーム毎秒
    "musicldm": 10.24,   # unet.config.sample_size=256 / 25 フレーム毎秒
}

# 各バックエンドの既定のガイダンスの強さ w（ε∅ + w(εc − ε∅) の形）。
# 段階数は IEC の待ち時間のために減らしているが、w はモデルの既定から動かさない（2026-12-17 実験者の判断）。
#   musicldm 2.0：MusicLDM の論文（DDIM 200 段階・w = 2.0）と diffusers の MusicLDMPipeline の既定
#   audioldm 2.5：AudioLDM の公開実装（audioldm/pipeline.py）の既定
# 2026-12-16 までは MusicLDM でも 2.5 を使っていた（AudioLDM の既定を引き継いだまま見直していなかった）。
# 12-17 の聴き比べ（scripts/listen_guidance_compare.py）で、2.5・3.5 に出る音の崩れが 2.0 では薄かった。
DEFAULT_GUIDANCE = {
    "audioldm": 2.5,
    "musicldm": 2.0,
}

# 各バックエンドの既定の計算精度（生成の部分。文章の符号化はどちらも fp32）。
#   musicldm fp16（2026-12-18 実験者の判断。本実験の時間を縮めるため）：
#     UNet・VAE・ボコーダを fp16 で読み込む（diffusers の MusicLDMPipeline の使用例と同じ
#     torch_dtype=torch.float16）。MusicLDM の公式実装は fp32。
#     scripts/listen_precision_compare.py で、同じ (c, x_T) の音を DDIM 200 段階・fp32 と比べた。
#     メルスペクトログラムの差（dB の差の絶対値の平均、12 個の中央値）は fp32・50 段階が 0.46 dB、
#     fp16・50 段階が 0.47 dB（別の音どうしは 15.6 dB）。6 個の生成は 5.1 秒 → 1.9 秒（RTX A6000）。
#   audioldm fp32：fp16 には対応しない（公開実装のまま）
# 文章の符号化（encode_text）を fp32 のままにするのは、説明文プールの埋め込み（fp32 で作った）や
# 注入帯の cos と同じ尺度で c を作るため。c は進化の計算でも fp32 のまま持ち、生成に渡すときだけ
# fp16 にする（上の確かめも、この形で行った）。
DEFAULT_PRECISION = {
    "audioldm": "fp32",
    "musicldm": "fp16",
}
PRECISIONS = ("fp32", "fp16")


class GenerationBackend:
    """生成バックエンドの共通インタフェース。"""

    name = "base"
    supports_inpaint = False      # 区間インペインティング（バリエーションガチャ）
    supports_latent_cache = False  # genotype.z0 のキャッシュ

    @property
    def latent_shape(self) -> Tuple[int, int, int]:
        raise NotImplementedError

    def set_duration(self, seconds: float) -> None:
        raise NotImplementedError

    def encode_text(self, prompt: str) -> torch.Tensor:
        """プロンプト → CLAP text embedding (1, 1, 512)。L2 正規化済み。"""
        raise NotImplementedError

    def generate(
        self,
        c_batch: torch.Tensor,            # (N, 1, 512)
        x_T_batch: torch.Tensor,          # (N, C, T, F)
        inpaint_x0: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[List[np.ndarray], Optional[torch.Tensor]]:
        """(波形のリスト, 潜在 or None) を返す。"""
        raise NotImplementedError


class AudioLDMBackend(GenerationBackend):
    """既存の AudioLDM ネイティブ実装をそのまま使うバックエンド。

    `latent_diffusion` を公開するので、conditioning モード以外の経路
    （latent GA / transform GA / スタイル転送 / 長尺生成）は従来どおり動く。
    """

    name = "audioldm"
    supports_inpaint = True
    supports_latent_cache = True

    def __init__(self, model_name: str, device: str, duration: float,
                 guidance_scale: float, ddim_steps: int,
                 ckpt_path: Optional[str] = None, precision: str = "fp32"):
        from audioldm.pipeline import build_model, duration_to_latent_t_size

        if precision != "fp32":
            raise ValueError(f"AudioLDM バックエンドは fp32 だけに対応する（指定：{precision}）")
        self.precision = precision
        self.model_name = model_name
        self.device = device
        self.guidance_scale = guidance_scale
        self.ddim_steps = ddim_steps
        self._dur_to_T = duration_to_latent_t_size

        print(f"AudioLDM モデルをロード中: {model_name}")
        self.latent_diffusion = build_model(ckpt_path=ckpt_path, model_name=model_name)
        self.latent_diffusion = self.latent_diffusion.to(device)
        self.latent_diffusion.eval()
        self.latent_diffusion.cond_stage_model.embed_mode = "text"
        self.set_duration(duration)

    @property
    def latent_shape(self) -> Tuple[int, int, int]:
        ld = self.latent_diffusion
        return (ld.channels, ld.latent_t_size, ld.latent_f_size)

    def set_duration(self, seconds: float) -> None:
        self.duration = seconds
        self.latent_diffusion.latent_t_size = self._dur_to_T(seconds)

    def encode_text(self, prompt: str) -> torch.Tensor:
        cond = self.latent_diffusion.cond_stage_model
        orig_mode, orig_prob = cond.embed_mode, cond.unconditional_prob
        cond.embed_mode, cond.unconditional_prob = "text", 0.0
        try:
            with torch.no_grad():
                return cond([prompt, prompt])[0:1].clone()   # (1, 1, 512)
        finally:
            cond.embed_mode, cond.unconditional_prob = orig_mode, orig_prob

    def generate(self, c_batch, x_T_batch, inpaint_x0=None, mask=None):
        n = c_batch.shape[0]
        ld = self.latent_diffusion
        with ld.ema_scope("Conditioning Batch"):
            with torch.no_grad():
                uc = ld.cond_stage_model.get_unconditional_condition(n)
                samples, _ = ld.sample_log(
                    cond=c_batch, batch_size=n, ddim=True,
                    ddim_steps=self.ddim_steps, eta=0.0,
                    unconditional_guidance_scale=self.guidance_scale,
                    unconditional_conditioning=uc,
                    x_T=x_T_batch, mask=mask, x0=inpaint_x0,
                )
                if torch.max(torch.abs(samples)) > 1e2:
                    samples = torch.clip(samples, min=-10, max=10)
                mel = ld.decode_first_stage(samples)
                wf = ld.mel_spectrogram_to_waveform(mel)
        return [wf[i:i + 1] for i in range(n)], samples.detach()


class MusicLDMBackend(GenerationBackend):
    """diffusers の MusicLDMPipeline を使うバックエンド（Phase A）。

    `prompt_embeds`（= $c$）と `latents`（= $x_T$）の両方を受け取れるので
    2入力への独立介入が成立する。CFG の無条件条件はパイプラインが内部で作る。
    """

    name = "musicldm"
    supports_inpaint = False        # __call__ では各ステップの潜在に触れない
    supports_latent_cache = False

    DEFAULT_MODEL = "ucsd-reach/musicldm"

    def __init__(self, model_name: str, device: str, duration: float,
                 guidance_scale: float, ddim_steps: int,
                 ckpt_path: Optional[str] = None, precision: str = "fp16"):
        from diffusers import MusicLDMPipeline

        if model_name in (None, "", "musicldm") or "audioldm" in model_name:
            model_name = self.DEFAULT_MODEL
        if precision not in PRECISIONS:
            raise ValueError(f"未知の計算精度: {precision}（{' / '.join(PRECISIONS)}）")
        self.model_name = model_name
        self.device = device
        self.guidance_scale = guidance_scale
        self.ddim_steps = ddim_steps
        self.precision = precision
        dtype = torch.float16 if precision == "fp16" else torch.float32

        print(f"MusicLDM モデルをロード中: {model_name}（生成 {precision}・文章の符号化 fp32）")
        self.pipe = MusicLDMPipeline.from_pretrained(model_name, torch_dtype=dtype)
        self.pipe = self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        # 文章の符号化と CLAP の音の埋め込みに使う CLAP（いつも fp32）。
        # パイプラインの中の text_encoder は fp32 にできない：diffusers は渡した prompt_embeds を
        # text_encoder の型に合わせ、潜在もその型で作るので、fp16 の UNet と型が合わなくなる。
        if precision == "fp32":
            self.clap = self.pipe.text_encoder
        else:
            from transformers import ClapModel
            self.clap = ClapModel.from_pretrained(
                model_name, subfolder="text_encoder", torch_dtype=torch.float32).to(device).eval()
        self._gen_dtype = dtype

        vc = self.pipe.vocoder.config
        self.sampling_rate = vc.sampling_rate
        # 1 mel フレームあたりの秒数。潜在の時間長は mel フレーム数 / vae_scale_factor
        self._sec_per_mel = float(np.prod(vc.upsample_rates)) / vc.sampling_rate
        self._vae_scale = self.pipe.vae_scale_factor
        self._channels = self.pipe.unet.config.in_channels
        self._f = vc.model_in_dim // self._vae_scale
        self.set_duration(duration)

        train_T = self.pipe.unet.config.sample_size
        print(f"  訓練時の潜在時間長 T={train_T} "
              f"（= {self._T_to_seconds(train_T):.2f} 秒）")
        if self._T != train_T:
            print(f"  ⚠ 現在の設定は T={self._T}（{self.duration} 秒）。"
                  f"訓練長から外れると品質が落ちる")

    # --- 音声長と潜在形状 ---
    def _seconds_to_T(self, seconds: float) -> int:
        return int(round((seconds / self._sec_per_mel) / self._vae_scale))

    def _T_to_seconds(self, T: int) -> float:
        return T * self._vae_scale * self._sec_per_mel

    @property
    def latent_shape(self) -> Tuple[int, int, int]:
        return (self._channels, self._T, self._f)

    def set_duration(self, seconds: float) -> None:
        self.duration = seconds
        self._T = self._seconds_to_T(seconds)

    # --- 2入力 ---
    def encode_text(self, prompt: str) -> torch.Tensor:
        tok = self.pipe.tokenizer(
            [prompt], padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            emb = self.clap.get_text_features(**tok)                 # (1, 512) 正規化済み・fp32
        return emb.unsqueeze(1).clone()                              # (1, 1, 512)

    def generate(self, c_batch, x_T_batch, inpaint_x0=None, mask=None):
        if inpaint_x0 is not None or mask is not None:
            raise NotImplementedError(
                "MusicLDM バックエンド（Phase A）は区間インペインティングに未対応です。"
                "バリエーションガチャは AudioLDM バックエンドでのみ使えます。"
            )
        n = c_batch.shape[0]
        # IEC 側は (N,1,512)・fp32 で持つが、パイプラインは (N,512) を要求する。
        # 型は生成の精度に、ここでだけ合わせる（c と x_T は進化の計算でも記録でも fp32 のまま）
        prompt_embeds = c_batch.reshape(n, -1).to(self.device, dtype=self._gen_dtype)
        with torch.no_grad():
            out = self.pipe(
                prompt_embeds=prompt_embeds,
                latents=x_T_batch.to(self.device, dtype=self._gen_dtype),
                num_inference_steps=self.ddim_steps,
                guidance_scale=self.guidance_scale,
                audio_length_in_s=self.duration,
            )
        audios = np.asarray(out.audios, dtype=np.float32)   # (N, samples)
        return [audios[i:i + 1] for i in range(n)], None


def build_backend(backend: str, model_name: str, device: str,
                  duration: Optional[float], guidance_scale: Optional[float],
                  ddim_steps: int, ckpt_path: Optional[str] = None,
                  precision: Optional[str] = None,
                  ) -> GenerationBackend:
    """バックエンド名から生成バックエンドを作る。

    duration が None の場合は、そのバックエンドの**訓練長**を既定にする。
    guidance_scale が None の場合は、そのバックエンドの**既定の w**（DEFAULT_GUIDANCE）にする。
    precision が None の場合は、そのバックエンドの**既定の計算精度**（DEFAULT_PRECISION）にする。
    """
    backend = (backend or "audioldm").lower()
    cls = {"audioldm": AudioLDMBackend, "musicldm": MusicLDMBackend}.get(backend)
    if cls is None:
        raise ValueError(f"未知のバックエンド: {backend}（audioldm / musicldm）")
    if duration is None:
        duration = TRAINING_DURATION[backend]
    if guidance_scale is None:
        guidance_scale = DEFAULT_GUIDANCE[backend]
    if precision is None:
        precision = DEFAULT_PRECISION[backend]
    return cls(model_name=model_name, device=device, duration=duration,
               guidance_scale=guidance_scale, ddim_steps=ddim_steps,
               ckpt_path=ckpt_path, precision=precision)
