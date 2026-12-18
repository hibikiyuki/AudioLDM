"""
GradioベースのWebインターフェース for AudioLDM-IEC
対話型進化的効果音生成システムのUI
"""

import gradio as gr
import numpy as np
import torch
import os
from typing import List, Optional, Dict, Tuple
from datetime import datetime
import json
import hashlib

from audioldm.iec_pipeline import AudioLDM_IEC
from audioldm.iec import StyleTransferGenotype, ConditioningGenotype, genotype_provenance


class IECInterface:
    """
    Gradio UIのステート管理とロジック
    """
    
    # 各インタラクションログのエントリに複製するメタ情報。
    # 生成条件（model_name / duration / ddim_steps など）はここに含めず、
    # session_meta.json にのみ保存する。
    PER_ENTRY_META_KEYS = ("condition", "participant_id", "target_prompt_id", "order",
                           "task_keyword")

    def __init__(
        self,
        model_name: str = "audioldm-s-full-v2",
        population_size: int = 6,
        duration: float = 5.0,
        output_dir: str = "./output/iec_gradio",
        condition: Optional[str] = None,
        participant_id: Optional[str] = None,
        target_prompt_id: Optional[str] = None,
        task_keyword: Optional[str] = None,
        order: Optional[str] = None,
        injection_band: Optional[Tuple[float, float]] = None,
        prompt_pool: Optional[List[str]] = None,
        pool_embeddings: Optional[Dict] = None,
        pool_embeddings_path: Optional[str] = None,
        translate_backend: str = "auto",
        translate_url: Optional[str] = None,
        backend: str = "audioldm",
        show_directions: bool = False,
        ddim_steps: int = 50,
        guidance_scale: Optional[float] = None,   # None ならバックエンドの既定（backends.DEFAULT_GUIDANCE）
        present_seconds: Optional[float] = None,
        precision: Optional[str] = None,          # None ならバックエンドの既定（backends.DEFAULT_PRECISION）
        cond_crossover: str = "extrapolate",
        extrap_alpha_range: Tuple[float, float] = (1.1, 1.5),
        anchor_floor: Optional[float] = 0.45,
        anchor_follow: float = 0.0,
        selection_feedback: bool = True,
    ):
        self.output_dir = output_dir
        # 第2段階の交叉: "extrapolate"（非選択→選択の先へ延長, 既定）/ "interpolate"（従来）
        self.cond_crossover = cond_crossover
        self.extrap_alpha_range = tuple(extrap_alpha_range)
        self.anchor_floor = anchor_floor
        # c* を毎世代、選択の重心へこの割合だけ寄せる（0 で固定＝従来）
        self.anchor_follow = float(anchor_follow)
        if cond_crossover == "extrapolate":
            print(f"第2段階の交叉: 外挿 alpha~U{self.extrap_alpha_range} / "
                  f"cos(子, c*) の下限 {anchor_floor}")
        else:
            print("第2段階の交叉: 内挿（従来）")
        print(f"c* の追随: {'選択の重心へ ' + str(self.anchor_follow) if self.anchor_follow > 0 else 'なし（固定）'}")
        # False で選択非反映条件（ユーザスタディの対照 N）: 画面・操作・第1段階は提案と同じだが、
        # 第2段階の次世代に選択を使わず、毎世代 c* のまわりから注入だけで作り直す
        # （エリート・外挿・変異・追随なし）。選んだ音は履歴には入る
        self.selection_feedback = bool(selection_feedback)
        if not self.selection_feedback:
            print("第2段階: 選択非反映（毎世代、c* のまわりから注入だけで作り直す）")
        os.makedirs(output_dir, exist_ok=True)
        # 初期化フェーズの方向語を画面に出すか（既定は出さない。上の注記参照）
        self.show_directions = show_directions

        # 手打ちベースライン用の日→英翻訳器。素通しに落ちていないか起動ログで確認すること。
        from audioldm.translate import get_translator
        self.translator = get_translator(
            translate_backend, **({"url": translate_url} if translate_url else {}))
        print(f"翻訳バックエンド: {self.translator.name}")

        print("AudioLDM-IECシステムを初期化中...")
        self.iec_system = AudioLDM_IEC(
            model_name=model_name,
            population_size=population_size,
            duration=duration,
            ga_mode="latent",
            injection_band=injection_band,
            prompt_pool=prompt_pool,
            pool_embeddings=pool_embeddings,
            pool_embeddings_path=pool_embeddings_path,
            backend=backend,
            ddim_steps=ddim_steps,
            guidance_scale=guidance_scale,
            present_seconds=present_seconds,
            precision=precision,
        )

        # ユーザスタディ用のセッションメタ情報
        # condition: "A"(2軸交互探索) / "B"(単軸 CLAP-IEC) など。未指定なら通常利用。
        #
        # 生成条件も必ず記録する。ユーザスタディの公平性は「両条件で音質・バックエンド設定が
        # 完全一致していること」を前提にしており、それを事後に検証できる必要があるため。
        # （launch_iec_demo.py の既定 duration は 5.0 で、2.5秒で回すには明示指定が要る。
        #   指定を忘れたセッションが混ざっても保存データから判別できない、という事故を防ぐ）
        self.session_meta = {
            "condition": condition,
            "participant_id": participant_id,
            "target_prompt_id": target_prompt_id,
            # お題のキーワード（例：「元気の出る曲」）。被験者はこれに近づける
            "task_keyword": task_keyword,
            "order": order,
            # --- 生成条件（事後検証用） ---
            "model_name": model_name,
            "backend_model": getattr(getattr(self.iec_system, "backend", None), "model_name", None),
            "backend": backend,
            "duration": getattr(self.iec_system, "duration", duration),
            "population_size": population_size,
            "guidance_scale": getattr(self.iec_system, "guidance_scale", None),
            "ddim_steps": getattr(self.iec_system, "ddim_steps", None),
            # 生成の計算精度（2026-12-18〜、MusicLDM は fp16。文章の符号化はいつも fp32。backends.DEFAULT_PRECISION）
            "precision": getattr(self.iec_system, "precision", None),
            # 生成長（duration）とは別に、実際に被験者へ提示した長さを記録する
            "present_seconds": present_seconds,
            # 提示する音の大きさの上限（RMS dBFS・A 特性 dB。これより大きい提示用の音は下げた。2026-11-27〜、
            # audioldm/present_level.py）。どの音をどれだけ下げたかは、*_present.wav と全長の *.wav の先頭を比べれば分かる
            "present_rms_cap_dbfs": getattr(self.iec_system, "present_rms_cap_dbfs", None),
            "present_a_cap_db": getattr(self.iec_system, "present_a_cap_db", None),
            # 下限（A 特性 dB。これより小さい提示用の音は上げた。2026-12-05〜、study_v12）
            "present_a_floor_db": getattr(self.iec_system, "present_a_floor_db", None),
            "n_candidate_gen_per_text": getattr(
                self.iec_system, "n_candidate_gen_per_text", None),
            "device": getattr(self.iec_system, "device", None),
            "injection_band": list(injection_band) if injection_band else None,
            "prompt_pool_size": len(prompt_pool) if prompt_pool else None,
            "translate_backend": getattr(self.translator, "name", None),
            "cond_crossover": cond_crossover,
            "extrap_alpha_range": list(extrap_alpha_range),
            "anchor_floor": anchor_floor,
            "anchor_follow": float(anchor_follow),
            "selection_feedback": bool(selection_feedback),
        }

        # セッション状態
        self.current_results: List[Tuple] = []
        self.current_audio_paths: List[str] = []
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        # ユーザスタディ実施時は output/iec_user_study/<participant>/<condition>/ に整理する
        if participant_id:
            self.session_dir = os.path.join(
                output_dir, participant_id, condition or "NA", f"session_{self.session_id}"
            )
        else:
            self.session_dir = os.path.join(output_dir, f"session_{self.session_id}")
        os.makedirs(self.session_dir, exist_ok=True)

        # スタイル転送用の状態
        self.st_results: List[Tuple] = []
        self.st_audio_paths: List[str] = []
        self.st_ranked_words: List[Tuple[str, float]] = []

        # ランダム生成ベースライン（進化なし）用の状態（Exp 5 対照条件）
        self.baseline_results: List[Tuple] = []
        self.baseline_audio_paths: List[str] = []
        self._baseline_round: int = 0

        # テキスト手打ちベースライン用の状態（ユーザスタディ 条件B）
        self.text_baseline_results: List[Tuple] = []
        self.text_baseline_audio_paths: List[str] = []
        self._text_baseline_round: int = 0

        # x_T選択フェーズ用の状態
        self.seed_selection_results: List[Tuple] = []
        self.seed_selection_audio_paths: List[str] = []
        # x_T選択経由でセッションを開始したか（true の場合 evolve は x_T_mode="shared" を強制）
        self._seed_selection_active: bool = False
        # x_TガチャとCLAP-IECの往復ラウンド数（UI表示用、1始まり）
        self._gacha_round: int = 1
        # 初期化（出発点の候補）を出した回数。2回目以降はガチャの回数にも数える
        self._init_count: int = 0
        # 選んだ音の履歴（＝最終候補）。左右で選んだ音が自動で入り、★で任意に追加できる
        self.selection_history: List[Dict] = []

        # ログ
        self.interaction_log = []
        # 直近で個体群を提示した時刻（選好時間 = 提示〜次の選択操作までの経過時間の起点）
        self._presented_at: Optional[datetime] = None

        print(f"セッションID: {self.session_id}")
        print(f"出力ディレクトリ: {self.session_dir}")
    
    def initialize_generation(
        self,
        prompt: str,
        variation_strength: float,
        ga_mode: str = "latent",
        transform_init_std: float = 0.3,
        base_noise_seed_str: str = "",
        cond_slerp_alpha: float = 0.4,
        cond_x_T_seed_str: str = "",
        x_T_mode: str = "inherit",
        weighted_b2: bool = False,
        progress=gr.Progress()
    ) -> Tuple[List, str, str, str]:
        """
        初期世代を生成

        Returns:
            (音声リスト, 情報テキスト, ステータスメッセージ, x_T seed入力欄の値)
        """
        progress(0, desc="初期個体群を生成中...")
        compute_started_at = datetime.now()

        try:
            # 変換行列モード用パラメータを反映
            if ga_mode == "transform":
                self.iec_system.transform_init_std = transform_init_std
                self.iec_system._shared_base_noise = None  # 初期化時はリセット

            base_noise_seed: Optional[int] = None
            if base_noise_seed_str.strip():
                try:
                    base_noise_seed = int(base_noise_seed_str.strip())
                except ValueError:
                    pass

            effective_prompt = prompt.strip() if prompt.strip() else None

            # conditioning モード: プロンプト未指定の場合はプール embedding のみで初期化する
            if ga_mode == "conditioning":
                cond_x_T_seed: Optional[int] = None
                if cond_x_T_seed_str.strip():
                    try:
                        cond_x_T_seed = int(cond_x_T_seed_str.strip())
                    except ValueError:
                        pass
                self.iec_system.ga_mode = "conditioning"
                self.current_results = self.iec_system.initialize_population_conditioning(
                    prompt=effective_prompt or "",
                    slerp_alpha=cond_slerp_alpha,
                    x_T_seed=cond_x_T_seed,
                    x_T_mode=x_T_mode,
                    weighted_b2=weighted_b2,
                )
            else:
                self.current_results = self.iec_system.initialize_population(
                    prompt=effective_prompt,
                    variation_strength=variation_strength,
                    ga_mode=ga_mode,
                    base_noise_seed=base_noise_seed,
                )

            mode_labels = {"transform": "変換行列モード", "z0": "z0潜在表現モード", "latent": "潜在ノイズモード", "conditioning": "条件付けベクトルモード"}
            mode_label = mode_labels.get(ga_mode, "潜在ノイズモード")
            if effective_prompt:
                message = f"[{mode_label}] プロンプト '{effective_prompt}' から初期個体群を生成しました"
            else:
                message = f"[{mode_label}] ランダムな初期個体群を生成しました"
            
            progress(0.5, desc="音声を保存中...")
            
            # 音声を保存
            self.current_audio_paths = self.iec_system.save_generation_audio(
                self.current_results,
                output_dir=self.session_dir,
                prefix=f"gen{self.iec_system.population.generation_number:03d}"
            )
            
            # ログに記録（生成所要時間を計測）
            presented_at = datetime.now()
            compute_seconds = (presented_at - compute_started_at).total_seconds()
            self._log({
                "timestamp": presented_at.isoformat(),
                "action": "initialize",
                "prompt": prompt,
                "generation": self.iec_system.population.generation_number,
                "population_size": len(self.current_results),
                "compute_seconds": compute_seconds,
            })
            # 次の選択操作までの選好時間計測の起点を記録
            self._presented_at = presented_at

            progress(1.0, desc="完了!")
            
            # 音声コンポーネント用のリストを作成
            audio_list = [path for path in self.current_audio_paths]
            
            # 情報テキスト
            info = self._get_generation_info()

            # conditioning モードでは実際に使用された x_T seed を入力欄に反映する
            # （未指定時に自動生成されたseedも含め、再現用に表示する）
            if ga_mode == "conditioning":
                seed_str = str(self.iec_system._x_T_seed)
            else:
                seed_str = cond_x_T_seed_str

            return audio_list, info, message, seed_str

        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return [], "", error_msg, cond_x_T_seed_str

    def run_seed_selection(
        self,
        prompt: str,
        n_candidates: int,
        x_T_seed_str: str = "",
        per_candidate_c: bool = False,
        progress=gr.Progress(),
    ) -> Tuple[List, str, str]:
        """x_T選択フェーズ／初期化フェーズの候補個体群を生成する。

        per_candidate_c=False（従来の x_Tガチャ）:
            全個体が同一の conditioning（base prompt の CLAP embedding）を持ち、
            x_T のみが異なる。音色・質感の差だけを比較試聴できる。

        per_candidate_c=True（**初期化フェーズ**）:
            候補ごとにプールから異なるプロンプトを引いて c_i を割り当てる。
            利用者はプロンプトを一度も入力せずに出発点 (c*, x_T*) を選べる。

        x_T_seed_str を指定すると、候補群を生成する乱数列（各候補のx_T）が
        その seed から再現可能になる。空欄の場合はランダムなseedが自動生成される。

        Returns:
            (音声リスト, ステータスメッセージ, x_T seed入力欄の値)
        """
        progress(0, desc="候補を生成中...")

        try:
            effective_prompt = prompt.strip() if prompt.strip() else None

            x_T_seed: Optional[int] = None
            if x_T_seed_str.strip():
                try:
                    x_T_seed = int(x_T_seed_str.strip())
                except ValueError:
                    pass

            self.iec_system.ga_mode = "conditioning"
            # 初期化をやり直すと右は消える。戻る前の右の控えも捨てる（study_v15）
            self._stage2_snapshot = None
            # 初期化の引き直しもガチャの1回として数える（「ガチャ1回目」が重ならないように）
            init_count = getattr(self, "_init_count", 0)
            if init_count > 0:
                self._gacha_round += 1
            self._init_count = init_count + 1
            self.seed_selection_results = self.iec_system.initialize_population_seed_selection(
                prompt="" if per_candidate_c else (effective_prompt or ""),
                n_candidates=int(n_candidates),
                x_T_seed=x_T_seed,
                per_candidate_c=per_candidate_c,
            )

            progress(0.7, desc="音声を保存中...")
            self.seed_selection_audio_paths = self.iec_system.save_generation_audio(
                self.seed_selection_results,
                output_dir=self.session_dir,
                prefix="seed_selection",
            )

            cand_prompts = [
                g.metadata.get("base_prompt", "") for g, _ in self.seed_selection_results
            ]

            self._log({
                "timestamp": datetime.now().isoformat(),
                "action": "initialization" if per_candidate_c else "seed_selection",
                "prompt": "" if per_candidate_c else prompt,
                "per_candidate_c": per_candidate_c,
                # 初期化フェーズでプールのどの方向を提示したか（到達範囲の検証用）
                "candidate_prompts": cand_prompts if per_candidate_c else None,
                "n_candidates": int(n_candidates),
                "x_T_seed": self.iec_system._x_T_seed,
                "gacha_round": self._gacha_round,
                # 何回目の初期化か（2以上＝引き直し。選択の履歴は持ち越さない）
                "init_count": self._init_count,
            })

            progress(1.0, desc="完了!")
            if per_candidate_c:
                message = (
                    f"🎲 出発点の候補（{len(self.seed_selection_results)}個）を生成しました。"
                    "気に入った音を1つ選んでください。"
                )
                # 方向語は**既定で被験者に見せない**。
                # 初期化を c 未固定にしたのは「一度も言語化しない」ためであり、
                # 語を提示すると被験者が音ではなく語で選ぶ余地が生まれて前提が崩れる。
                # ログ（candidate_prompts）には必ず残すので、実験者は事後に確認できる。
                # 開発・パイロット時に確認したいときだけ show_directions=True にする。
                if self.show_directions:
                    message += "\n［実験者用］方向: " + "／".join(cand_prompts)
            else:
                message = (
                    f"🎯 x_T候補（{len(self.seed_selection_results)}個）を生成しました。"
                    "気に入った音を1つ選んでください。"
                )
            # 未指定時に自動生成されたseedも含め、再現用に入力欄へ反映する
            seed_str = str(self.iec_system._x_T_seed)
            return self.seed_selection_audio_paths, message, seed_str

        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return [], error_msg, x_T_seed_str

    def select_seed_winner(
        self,
        winner_label: Optional[str],
        cond_slerp_alpha: float,
        weighted_b2: bool = False,
        progress=gr.Progress(),
    ) -> Tuple[List, str, str, str]:
        """x_T選択フェーズで選んだ個体の x_T を以後の世代で共有する固定 x_T として
        確定し、IEC初期個体群（第0世代）を生成する。

        Returns:
            (音声リスト, 情報テキスト, ステータスメッセージ, x_T seed入力欄の値)
        """
        if not winner_label:
            return (self.current_audio_paths, self._get_generation_info(),
                    "⚠️ x_T候補を1つ選択してください", "")

        progress(0, desc="選ばれたノイズでIEC初期個体群を生成中...")
        compute_started_at = datetime.now()
        winner_index = int(winner_label.split()[-1])
        is_gacha_return = self.iec_system._seed_selection_base_embedding is not None
        # 左で選んで右へ進む＝持ち帰りを確定する。戻る前の右には戻らない（study_v15）
        self._stage2_snapshot = None
        # 選んだ時点で履歴に残す（生成後は候補群が別物になる）
        self.add_to_history(self.make_gacha_final_pick(winner_index), "selected")

        try:
            self.current_results = self.iec_system.select_seed_winner(
                winner_index=winner_index,
                slerp_alpha=cond_slerp_alpha,
                weighted_b2=weighted_b2,
            )
            self._seed_selection_active = True

            progress(0.7, desc="音声を保存中...")
            self.current_audio_paths = self.iec_system.save_generation_audio(
                self.current_results,
                output_dir=self.session_dir,
                prefix=f"gen{self.iec_system.population.generation_number:03d}"
            )

            presented_at = datetime.now()
            compute_seconds = (presented_at - compute_started_at).total_seconds()
            self._log({
                "timestamp": presented_at.isoformat(),
                "action": "seed_selection_choice",
                "winner_index": winner_index,
                "gacha_round": self._gacha_round,
                "is_gacha_return": is_gacha_return,
                "generation": self.iec_system.population.generation_number,
                "population_size": len(self.current_results),
                "compute_seconds": compute_seconds,
            })
            self._presented_at = presented_at

            progress(1.0, desc="完了!")
            audio_list = [path for path in self.current_audio_paths]
            info = self._get_generation_info()
            if is_gacha_return:
                message = (
                    f"🔄 ラウンド{self._gacha_round}: 候補{winner_index}のx_Tを採用し、"
                    "選択個体のCLAP embedding (c*) を継承してIECを再開しました"
                )
            else:
                message = f"🎯 候補{winner_index}のx_Tを採用してIECを開始しました"
            seed_str = str(self.iec_system._x_T_seed)

            return audio_list, info, message, seed_str

        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return self.current_audio_paths, self._get_generation_info(), error_msg, ""

    def return_to_gacha(
        self,
        selected_checkboxes: List[int],
        n_candidates: int,
        lock_region: bool = False,
        regen_start: float = 0.5,
        regen_end: float = 1.0,
        progress=gr.Progress(),
    ) -> Tuple[List, str, str]:
        """x_TガチャとCLAP-IECの行き来: 選択individualのCLAP embeddingを c* として
        新たな x_T候補群を生成する。

        c* はそのまま次のIEC初期個体群（select_seed_winnerで確定後）の c_base として
        継承される。ユーザはこの後、表示されたx_T候補から1つ選んで
        「✅ 選んだx_TでIECを開始」を押すことで、c* を保ったまま新しい音響テクスチャ
        でIECを再開できる。

        lock_region=True の場合、c* に加えてその個体の音声のうち区間
        [regen_start, regen_end] 以外を潜在空間で固定する。意味軸だけでなく音響的な
        内容も部分的に引き継ぐため、往復してもテーマが崩れにくい。

        Returns:
            (音声リスト, ステータスメッセージ, x_T seed入力欄の値)
        """
        if self.iec_system.ga_mode != "conditioning":
            return (self.seed_selection_audio_paths,
                    "⚠️ Conditioningモードでのみ利用できます", "")
        if not self.iec_system.population.current_generation:
            return (self.seed_selection_audio_paths,
                    "⚠️ 先に初期個体群を生成してください", "")
        if len(selected_checkboxes) != 1:
            return (self.seed_selection_audio_paths,
                    "⚠️ c*として継承する個体を1つだけ選択してください", "")
        if lock_region and float(regen_start) >= float(regen_end):
            return (self.seed_selection_audio_paths,
                    "⚠️ 再生成区間は 開始% < 終了% にしてください", "")

        progress(0, desc="選択個体のCLAP embeddingでx_T候補を生成中...")
        index = selected_checkboxes[0]
        self.add_to_history(self.make_iec_final_pick(index), "returned")
        # 戻る直前の右の状態を控える（左で選ばずに右を続けるとき resume_stage2 で戻す。study_v15）。
        # 左で選ばないまま、もう一度戻った（左の出し直し）なら、先に右の状態へ戻してから戻り直す。
        # 左で選んで右へ進む（select_seed_winner）か、初期化をやり直す（run_seed_selection）と捨てる
        redraw = getattr(self, "_stage2_snapshot", None) is not None
        if redraw:
            self.iec_system.restore_stage2(self._stage2_snapshot)
        snap = getattr(self.iec_system, "snapshot_stage2", None)
        self._stage2_snapshot = snap() if snap else None

        try:
            # 選択非反映条件（N）では、持ち帰った音で c* を置き換えない。置き換えると
            # 「選んだ音のまわりから次の候補を作る」経路になり、選択が次の生成に返ってしまう。
            # 画面とメッセージは P と同じにする（違いは参加者に伏せる）
            keep_anchor = not getattr(self, "selection_feedback", True)
            returned_prov = (genotype_provenance(self.current_results[index][0])
                             if index < len(self.current_results) else None)
            self.seed_selection_results = self.iec_system.start_gacha_from_individual(
                index=index, n_candidates=int(n_candidates),
                regen_start=float(regen_start) if lock_region and not keep_anchor else None,
                regen_end=float(regen_end) if lock_region and not keep_anchor else None,
                keep_anchor=keep_anchor,
            )
            self._seed_selection_active = True

            progress(0.7, desc="音声を保存中...")
            self.seed_selection_audio_paths = self.iec_system.save_generation_audio(
                self.seed_selection_results,
                output_dir=self.session_dir,
                prefix="seed_selection",
            )

            regen_meta = self.seed_selection_results[0][0].metadata
            self._gacha_round += 1
            self._log({
                "timestamp": datetime.now().isoformat(),
                "action": "return_to_gacha",
                "source_index": index,
                # 左で選ばないまま、もう一度戻った（左の出し直し。study_v15）
                "redraw": redraw,
                # 持ち帰った音の出自と、それで c* が置き換わったか（N では常に False）
                "source_provenance": returned_prov,
                "anchor_kept": keep_anchor,
                "c_star_changed": bool(getattr(self.iec_system, "_last_return_c_star_changed", False)),
                "anchor_replaced": getattr(self.iec_system, "_anchor_replaced", 0),
                "selection_feedback": getattr(self, "selection_feedback", True),
                "gacha_round": self._gacha_round,
                "generation": self.iec_system.population.generation_number,
                "x_T_seed": self.iec_system._x_T_seed,
                "lock_region": bool(lock_region),
                "regen_start": regen_meta.get("regen_start"),
                "regen_end": regen_meta.get("regen_end"),
                "regen_seconds": regen_meta.get("regen_seconds"),
            })

            progress(1.0, desc="完了!")
            regen_note = ""
            if regen_meta.get("regen_seconds"):
                regen_note = (f"区間{regen_meta['regen_start']:.0%}〜"
                              f"{regen_meta['regen_end']:.0%}を塗り直して")
            message = (
                f"🔄 ラウンド{self._gacha_round}: 個体{index}のCLAP embeddingを継承し"
                f"{regen_note}x_T候補（{len(self.seed_selection_results)}個）を生成しました。"
                "気に入った音を1つ選んでください。"
            )
            seed_str = str(self.iec_system._x_T_seed)
            return self.seed_selection_audio_paths, message, seed_str

        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return self.seed_selection_audio_paths, error_msg, ""

    def resume_stage2(self) -> bool:
        """ガチャへ戻った後、左で選ばずに右（第2段階）を続ける（study_v15、左に戻っても右を消さない）。

        戻る直前の右の状態（共有の x_T・乱数列・持ち帰りの記録）に戻す。右の個体群と c* は
        ガチャで変わらないので、そのまま次の世代を作れる。控えがなければ（戻っていない）何もしない。
        左の候補はそのまま残るが、右を続けた後はそこから右へは進めない（画面が止める）。"""
        snap = getattr(self, "_stage2_snapshot", None)
        if snap is None:
            return False
        self.iec_system.restore_stage2(snap)
        self._stage2_snapshot = None
        self._log({
            "timestamp": datetime.now().isoformat(),
            "action": "resume_right",
            "gacha_round": self._gacha_round,
            "generation": self.iec_system.population.generation_number,
            # N では常に False（戻しても c* は出発点のまま）。P は戻した後の c* を置き換えていない
            "anchor_replaced": getattr(self.iec_system, "_anchor_replaced", 0),
        })
        return True

    def run_variation_gacha(
        self,
        candidate_index: int,
        n_candidates: int,
        regen_start: float = 0.5,
        regen_end: float = 1.0,
        progress=gr.Progress(),
    ) -> Tuple[List, str, str]:
        """バリエーションガチャ: 選んだx_T候補の区間 [regen_start, regen_end] だけを
        塗り直して振り直す。

        「この質感は良いが、もう少し違うバリエーションが欲しい」ときの入口。
        候補群は固定領域を共有しつつ再生成区間が分岐するため、質感軸の中を局所的に
        探索できる。中間区間を指定すれば両端が固定される（音質を左右するのは区間の
        位置ではなく幅で、狭いほど元に近くなる）。
        conditioning は元のラウンドと同一のまま。

        Returns:
            (音声リスト, ステータスメッセージ, x_T seed入力欄の値)
        """
        if not self.seed_selection_results:
            return (self.seed_selection_audio_paths,
                    "⚠️ 先に「x_Tを生成」を押してください", "")
        if not (0 <= candidate_index < len(self.seed_selection_results)):
            return (self.seed_selection_audio_paths,
                    "⚠️ 塗り直したい候補を1つ選択してください", "")
        if float(regen_start) >= float(regen_end):
            return (self.seed_selection_audio_paths,
                    "⚠️ 再生成区間は 開始% < 終了% にしてください", "")

        progress(0, desc="区間を塗り直してx_T候補を生成中...")

        try:
            self.seed_selection_results = self.iec_system.start_variation_gacha_from_candidate(
                index=candidate_index,
                n_candidates=int(n_candidates),
                regen_start=float(regen_start),
                regen_end=float(regen_end),
            )
            self._seed_selection_active = True

            progress(0.7, desc="音声を保存中...")
            self.seed_selection_audio_paths = self.iec_system.save_generation_audio(
                self.seed_selection_results,
                output_dir=self.session_dir,
                prefix="seed_selection",
            )

            regen_meta = self.seed_selection_results[0][0].metadata
            self._gacha_round += 1
            self._log({
                "timestamp": datetime.now().isoformat(),
                "action": "variation_gacha",
                "anchor_index": candidate_index,
                "gacha_round": self._gacha_round,
                "generation": self.iec_system.population.generation_number,
                "x_T_seed": self.iec_system._x_T_seed,
                "regen_start": regen_meta.get("regen_start"),
                "regen_end": regen_meta.get("regen_end"),
                "regen_seconds": regen_meta.get("regen_seconds"),
            })

            progress(1.0, desc="完了!")
            message = (
                f"🔁 ラウンド{self._gacha_round}: 候補{candidate_index}の区間"
                f"{regen_meta['regen_start']:.0%}〜{regen_meta['regen_end']:.0%}"
                f"（{regen_meta['regen_seconds']:.2f}秒）を塗り直して"
                f"x_T候補（{len(self.seed_selection_results)}個）を生成しました。"
                "気に入った音を1つ選んでください。"
            )
            seed_str = str(self.iec_system._x_T_seed)
            return self.seed_selection_audio_paths, message, seed_str

        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return self.seed_selection_audio_paths, error_msg, ""

    def evolve_generation(
        self,
        selected_checkboxes: List[int],
        mutation_rate: float,
        mutation_strength: float,
        elite_count: int,
        fresh_count: int = 1,
        crossover_mode: str = "z0",
        sdedit_strength: float = 0.0,
        p_mut: float = 0.5,
        mutation_mu_min: float = 0.10,
        mutation_mu_max: float = 0.25,
        random_sample_count: int = 1,
        random_b1_count: int = 0,
        x_T_mode: str = "inherit",
        weighted_b2: bool = False,
        progress=gr.Progress()
    ) -> Tuple[List, str, str, str]:
        """次世代を生成する。

        Returns:
            (音声リスト, 情報テキスト, ステータスメッセージ, 収束警告テキスト)
        """
        progress(0, desc="選択を確認中...")

        # x_T選択経由でセッションを開始した場合、x_T はそこで選んだものに固定する
        if self._seed_selection_active:
            x_T_mode = "shared"

        # 選好時間: 前世代の提示〜本選択操作までの経過時間
        selection_clicked_at = datetime.now()
        selection_seconds = (
            (selection_clicked_at - self._presented_at).total_seconds()
            if self._presented_at is not None else None
        )

        if not selected_checkboxes or len(selected_checkboxes) == 0:
            return (self.current_audio_paths, self._get_generation_info(),
                    "少なくとも1つの個体を選択してください", "")

        convergence_text = ""
        conv_info: Dict = {}
        # 選択した世代（＝いま提示している世代）の各個体の出自。
        # 注入は選択の履歴を持たないので、毎世代の画面に「進化した個体」と
        # 「無作為に引いた個体」が並ぶ。どちらが選ばれやすいかが進化の寄与の指標になる
        presented = [genotype_provenance(g) for g, *_ in self.current_results]
        presented_origins = [p["origin"] for p in presented]
        selected_origins = [presented_origins[i] for i in selected_checkboxes
                            if i < len(presented_origins)]
        # ガチャから戻ると c* が進化個体に入れ替わり、注入もその履歴を受け継ぐ。
        # origin だけでは区別できないので、選択の履歴を持つかを別に残す
        presented_carries = [p["carries_selection"] for p in presented]
        compute_started_at = datetime.now()
        try:
            progress(0.2, desc=f"{len(selected_checkboxes)}個の親個体から次世代を生成中...")

            if self.iec_system.ga_mode == "conditioning":
                # 選んだ個体は進化の前に履歴へ（進化後は個体群が入れ替わる）
                for i in selected_checkboxes:
                    self.add_to_history(self.make_iec_final_pick(i), "selected")
                feedback = getattr(self, "selection_feedback", True)
                if not feedback:
                    # 選択非反映条件: 全枠を c* のまわりの注入にし、c* も動かさない
                    elite_count, random_sample_count = 0, self.iec_system.population_size
                self.current_results, conv_info = self.iec_system.evolve_population_conditioning(
                    selected_indices=selected_checkboxes,
                    mutation_mu_range=(float(mutation_mu_min), float(mutation_mu_max)),
                    p_mut=float(p_mut),
                    elite_count=int(elite_count),
                    random_sample_count=int(random_sample_count),
                    random_b1_count=int(random_b1_count),
                    x_T_mode=x_T_mode,
                    weighted_b2=weighted_b2,
                    crossover_type=self.cond_crossover,
                    extrap_alpha_range=self.extrap_alpha_range,
                    anchor_floor=self.anchor_floor,
                    anchor_follow=getattr(self, "anchor_follow", 0.0) if feedback else 0.0,
                )
                if not feedback:
                    # 交叉の枠が無いので、外挿・内挿のどちらも使っていない
                    conv_info["crossover_type"] = "none"
                convergence_text = self._format_convergence_warning(conv_info)
            else:
                self.current_results = self.iec_system.evolve_population(
                    selected_indices=selected_checkboxes,
                    mutation_rate=mutation_rate,
                    mutation_strength=mutation_strength,
                    elite_count=elite_count,
                    fresh_count=fresh_count,
                    crossover_mode=crossover_mode,
                    sdedit_strength=sdedit_strength,
                )

            progress(0.7, desc="音声を保存中...")

            self.current_audio_paths = self.iec_system.save_generation_audio(
                self.current_results,
                output_dir=self.session_dir,
                prefix=f"gen{self.iec_system.population.generation_number:03d}"
            )

            presented_at = datetime.now()
            compute_seconds = (presented_at - compute_started_at).total_seconds()
            self._log({
                "timestamp": presented_at.isoformat(),
                "action": "evolve",
                "selected_indices": selected_checkboxes,
                "generation": self.iec_system.population.generation_number,
                "mutation_rate": mutation_rate,
                "mutation_strength": mutation_strength,
                "elite_count": elite_count,
                "fresh_count": fresh_count,
                "crossover_mode": crossover_mode,
                "sdedit_strength": sdedit_strength,
                "p_mut": p_mut,
                "mutation_mu_min": mutation_mu_min,
                "mutation_mu_max": mutation_mu_max,
                "random_sample_count": random_sample_count,
                "random_b1_count": random_b1_count,
                "x_T_mode": x_T_mode,
                # 第2段階で実際に使った交叉（外挿指定でも全個体選択なら内挿にフォールバック）
                "cond_crossover": conv_info.get("crossover_type"),
                # 錨（c*）が第2段階の開始時からどれだけ動いたか（追随なしなら 1.0）
                "anchor_cos_to_start": conv_info.get("anchor_cos_to_start"),
                # 注入の α（第2段階の初期個体群と同じ値）
                "inject_alpha": conv_info.get("inject_alpha"),
                # False なら選択非反映条件（選んだ音を次の候補に使っていない）
                "selection_feedback": getattr(self, "selection_feedback", True),
                "presented_origins": presented_origins,
                "selected_origins": selected_origins,
                "presented_carries_selection": presented_carries,
                # 選択個体の集団多様性と重心移動（探索の縮み・停滞の事後分析用）
                "diversity": conv_info.get("diversity"),
                "centroid_dist": conv_info.get("centroid_dist"),
                # 選好時間: 前世代の提示〜本選択操作までの経過秒数（聴取・比較・選択に要した時間）
                "selection_seconds": selection_seconds,
                # 世代生成所要時間: ボタン押下〜音声提示までの計算時間（待ち時間の評価用）
                "compute_seconds": compute_seconds,
            })
            # 次の選好時間計測の起点を更新
            self._presented_at = presented_at

            progress(1.0, desc="完了!")

            audio_list = [path for path in self.current_audio_paths]
            info = self._get_generation_info()
            message = f"第{self.iec_system.population.generation_number}世代を生成しました (親個体: {len(selected_checkboxes)}個)"

            return audio_list, info, message, convergence_text

        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return self.current_audio_paths, self._get_generation_info(), error_msg, ""

    @staticmethod
    def _format_convergence_warning(conv_info: dict) -> str:
        """収束情報を Markdown 警告テキストに変換する。"""
        lines = []
        if conv_info.get("centroid_converged"):
            lines.append("**収束警告**: 選択重心が 2 世代連続で安定しています。探索が停滞している可能性があります。")
        if conv_info.get("diversity_low"):
            lines.append("**多様性低下**: 集団の平均ペアワイズ距離が低下しています。ランダムサンプルで多様性を補完します。")
        if conv_info.get("centroid_dist") is not None:
            d = conv_info["centroid_dist"]
            div = conv_info.get("diversity", 0.0)
            lines.append(f"重心変化: {d:.4f} | 集団多様性: {div:.4f}")
        return "\n\n".join(lines)
    
    def generate_random_baseline(
        self,
        prompt: str,
        x_T_seed_str: str = "",
        progress=gr.Progress()
    ) -> Tuple[List, str, str, str]:
        """ランダム生成ベースライン（進化なし）の1ラウンドを生成する。

        Exp 5 の対照条件用インターフェース: 選択履歴・前ラウンドの情報を一切
        参照せず、毎回プロンプトプールから独立にサンプリングして音声を生成する。
        IEC 駆動の進化（選択→淘汰→交叉→変異）と比較するためのベースライン。

        x_T_seed_str を指定すると、その seed から x_T を再現する。x_T選択フェーズの
        winner seed をここに渡せば「x_T を制御した上で進化計算の有無だけが異なる」
        比較ができる。空欄の場合はランダムなseedを自動生成し、入力欄に書き戻す
        （以後のラウンドで再利用できるようにするため）。

        Returns:
            (音声リスト, 情報テキスト, ステータスメッセージ, x_T seed入力欄の値)
        """
        progress(0, desc="ランダム個体群を生成中...")
        compute_started_at = datetime.now()
        self._baseline_round += 1

        try:
            effective_prompt = prompt.strip() if prompt.strip() else None

            x_T_seed: Optional[int] = None
            if x_T_seed_str.strip():
                try:
                    x_T_seed = int(x_T_seed_str.strip())
                except ValueError:
                    pass

            self.baseline_results = self.iec_system.generate_random_baseline_population(
                prompt=effective_prompt,
                x_T_seed=x_T_seed,
            )
            used_x_T_seed = self.baseline_results[0][0].metadata.get("x_T_seed")

            progress(0.7, desc="音声を保存中...")
            self.baseline_audio_paths = self.iec_system.save_generation_audio(
                self.baseline_results,
                output_dir=self.session_dir,
                prefix=f"baseline{self._baseline_round:03d}",
            )

            presented_at = datetime.now()
            compute_seconds = (presented_at - compute_started_at).total_seconds()
            self._log({
                "timestamp": presented_at.isoformat(),
                "action": "random_baseline",
                "prompt": prompt,
                "round": self._baseline_round,
                "population_size": len(self.baseline_results),
                "compute_seconds": compute_seconds,
                "x_T_seed": used_x_T_seed,
            })

            progress(1.0, desc="完了!")
            audio_list = [path for path in self.baseline_audio_paths]
            info = (
                "### 📊 ベースライン情報\n\n"
                f"- **ラウンド**: {self._baseline_round}\n"
                f"- **個体数**: {len(self.baseline_results)}\n"
                f"- **セッションID**: {self.session_id}\n"
                f"- **x_T seed**: {used_x_T_seed}\n"
                "- *進化機構は使用しません。各ラウンドはプールからの独立サンプリングです*"
            )
            message = f"🎲 ランダム個体群（ラウンド {self._baseline_round}）を生成しました（進化なし・ベースライン）"
            seed_str = str(used_x_T_seed)
            return audio_list, info, message, seed_str

        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return self.baseline_audio_paths, "", error_msg, x_T_seed_str

    def _translate_prompt(self, text: str) -> Tuple[str, dict]:
        """プロンプトを英訳する。翻訳器が未設定なら素通しする。

        翻訳器はここだけで参照する。テストが `object.__new__` で
        インスタンスを組み立てる場合に備え、未設定でも動くようにしてある。
        """
        translator = getattr(self, "translator", None)
        if translator is None:
            return text, {"backend": "none", "translated": False}
        return translator.translate(text)

    def generate_text_baseline(
        self,
        prompt: str,
        progress=gr.Progress()
    ) -> Tuple[List, str, str]:
        """テキスト手打ちベースライン（ユーザスタディ 条件B）の1回分を生成する。

        入力プロンプトを全候補の意味(c)として共有し、各候補は独立なランダム x_T を
        持つ（毎回新しい seed・テクスチャ制御不能）。進化・選択の次世代への反映は
        行わない純粋な text-to-audio。ユーザは「生成→試聴→プロンプト書き換え→再生成」
        を繰り返す。

        `selection_seconds` は前回提示〜今回の生成操作までの経過（＝プロンプトを
        考え・打ち込むのに要した時間の代理指標）として記録する。

        Returns:
            (音声リスト, 情報テキスト, ステータスメッセージ)
        """
        progress(0, desc="テキストから生成中...")
        clicked_at = datetime.now()
        # 提示〜次の生成までの経過（言語化に要した時間の代理）
        selection_seconds = (
            (clicked_at - self._presented_at).total_seconds()
            if self._presented_at is not None else None
        )

        if not prompt or not prompt.strip():
            return self.text_baseline_audio_paths, "", "⚠️ プロンプトを入力してください"

        compute_started_at = datetime.now()
        self._text_baseline_round += 1

        # 日本語で書かれていれば英訳してから生成に渡す。訳文は UI に表示し、
        # 被験者が意図と違う訳に気づいて書き直せるようにする（§9.1）。
        prompt_ja = prompt.strip()
        prompt_en, tr_info = self._translate_prompt(prompt_ja)
        prompt_en = prompt_en.strip() or prompt_ja
        # 逆翻訳。英語が読めない被験者でも訳の妥当性を判断できるようにする
        back_ja = None
        if tr_info.get("translated"):
            translator = getattr(self, "translator", None)
            back_ja = translator.back_translate(prompt_en) if translator else None

        try:
            # 各生成を別「世代」として保存し、多様性分析が世代推移を追えるようにする
            self.iec_system.population.generation_number = self._text_baseline_round
            self.text_baseline_results = self.iec_system.generate_text_baseline_population(
                prompt=prompt_en,
            )

            progress(0.7, desc="音声を保存中...")
            # 最終候補に控えるときは、入力欄の現在の文字列ではなく
            # 実際にこの候補群を生んだプロンプトを記録する（控える前に書き換えられうる）
            self._text_baseline_last_prompt = {"ja": prompt_ja, "en": prompt_en}
            self.text_baseline_audio_paths = self.iec_system.save_generation_audio(
                self.text_baseline_results,
                output_dir=self.session_dir,
                prefix=f"text{self._text_baseline_round:03d}",
            )

            used_seeds = [g.metadata.get("x_T_seed") for g, _ in self.text_baseline_results]
            presented_at = datetime.now()
            compute_seconds = (presented_at - compute_started_at).total_seconds()
            self._log({
                "timestamp": presented_at.isoformat(),
                "action": "text_baseline_generate",
                "prompt": prompt_en,
                "prompt_ja": prompt_ja,
                "prompt_en": prompt_en,
                "translated": tr_info.get("translated", False),
                "translate_backend": tr_info.get("backend"),
                "back_translation_ja": back_ja,
                "round": self._text_baseline_round,
                "population_size": len(self.text_baseline_results),
                "selection_seconds": selection_seconds,
                "compute_seconds": compute_seconds,
                "x_T_seeds": used_seeds,
            })
            # 次の生成までの経過計測の起点を更新
            self._presented_at = presented_at

            progress(1.0, desc="完了!")
            audio_list = [path for path in self.text_baseline_audio_paths]
            info = (
                "### ⌨️ テキスト生成情報\n\n"
                f"- **生成回数**: {self._text_baseline_round}\n"
                f"- **候補数**: {len(self.text_baseline_results)}\n"
                f"- **入力**: {prompt_ja}\n"
                f"- **生成に使った英文**: {prompt_en}\n"
                + (f"- **訳を日本語に戻すと**: {back_ja}\n" if back_ja else "")
                + "- *進化機構なし。プロンプトを書き換えて再生成してください*\n"
                + "- *訳が意図と違っていたら、入力を書き換えてください*"
            )
            message = f"⌨️ 『{prompt_ja}』から {len(audio_list)} 個を生成しました（生成 {self._text_baseline_round} 回目）"
            return audio_list, info, message

        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            print(error_msg)
            import traceback
            traceback.print_exc()
            return self.text_baseline_audio_paths, "", error_msg

    def finalize_text_baseline(self, final_pick: Optional[dict],
                               history_size: Optional[int] = None) -> str:
        """テキスト手打ちベースラインで最終的に選んだ音声を記録する。

        提案手法の「最終個体の確定」に相当し、満足度評価・客観分析の対象となる
        最終成果物を1つ確定する。生成には一切関与しない（純粋な記録）。
        `final_pick` は選択時に保持した {prompt, round, index, path} の辞書で、
        再生成をまたいで保持されるためパスを直接記録する。
        """
        if not final_pick:
            return ""
        self._log({
            "timestamp": datetime.now().isoformat(),
            "action": "text_baseline_final",
            "source": final_pick.get("source", "text"),
            "label": final_pick.get("label"),
            "prompt": final_pick.get("prompt"),
            "prompt_en": final_pick.get("prompt_en"),
            "round": final_pick.get("round"),
            "final_index": final_pick.get("index"),
            "final_audio_path": final_pick.get("path"),
            "final_full_audio_path": final_pick.get("full_path"),
            "history_size": history_size,
        })
        return final_pick.get("path") or ""

    def rollback_generation(self, steps: int = 1) -> Tuple[List, str, str]:
        """
        指定世代数だけ戻る
        """
        try:
            genotypes = self.iec_system.population.rollback_generation(steps)
            
            self.current_results = []
            for genotype in genotypes:
                prompt = genotype.metadata.get("prompt", "")
                waveform = self.iec_system._generate_audio_from_any_genotype(genotype, text=prompt)
                self.current_results.append((genotype, waveform))
            
            # 音声を保存
            self.current_audio_paths = self.iec_system.save_generation_audio(
                self.current_results,
                output_dir=self.session_dir,
                prefix=f"gen{self.iec_system.population.generation_number:03d}_rollback"
            )
            
            # ログに記録
            self._log({
                "timestamp": datetime.now().isoformat(),
                "action": "rollback",
                "steps": steps,
                "generation": self.iec_system.population.generation_number
            })
            # ロールバックで再提示された個体群を選好時間計測の起点とする
            self._presented_at = datetime.now()

            audio_list = [path for path in self.current_audio_paths]
            info = self._get_generation_info()
            message = f"🔙 第{self.iec_system.population.generation_number}世代にロールバックしました"
            
            return audio_list, info, message
            
        except Exception as e:
            error_msg = f"エラーが発生しました: {str(e)}"
            print(error_msg)
            return self.current_audio_paths, self._get_generation_info(), error_msg
    
    def generate_long_audio(self, pop_sel: list, duration: float):
        """選択した個体の CLAP 埋め込みで長尺音声を生成し、(path, status) を返す。"""
        if not pop_sel or len(pop_sel) != 1:
            return None, "⚠️ 個体を1つだけ選択してください"
        idx = pop_sel[0]
        if not self.current_results or idx >= len(self.current_results):
            return None, "⚠️ 有効な個体が選択されていません"
        genotype = self.current_results[idx][0]
        if not isinstance(genotype, ConditioningGenotype):
            return None, "⚠️ Conditioning モードの個体のみ対応しています"
        try:
            audio_path = (
                self.current_audio_paths[idx]
                if self.current_audio_paths and idx < len(self.current_audio_paths)
                else None
            )
            # 提示用に切り出したファイルが渡ってきた場合は全長ファイルへ引き戻す
            # （アウトペインティングの参照音が先頭だけになってしまうのを防ぐ）
            if audio_path:
                audio_path = self.iec_system.presentation_source.get(
                    audio_path, audio_path)
            wf = self.iec_system.generate_long_audio_from_conditioning_genotype(
                genotype, duration, audio_path=audio_path)
            audio_data = wf[0, 0] if wf.ndim == 3 else wf[0]
            import soundfile as _sf
            path = os.path.join(
                self.session_dir, f"long_{duration:.0f}s_ind{idx}.wav"
            )
            _sf.write(path, audio_data, samplerate=16000)
            return path, f"✅ 個体{idx} を {duration:.0f}秒で生成しました"
        except Exception as e:
            return None, f"❌ エラー: {e}"

    def _log(self, entry: Dict) -> None:
        """インタラクションログに1件追記し、その場でセッションを保存する。

        以前は保存が手打ち条件の「確定」ボタンにしか繋がっておらず、
        提案条件のログは一度もディスクに書かれていなかった（2026-10-15 判明）。
        ブラウザを閉じる・プロセスが落ちるなどでも失われないよう、毎回書き出す。
        """
        self.interaction_log.append(entry)
        self._autosave()

    def _autosave(self) -> None:
        msg = self.save_session()
        if msg.startswith("エラー"):
            print(f"[自動保存] 失敗: {msg}")

    # ------------------------------------------------------------------
    # 選んだ音の履歴（＝最終候補）
    # ------------------------------------------------------------------
    # 左右で選んだ音（第2段階で親に選んだ個体・ガチャで選んだ出発点・ガチャへ
    # 持ち帰った個体）は自動で履歴に入る。選ぶこと自体が「気に入った」という意思表示
    # なので、別途控える操作を求めない。選ばなかったが残したい音は「★ 残す」で足す（デモ画面）。
    # 実験画面（study_ui、study_v14）は「選ぶ」を押した時点で足し、取り消すと remove_from_history で外す。
    # P・N の「★ 残す」は置かない（T だけ。T の ★ も取り消すと外す）。
    # 最後に履歴の中から1つを最終音声として確定する。
    # 履歴は純粋な記録で、生成には関与しない（CACIE の Re-inject に当たる操作は持たない）。

    HISTORY_REASONS = {"selected": "選択", "returned": "ガチャへ", "star": "★"}

    @staticmethod
    def _sound_key(genotype) -> str:
        """同じ音かの判定キー。c と x_T が同一なら、決定的 DDIM のため音も同一になる。

        エリートを毎世代選び直したときや、ガチャで選んだ出発点が第2段階の個体0として
        再び選ばれたとき、ファイルは別でも音は同じなので履歴に重複させない。
        """
        h = hashlib.sha1()
        for t in (getattr(genotype, "embedding", None), getattr(genotype, "x_T", None)):
            if t is not None:
                h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def add_to_history(self, pick: Optional[Dict], reason: str) -> bool:
        """履歴に1件足す（同じ音が既にあれば足さない）。足したら True。"""
        if not pick:
            return False
        history = self.__dict__.setdefault("selection_history", [])
        if any(h.get("key") == pick.get("key") for h in history):
            return False
        # 番号は通し番号（2026-12-08、study_v14）。取り消し（remove_from_history）で件数が減っても、
        # 番号が前の音と重ならないようにする（ログの history_no と一覧の「#番号」で音を引くため）
        no = self.__dict__.get("_history_seq", len(history)) + 1
        self._history_seq = no
        item = {**pick, "no": no, "reason": reason}
        history.append(item)
        self._log({
            "timestamp": datetime.now().isoformat(),
            "action": "history_add",
            "reason": reason,
            "history_no": item["no"],
            "source": item.get("source"),
            "label": item.get("label"),
            "audio_path": item.get("path"),
            "provenance": item.get("provenance"),
            "history_size": len(history),
        })
        return True

    def remove_from_history(self, key: Optional[str], cause: str) -> Optional[Dict]:
        """履歴から1件外す（実験画面で、選んだ音・★ を付けた音の取り消し。2026-12-08、study_v14）。

        cause: "unpick"（右の選択の取り消し）/ "repick"（左で別の音を選び直した）/ "unstar"（T の ★ の取り消し）。
        外したことをログに残す（集計は history_add から history_remove を引く）。外したら、その1件を返す。
        """
        history = self.__dict__.get("selection_history", [])
        item = next((h for h in history if h.get("key") == key), None) if key else None
        if item is None:
            return None
        history.remove(item)
        self._log({
            "timestamp": datetime.now().isoformat(),
            "action": "history_remove",
            "cause": cause,
            "reason": item.get("reason"),
            "history_no": item.get("no"),
            "source": item.get("source"),
            "label": item.get("label"),
            "audio_path": item.get("path"),
            "history_size": len(history),
        })
        return item

    def _history_choice(self, item: Dict) -> str:
        text = f"#{item['no']} {item.get('label', '')}（{self.HISTORY_REASONS.get(item['reason'], '')}）"
        if item.get("prompt"):
            text += f"「{item['prompt']}」"
        return text

    def history_choices(self) -> List[str]:
        """履歴の表示用ラベル（新しい順）。"""
        return [self._history_choice(h)
                for h in reversed(self.__dict__.get("selection_history", []))]

    def history_item(self, choice: Optional[str]) -> Optional[Dict]:
        """表示用ラベルから履歴の1件を引く。"""
        if not choice or not choice.startswith("#"):
            return None
        try:
            no = int(choice[1:].split()[0])
        except ValueError:
            return None
        for h in self.__dict__.get("selection_history", []):
            if h["no"] == no:
                return h
        return None

    def _pick_paths(self, present_path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
        """提示用のパスと、客観分析（MFCC）に使う全長のパスを返す。"""
        source = getattr(self.iec_system, "presentation_source", {}) or {}
        return present_path, source.get(present_path, present_path)

    def make_iec_final_pick(self, index: int) -> Optional[Dict]:
        """右側（第2段階）の個体を最終候補として控える。

        個体群は世代ごとに入れ替わるので、選んだ時点の出自とパスをここで固定する。
        """
        if not (0 <= index < len(self.current_results)):
            return None
        genotype = self.current_results[index][0]
        present, full = self._pick_paths(
            self.current_audio_paths[index] if index < len(self.current_audio_paths) else None)
        generation = self.iec_system.population.generation_number
        return {
            "source": "iec",
            "key": self._sound_key(genotype),
            "label": f"第{generation}世代 個体{index}",
            "generation": generation,
            "index": index,
            "path": present,
            "full_path": full,
            "provenance": genotype_provenance(genotype),
        }

    def make_gacha_final_pick(self, index: int) -> Optional[Dict]:
        """左側（x_T ガチャ）の候補を最終候補として控える。

        IEC で方向を決め切った後は x_T だけを選び直して完結することもあるので、
        ガチャ候補も最終音声になりうる。c が進化個体由来かは出自に残る。
        """
        population = getattr(self.iec_system, "_seed_selection_population", None) or []
        paths = self.seed_selection_audio_paths or []
        if not (0 <= index < min(len(population), len(paths))):
            return None
        present, full = self._pick_paths(paths[index])
        return {
            "source": "gacha",
            "key": self._sound_key(population[index]),
            "label": f"ガチャ{self._gacha_round}回目 候補{index}",
            "gacha_round": self._gacha_round,
            "index": index,
            "path": present,
            "full_path": full,
            "provenance": genotype_provenance(population[index]),
        }

    def make_text_final_pick(self, index: int) -> Optional[Dict]:
        """手打ち条件の候補を最終候補として控える。

        プロンプトは入力欄の現在値ではなく、その候補群を生成したときのものを使う。
        """
        paths = self.text_baseline_audio_paths or []
        if not (0 <= index < len(paths)):
            return None
        present, full = self._pick_paths(paths[index])
        used = getattr(self, "_text_baseline_last_prompt", None) or {}
        return {
            "source": "text",
            # 手打ち条件は毎回新規 x_T なので、ファイルで同一性を判定すれば足りる
            "key": present,
            "label": f"生成{self._text_baseline_round}回目 候補{index}",
            "prompt": used.get("ja", ""),
            "prompt_en": used.get("en", ""),
            "round": self._text_baseline_round,
            "index": index,
            "path": present,
            "full_path": full,
        }

    def finalize_iec(self, final_pick: Optional[Dict], history_size: Optional[int] = None) -> str:
        """提案条件の最終音声を確定して記録する（手打ち条件の finalize_text_baseline に相当）。

        右側の個体（source="iec"）も左側のガチャ候補（source="gacha"）も確定できる。
        `provenance.carries_selection` が偽なら、その音の c は選択の履歴を受け継いでいない
        （無作為に引いたものがそのまま残った）。事後分析で進化の寄与を測るのに使う。
        """
        if not final_pick:
            return ""
        self._log({
            "timestamp": datetime.now().isoformat(),
            "action": "iec_final",
            "source": final_pick.get("source", "iec"),
            "label": final_pick.get("label"),
            "generation": final_pick.get("generation"),
            "gacha_round": final_pick.get("gacha_round"),
            "final_index": final_pick.get("index"),
            "final_audio_path": final_pick.get("path"),
            "final_full_audio_path": final_pick.get("full_path"),
            "provenance": final_pick.get("provenance"),
            # 確定した時点の履歴の件数（どれだけの候補から選んだのか）
            "history_size": history_size,
        })
        return final_pick.get("path") or ""

    def save_session(self) -> str:
        """
        セッションを保存
        """
        try:
            # 履歴を保存
            history_path = os.path.join(self.session_dir, "iec_history.json")
            self.iec_system.population.save_history(history_path)
            
            # 各ログエントリに条件・被験者メタを付与（未設定キーのみ補完）。
            # 生成条件（model_name/duration など）は session_meta.json 側にだけ持たせ、
            # 各エントリには入れない（ログの肥大と、エントリ固有の duration 等との
            # 意味の衝突を避けるため）。
            for entry in self.interaction_log:
                for key in self.PER_ENTRY_META_KEYS:
                    value = self.session_meta.get(key)
                    if value is not None:
                        entry.setdefault(key, value)

            # インタラクションログを保存
            log_path = os.path.join(self.session_dir, "interaction_log.json")
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(self.interaction_log, f, indent=2, ensure_ascii=False)

            # セッションメタ（条件・被験者・お題・提示順）を保存
            meta_path = os.path.join(self.session_dir, "session_meta.json")
            with open(meta_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {"session_id": self.session_id, **self.session_meta},
                    f, indent=2, ensure_ascii=False,
                )

            message = f"✅ セッションを保存しました\n"
            message += f"📁 {self.session_dir}\n"
            message += f"- 履歴: {os.path.basename(history_path)}\n"
            message += f"- ログ: {os.path.basename(log_path)}\n"
            message += f"- 音声ファイル: {len(self.current_audio_paths)}個"
            
            return message
            
        except Exception as e:
            return f"エラー: {str(e)}"
    
    def _get_generation_info(self) -> str:
        """
        現在の世代情報を取得
        """
        info = self.iec_system.get_generation_info()

        mode_labels = {"transform": "変換行列GA", "z0": "z0潜在表現GA", "latent": "潜在ノイズGA", "conditioning": "条件付けベクトルGA"}
        mode_label = mode_labels.get(self.iec_system.ga_mode, "潜在ノイズGA")
        text = f"""
### 📊 現在の状態

- **世代番号**: {info['generation_number']}
- **個体数**: {info['population_size']}
- **履歴**: {info['history_length']} 世代
- **GA モード**: {mode_label}
- **セッションID**: {self.session_id}
- **インタラクション数**: {len(self.interaction_log)}
        """

        return text.strip()

    @staticmethod
    def _get_individual_status(genotype, index: int,
                               show_directions: bool = False) -> str:
        """個体の生成元情報を人間が読めるテキストで返す。

        **show_directions=False（既定）では空文字を返す。**
        被験者に見せてはいけない情報が2種類含まれているため。

        1. **プロンプト**（`base_prompt` / `rand_prompt`）
           本手法の前提は「言語化を介さず聴いて選ぶ」ことなので、
           語を見せると被験者が音ではなく語で選ぶ余地が生まれる。
        2. **操作ラベル**（エリート保存 / 交叉 / 変異 / 注入）
           提示前に個体をシャッフルしているのは、どれがエリートで
           どれが変異体かを並び順から分からなくするためである。
           キャプションに書いてしまうとシャッフルの意味がなくなり、
           「これは自分が選んだ個体だ」という手がかりで選択が偏る。

        実験者が開発・パイロットで中身を確認したいときだけ True にする。
        """
        if not show_directions:
            return ""
        meta = genotype.metadata
        lines = []

        op = meta.get("operation", "")
        init = meta.get("initialization", "")
        is_elite = meta.get("elite", False)

        def _fmt_pop_idx(idx):
            return f"個体{idx}" if idx is not None else "?"

        if is_elite:
            parent_idx = meta.get("elite_parent_pop_index")
            src = f" (前世代の{_fmt_pop_idx(parent_idx)})" if parent_idx is not None else ""
            lines.append(f"⭐ エリート保存{src}")

        if init in ("random", "random_gaussian"):
            lines.append("🎲 初期ランダム生成")
        elif init == "from_prompt":
            lines.append("📝 プロンプトから初期生成")
        elif init == "ddim_sampling":
            lines.append("🎲 DDIM初期生成")
        elif op == "ddim_fresh_injection":
            lines.append("✨ DDIM新鮮注入")
        elif op == "crossover_then_mutate":
            p1_idx = _fmt_pop_idx(meta.get("crossover_parent1_pop_index"))
            p2_idx = _fmt_pop_idx(meta.get("crossover_parent2_pop_index"))
            strength = meta.get("mutation_strength", 0)
            ctype = meta.get("crossover_type", "slerp")
            if ctype == "uniform":
                cp = meta.get("crossover_p", 0.5)
                lines.append(f"🧬 一様交叉＋突然変異")
                lines.append(f"　親: {p1_idx} × {p2_idx}  交叉p={cp:.2f}  変異強度={strength:.3f}")
            else:
                alpha = meta.get("crossover_alpha", 0.5)
                sdedit = meta.get("sdedit_strength", 0.0)
                sdedit_tag = f"  SDEdit={sdedit:.2f}" if sdedit > 0 else ""
                lines.append(f"🧬 SLERP交叉＋突然変異")
                lines.append(f"　親: {p1_idx} × {p2_idx}  α={alpha:.2f}  変異強度={strength:.3f}{sdedit_tag}")
        elif op in ("mutate_gaussian", "mutate_transform_gaussian", "mutate_z0_gaussian"):
            parent_idx = _fmt_pop_idx(meta.get("parent_pop_index"))
            strength = meta.get("mutation_strength", 0)
            lines.append(f"🔀 突然変異")
            lines.append(f"　親: {parent_idx}  強度={strength:.3f}")
        elif op == "crossover_zt_slerp":
            alpha = meta.get("crossover_alpha", 0.5)
            strength = meta.get("sdedit_strength", 0.0)
            p1_idx = _fmt_pop_idx(meta.get("crossover_parent1_pop_index"))
            p2_idx = _fmt_pop_idx(meta.get("crossover_parent2_pop_index"))
            lines.append(f"🧬 z_t空間交叉")
            lines.append(f"　親: {p1_idx} × {p2_idx}  α={alpha:.2f}  ノイズ強度={strength:.2f}")
        elif op in ("crossover_slerp", "crossover_z0_slerp"):
            alpha = meta.get("crossover_alpha", 0.5)
            p1_idx = _fmt_pop_idx(meta.get("crossover_parent1_pop_index"))
            p2_idx = _fmt_pop_idx(meta.get("crossover_parent2_pop_index"))
            lines.append(f"🧬 SLERP交叉")
            lines.append(f"　親: {p1_idx} × {p2_idx}  α={alpha:.2f}")
        elif op == "crossover_matrix_uniform":
            cp = meta.get("crossover_p", 0.5)
            p1_idx = _fmt_pop_idx(meta.get("crossover_parent1_pop_index"))
            p2_idx = _fmt_pop_idx(meta.get("crossover_parent2_pop_index"))
            lines.append(f"🧬 一様交叉")
            lines.append(f"　親: {p1_idx} × {p2_idx}  p={cp:.2f}")

        if isinstance(genotype, ConditioningGenotype):
            base_prompt = meta.get("base_prompt", "")
            rand_prompt = meta.get("rand_prompt", "")
            alpha = meta.get("slerp_alpha", meta.get("crossover_alpha", 0.0))
            sigma = meta.get("sigma", 0.0)
            init = meta.get("initialization", "")
            ep = "⭐ " if is_elite else ""
            # 1行目: 操作種別 + 主要パラメータ（elite prefix を先頭に統合）
            if op == "crossover_conditioning_slerp":
                p1_idx = _fmt_pop_idx(meta.get("crossover_parent1_pop_index"))
                p2_idx = _fmt_pop_idx(meta.get("crossover_parent2_pop_index"))
                op_line = f"{ep}🧬 SLERP交叉  {p1_idx}×{p2_idx}  α={alpha:.2f}"
            elif op == "crossover_then_mutate":
                p1_idx = _fmt_pop_idx(meta.get("crossover_parent1_pop_index"))
                p2_idx = _fmt_pop_idx(meta.get("crossover_parent2_pop_index"))
                mu = meta.get("mu", 0.0)
                op_line = f"{ep}🧬 交叉＋変異  {p1_idx}×{p2_idx}  α={alpha:.2f}  μ={mu:.3f}"
            elif op in ("crossover_conditioning_extrapolate", "extrapolate_then_mutate"):
                src = _fmt_pop_idx(meta.get("extrap_from_pop_index"))
                dst = _fmt_pop_idx(meta.get("extrap_to_pop_index"))
                clamp = " (下限で縮小)" if meta.get("anchor_clamped") else ""
                op_line = f"{ep}➡️ 外挿  {src}→{dst}  α={alpha:.2f}{clamp}"
                if op == "extrapolate_then_mutate":
                    op_line += f"  μ={meta.get('mu', 0.0):.3f}"
            elif op == "micro_slerp_mutate":
                mu = meta.get("mu", 0.0)
                parent_idx = _fmt_pop_idx(meta.get("parent_pop_index"))
                op_line = f"{ep}🔀 変異  親:{parent_idx}  μ={mu:.3f}"
            elif op == "random_sample":
                op_line = f"{ep}🎲 B-2  α={alpha:.2f}  {rand_prompt[:22]}"
            elif op == "random_sample_b1":
                op_line = f"{ep}🎲 B-1  α={alpha:.2f}"
            elif op == "mutate_conditioning_gaussian":
                parent_idx = _fmt_pop_idx(meta.get("parent_pop_index"))
                op_line = f"{ep}🔀 変異  親:{parent_idx}  σ={sigma:.4f}"
            elif init == "slerp_prompt" and base_prompt:
                op_line = f"{ep}🎲 B-2初期化  α={alpha:.2f}  {rand_prompt[:22]}"
            elif init == "slerp_prompt":
                op_line = f"{ep}🎲 B-2初期化  {rand_prompt[:28]}"
            elif init == "base_kept":
                op_line = f"{ep}📍 出発点そのまま"
            elif init == "random_baseline":
                op_line = f"{ep}🎲 ベースライン  {rand_prompt[:28]}"
            elif is_elite:
                op_line = "⭐ エリート保存"
            else:
                op_line = "情報なし"
            # 2行目: ベースプロンプト（常に存在する）
            lines = [op_line]
            if base_prompt:
                lines.append(f"📝 {base_prompt[:40]}")
            return "\n".join(lines)

        if isinstance(genotype, StyleTransferGenotype):
            lines.append("🎨 スタイル転送")
            lines.append(f"  ノイズ強度: {genotype.noise_strength:.3f}")
            lines.append(f"  ガイダンス: {genotype.guidance_scale:.1f}")
            lines.append(f"  マスク: [{genotype.mask_start:.2f}, {genotype.mask_end:.2f}]")
            if is_elite:
                lines.append("⭐ エリート")
            return "\n".join(lines) if lines else "情報なし"

        seed = getattr(genotype, "seed", None)
        if seed is not None:
            lines.append(f"🌱 seed={seed}")

        return "\n".join(lines) if lines else "情報なし"

    def initialize_style_transfer(
        self,
        audio_a_path: Optional[str],
        audio_b_path: Optional[str],
        base_prompt: str,
        top_k: int,
        noise_min: float,
        noise_max: float,
        gs_min: float,
        gs_max: float,
        progress=gr.Progress(),
    ) -> Tuple[List, str, str, str]:
        """スタイル転送の初期個体群を生成する。

        Returns:
            (audio_paths, style_words_md, info, status_message)
        """
        if not audio_a_path or not audio_b_path:
            return self.st_audio_paths, "", "", "⚠️ 音声AとBの両方をアップロードしてください"

        try:
            progress(0.1, desc="スタイル語をランキング中...")
            self.st_results, self.st_ranked_words = \
                self.iec_system.initialize_style_transfer_population(
                    audio_a_path=audio_a_path,
                    audio_b_path=audio_b_path,
                    base_prompt=base_prompt,
                    top_k_styles=int(top_k),
                    noise_strength_range=(noise_min, noise_max),
                    guidance_scale_range=(gs_min, gs_max),
                )
            progress(0.9, desc="音声を保存中...")
            self.st_audio_paths = self.iec_system.save_generation_audio(
                self.st_results,
                output_dir=self.session_dir,
                prefix="st_gen000",
            )
            style_words_md = "| スタイル語 | スコア |\n|---|---|\n"
            style_words_md += "\n".join(
                f"| {w} | {s:.3f} |" for w, s in self.st_ranked_words)
            info = f"**第0世代** / 個体数={len(self.st_results)} / " \
                   f"スタイルプロンプト: _{self.st_results[0][0].style_prompt}_"
            progress(1.0, desc="完了!")
            return self.st_audio_paths, style_words_md, info, "✅ スタイル転送の初期個体群を生成しました"
        except Exception as e:
            import traceback; traceback.print_exc()
            return self.st_audio_paths, "", "", f"エラー: {str(e)}"

    def evolve_style_transfer(
        self,
        selected_labels: List[str],
        mutation_noise: float,
        mutation_gs: float,
        mutation_mask: float,
        elite_count: int,
        progress=gr.Progress(),
    ) -> Tuple[List, str, str, str]:
        """スタイル転送個体群を進化させる。

        Returns:
            (audio_paths, style_words_md, info, status_message)
        """
        if not self.st_results:
            return [], "", "", "⚠️ 先にスタイル転送を初期化してください"
        if not selected_labels:
            return self.st_audio_paths, "", "", "⚠️ 少なくとも1つの個体を選択してください"

        selected_indices = [int(label.split()[-1]) for label in selected_labels]
        try:
            progress(0.2, desc="次世代を生成中...")
            self.st_results = self.iec_system.evolve_style_transfer_population(
                selected_indices=selected_indices,
                mutation_noise_sigma=mutation_noise,
                mutation_gs_sigma=mutation_gs,
                mutation_mask_sigma=mutation_mask,
                elite_count=int(elite_count),
            )
            progress(0.9, desc="音声を保存中...")
            gen = self.iec_system.population.generation_number
            self.st_audio_paths = self.iec_system.save_generation_audio(
                self.st_results, output_dir=self.session_dir,
                prefix=f"st_gen{gen:03d}",
            )
            style_words_md = "| スタイル語 | スコア |\n|---|---|\n"
            style_words_md += "\n".join(
                f"| {w} | {s:.3f} |" for w, s in self.st_ranked_words)
            info = f"**第{gen}世代** / 個体数={len(self.st_results)}"
            progress(1.0, desc="完了!")
            return self.st_audio_paths, style_words_md, info, \
                   f"✅ 第{gen}世代を生成しました"
        except Exception as e:
            import traceback; traceback.print_exc()
            return self.st_audio_paths, "", "", f"エラー: {str(e)}"


def create_gradio_interface(
    model_name: str = "audioldm-s-full-v2",
    population_size: int = 6,
    duration: float = 5.0
) -> gr.Blocks:
    """
    Gradio UIを作成
    """
    # x_T選択フェーズの最大候補数。スライダー範囲(4-10)に合わせる
    SEED_SELECTION_MAX_SIZE = 10

    # インターフェースの初期化
    interface = IECInterface(
        model_name=model_name,
        population_size=population_size,
        duration=duration
    )
    
    # カスタムCSS
    custom_css = """
    .audio-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
        gap: 20px;
        margin: 20px 0;
    }
    .individual-card {
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 15px;
        background-color: #f9f9f9;
    }
    .selected {
        border-color: #4CAF50;
        background-color: #e8f5e9;
    }
    """
    
    with gr.Blocks(title="Demo", css=custom_css) as demo:
        gr.Markdown("""
        ## 使い方
        1. **初期化**: プロンプトを入力して初期個体群を生成
        2. **選択**: 気に入った音声を選択
        3. **進化**: 次世代を生成してステップ2-3を繰り返す
        """)

        with gr.Tabs():

            # ===== 通常生成タブ =====
            with gr.Tab("通常生成"):
                with gr.Row():
                    with gr.Column(scale=2):
                        with gr.Group():
                            gr.Markdown("### 🚀 初期化")
                            prompt_input = gr.Textbox(
                                label="プロンプト (空欄でランダム生成)",
                                placeholder="",
                                value=""
                            )
                            ga_mode_radio = gr.Radio(
                                choices=["latent", "transform", "z0", "conditioning"],
                                value="conditioning",
                                label="GA モード",
                                info="latent: 潜在ノイズを直接進化 / transform: 変換行列を進化 / z0: DDIM逆拡散潜在表現を進化 / conditioning: CLAP条件付けベクトルを進化（意味空間探索）"
                            )
                            variation_strength_slider = gr.Slider(
                                visible=False,
                                minimum=0.0, maximum=1.0, value=0.3, step=0.05,
                                label="初期変異強度",
                            )
                            with gr.Group(visible=False) as transform_init_group:
                                transform_init_std_slider = gr.Slider(
                                    minimum=0.01, maximum=1.0, value=0.3, step=0.05,
                                    label="変換行列の初期摂動強度",
                                )
                                base_noise_seed_input = gr.Textbox(
                                    label="ベースノイズ seed (空欄でランダム)",
                                    placeholder="例: 42", value="42"
                                )
                            with gr.Group(visible=True) as conditioning_init_group:
                                cond_slerp_alpha_slider = gr.Slider(
                                    minimum=0.0, maximum=0.7, value=0.4, step=0.01,
                                    label="初期多様性 α (B-2 SLERP強度)",
                                    info="0=全個体が同一, 0.4=推奨デフォルト, 0.5=実験で最良の収束を確認, 0.7以上=base prompt の意味が薄れる"
                                )
                                cond_x_T_seed_input = gr.Textbox(
                                    label="固定ノイズ x_T の seed (空欄でランダム)",
                                    placeholder="例: 42", value=""
                                )
                            init_button = gr.Button("🎲 初期個体群を生成", variant="primary", size="lg")

                        with gr.Group(visible=True) as seed_selection_group:
                            gr.Markdown("### 🎯 x_T選択 (初期ノイズ選択フェーズ・Conditioningモード専用)")
                            gr.Markdown(
                                "全候補は同じプロンプト条件で、初期ノイズ x_T だけが異なります。"
                                "好きな音を1つ選ぶと、その x_T が以後の世代で共有されます。"
                            )
                            seed_selection_n_slider = gr.Slider(
                                minimum=4, maximum=10, value=8, step=1,
                                label="x_T候補数 N",
                            )
                            seed_selection_button = gr.Button("🎯 x_T候補を生成", variant="secondary")
                            seed_selection_status = gr.Textbox(
                                label="x_T選択ステータス", value="", interactive=False)
                            seed_selection_audio_components = []
                            with gr.Row():
                                for i in range(SEED_SELECTION_MAX_SIZE):
                                    seed_selection_audio_components.append(
                                        gr.Audio(label=f"候補 {i}", type="filepath",
                                                 interactive=False, visible=(i < 8))
                                    )
                            seed_selection_radio = gr.Radio(choices=[], label="採用する音を1つ選択")
                            seed_select_button = gr.Button(
                                "✅ 選んだx_TでIECを開始", variant="primary")

                        with gr.Group(visible=True):
                            gr.Markdown("### ⚙️ 進化パラメータ")
                            mutation_rate_slider = gr.Slider(
                                visible=False,
                                minimum=0.0, maximum=1.0, value=0.3, step=0.05,
                                label="突然変異率 (潜在ノイズモード用)",
                            )
                            mutation_strength_slider = gr.Slider(
                                visible=False,
                                minimum=0.0, maximum=0.5, value=0.15, step=0.05,
                                label="突然変異強度 (潜在ノイズ/z0モード用)",
                            )
                            with gr.Group() as conditioning_evo_group:
                                gr.Markdown("**Conditioning モード専用**")
                                p_mut_slider = gr.Slider(
                                    minimum=0.0, maximum=1.0, value=0.5, step=0.05,
                                    label="変異適用確率 p_mut (Conditioning モード)",
                                    info="交叉後の個体に Micro-SLERP 変異を適用する確率（0.5=推奨、実験で停滞抑制効果を確認）"
                                )
                                with gr.Row():
                                    mutation_mu_min_slider = gr.Slider(
                                        minimum=0.01, maximum=0.30, value=0.10, step=0.01,
                                        label="変異強度 μ 下限 (Conditioning モード)",
                                        info="Micro-SLERP の μ ~ Uniform(下限, 上限)"
                                    )
                                    mutation_mu_max_slider = gr.Slider(
                                        minimum=0.01, maximum=0.40, value=0.25, step=0.01,
                                        label="変異強度 μ 上限 (Conditioning モード)",
                                        info="で変位量を制御"
                                    )
                                random_sample_count_slider = gr.Slider(
                                    minimum=0, maximum=3, value=1, step=1,
                                    label="ランダムサンプル数 (Conditioning モード)",
                                    info="毎世代プールから新規注入する探索的個体数"
                                )
                                random_b1_count_slider = gr.Slider(
                                    minimum=0, maximum=3, value=0, step=1,
                                    label="うちSLERP B-1個体数 (超球面一様サンプル)",
                                    info="ランダムサンプルのうち、プロンプトプール(B-2)ではなく超球面一様ベクトルとSLERPする個体数（既定0=全てB-2）"
                                )
                                x_T_mode_radio = gr.Radio(
                                    choices=["shared", "elite_keep", "inherit"],
                                    value="inherit",
                                    label="ノイズ(x_T)の扱い (Conditioning モード)",
                                    info="shared: 全個体・全世代で同一ノイズ / elite_keep: エリートは前音を維持・他は独立 / inherit(既定): エリート・交叉は前世代/親のx_Tを継承",
                                )
                                weighted_b2_checkbox = gr.Checkbox(
                                    value=False,
                                    label="加重B-2サンプリング (CLAP高スコアを優先)",
                                    info="ONにすると、プロンプトプールからのB-2 SLERPサンプリングをCLAP自己整合スコアに比例した確率で行います。AudioLDMが得意なプロンプトが優先的に選ばれます。",
                                )
                            elite_count_slider = gr.Slider(
                                minimum=0, maximum=3, value=1, step=1,
                                label="エリート保存数",
                            )
                            fresh_count_slider = gr.Slider(
                                visible=False,
                                minimum=0, maximum=3, value=1, step=1,
                                label="DDIM 新鮮注入数 (z0モード専用)",
                            )
                            crossover_mode_radio = gr.Radio(
                                visible=False,
                                choices=["z0", "zt"], value="z0",
                                label="交叉モード (z0モード専用)",
                            )
                            sdedit_strength_slider = gr.Slider(
                                visible=False,
                                minimum=0.0, maximum=0.5, value=0.0, step=0.05,
                                label="SDEdit強度 (z0モード専用)",
                            )

                        with gr.Group():
                            gr.Markdown("### 🎮 コントロール")
                            evolve_button = gr.Button("🧬 次世代を生成", variant="primary", size="lg")
                            with gr.Row():
                                rollback_button = gr.Button("🔙 1世代戻る")
                                save_button = gr.Button("💾 セッション保存")
                            with gr.Group(visible=True) as return_to_gacha_group:
                                gr.Markdown(
                                    "下の個体群から1つだけ選択した状態で押すと、"
                                    "その個体のCLAP embeddingを c* として継承し、"
                                    "x_T選択フェーズ（上の🎯 x_T選択）に戻ります。"
                                )
                                return_to_gacha_button = gr.Button(
                                    "🔄 ガチャに戻る (選択個体のCLAPでx_T再選択)")

                    with gr.Column(scale=1):
                        info_display = gr.Markdown("### 📊 情報\n準備中...")
                        status_display = gr.Textbox(
                            label="ステータス", value="システム準備完了", interactive=False
                        )
                        convergence_display = gr.Markdown(
                            value="", label="収束状態",
                            visible=True,
                        )

                gr.Markdown("### 🎧 個体群 (音声を聴いて選択してください)")
                selection_group = gr.CheckboxGroup(
                    choices=[], label="選択する個体",
                    info="気に入った音声を選択してください(複数選択可)"
                )
                audio_components = []
                status_components = []
                with gr.Row():
                    for i in range(population_size):
                        with gr.Column():
                            audio = gr.Audio(label=f"個体 {i}", type="filepath", interactive=False)
                            status = gr.Textbox(
                                value="", label="生成元", interactive=False, lines=3, max_lines=4)
                            audio_components.append(audio)
                            status_components.append(status)

                audio_paths_state = gr.State([])

                def _get_status_list():
                    statuses = []
                    for i in range(population_size):
                        if i < len(interface.current_results):
                            genotype = interface.current_results[i][0]
                            statuses.append(IECInterface._get_individual_status(
                                genotype, i, self.show_directions))
                        else:
                            statuses.append("")
                    return statuses

                def _pack_outputs(audio_list, info, message):
                    choices = [f"個体 {i}" for i in range(len(audio_list))]
                    audio_outputs = audio_list + [None] * (population_size - len(audio_list))
                    status_outputs = _get_status_list()
                    return (audio_outputs
                            + [gr.CheckboxGroup(choices=choices, value=[]), info, message, audio_list]
                            + status_outputs)

                def _on_ga_mode_change(mode):
                    return (
                        gr.update(visible=(mode == "transform")),
                        gr.update(visible=(mode == "conditioning")),
                        gr.update(visible=(mode == "latent")),
                        gr.update(visible=(mode != "conditioning")),
                        gr.update(visible=(mode == "conditioning")),
                        gr.update(visible=(mode == "z0")),
                        gr.update(visible=(mode == "z0")),
                        gr.update(visible=(mode == "z0")),
                        gr.update(visible=(mode == "conditioning")),
                        gr.update(visible=(mode == "conditioning")),
                    )

                ga_mode_radio.change(
                    fn=_on_ga_mode_change,
                    inputs=[ga_mode_radio],
                    outputs=[
                        transform_init_group, conditioning_init_group,
                        mutation_rate_slider, mutation_strength_slider, conditioning_evo_group,
                        fresh_count_slider, crossover_mode_radio, sdedit_strength_slider,
                        seed_selection_group, return_to_gacha_group,
                    ],
                )

                def init_wrapper(prompt, variation_strength, ga_mode, transform_init_std,
                                 base_noise_seed_str, cond_slerp_alpha, cond_x_T_seed_str,
                                 x_T_mode, weighted_b2):
                    audio_list, info, message, seed_str = interface.initialize_generation(
                        prompt, variation_strength, ga_mode, transform_init_std,
                        base_noise_seed_str, cond_slerp_alpha, cond_x_T_seed_str,
                        x_T_mode=x_T_mode, weighted_b2=weighted_b2)
                    return _pack_outputs(audio_list, info, message) + [""] + [seed_str]

                def evolve_wrapper(selected_labels, mutation_rate, mutation_strength,
                                   elite_count, fresh_count, crossover_mode, sdedit_strength,
                                   p_mut, mutation_mu_min, mutation_mu_max, random_sample_count,
                                   random_b1_count, x_T_mode, weighted_b2):
                    selected_indices = [int(label.split()[-1]) for label in selected_labels]
                    audio_list, info, message, conv_text = interface.evolve_generation(
                        selected_indices, mutation_rate, mutation_strength, elite_count, fresh_count,
                        crossover_mode=crossover_mode, sdedit_strength=sdedit_strength,
                        p_mut=p_mut, mutation_mu_min=mutation_mu_min, mutation_mu_max=mutation_mu_max,
                        random_sample_count=int(random_sample_count),
                        random_b1_count=int(random_b1_count),
                        x_T_mode=x_T_mode, weighted_b2=weighted_b2)
                    return _pack_outputs(audio_list, info, message) + [conv_text]

                def rollback_wrapper():
                    audio_list, info, message = interface.rollback_generation(steps=1)
                    return _pack_outputs(audio_list, info, message) + [""]

                def save_wrapper():
                    return interface.save_session()

                def seed_selection_wrapper(prompt, n_candidates, x_T_seed_str):
                    audio_list, status, seed_str = interface.run_seed_selection(
                        prompt, n_candidates, x_T_seed_str)
                    n = len(audio_list)
                    audio_updates = []
                    for i in range(SEED_SELECTION_MAX_SIZE):
                        if i < n:
                            audio_updates.append(gr.update(value=audio_list[i], visible=True))
                        else:
                            audio_updates.append(gr.update(value=None, visible=False))
                    choices = [f"候補 {i}" for i in range(n)]
                    return audio_updates + [gr.update(choices=choices, value=None), status, seed_str]

                def seed_select_wrapper(winner_label, cond_slerp_alpha, weighted_b2):
                    audio_list, info, message, seed_str = interface.select_seed_winner(
                        winner_label, cond_slerp_alpha, weighted_b2=weighted_b2)
                    return (_pack_outputs(audio_list, info, message)
                            + [""] + [seed_str]
                            + [gr.update(visible=False, value="shared")])

                def return_to_gacha_wrapper(selected_labels, n_candidates):
                    selected_indices = [int(label.split()[-1]) for label in selected_labels]
                    audio_list, status, seed_str = interface.return_to_gacha(
                        selected_indices, n_candidates)
                    n = len(audio_list)
                    audio_updates = []
                    for i in range(SEED_SELECTION_MAX_SIZE):
                        if i < n:
                            audio_updates.append(gr.update(value=audio_list[i], visible=True))
                        else:
                            audio_updates.append(gr.update(value=None, visible=False))
                    choices = [f"候補 {i}" for i in range(n)]
                    return audio_updates + [gr.update(choices=choices, value=None), status, seed_str]

                all_outputs = (audio_components
                               + [selection_group, info_display, status_display, audio_paths_state]
                               + status_components
                               + [convergence_display])

                init_button.click(
                    fn=init_wrapper,
                    inputs=[prompt_input, variation_strength_slider, ga_mode_radio,
                            transform_init_std_slider, base_noise_seed_input,
                            cond_slerp_alpha_slider, cond_x_T_seed_input,
                            x_T_mode_radio, weighted_b2_checkbox],
                    outputs=all_outputs + [cond_x_T_seed_input]
                )
                evolve_button.click(
                    fn=evolve_wrapper,
                    inputs=[selection_group, mutation_rate_slider, mutation_strength_slider,
                            elite_count_slider, fresh_count_slider,
                            crossover_mode_radio, sdedit_strength_slider,
                            p_mut_slider, mutation_mu_min_slider, mutation_mu_max_slider,
                            random_sample_count_slider, random_b1_count_slider,
                            x_T_mode_radio, weighted_b2_checkbox],
                    outputs=all_outputs
                )
                rollback_button.click(fn=rollback_wrapper, inputs=[], outputs=all_outputs)
                save_button.click(fn=save_wrapper, inputs=[], outputs=[status_display])

                seed_selection_button.click(
                    fn=seed_selection_wrapper,
                    inputs=[prompt_input, seed_selection_n_slider, cond_x_T_seed_input],
                    outputs=seed_selection_audio_components + [seed_selection_radio, seed_selection_status, cond_x_T_seed_input],
                )
                seed_select_button.click(
                    fn=seed_select_wrapper,
                    inputs=[seed_selection_radio, cond_slerp_alpha_slider, weighted_b2_checkbox],
                    outputs=all_outputs + [cond_x_T_seed_input, x_T_mode_radio],
                )

                return_to_gacha_button.click(
                    fn=return_to_gacha_wrapper,
                    inputs=[selection_group, seed_selection_n_slider],
                    outputs=seed_selection_audio_components + [seed_selection_radio, seed_selection_status, cond_x_T_seed_input],
                )

            # ===== スタイル変換タブ =====
            with gr.Tab("スタイル変換"):
                with gr.Row():
                    with gr.Column(scale=2):
                        with gr.Group():
                            gr.Markdown("### 🎵 音声入力")
                            st_audio_a = gr.Audio(label="音声A (コンテンツ元)", type="filepath")
                            st_audio_b = gr.Audio(label="音声B (スタイル参照)", type="filepath")
                            st_base_prompt = gr.Textbox(
                                label="ベースプロンプト (任意)", placeholder="例: music", value="")
                            st_topk_slider = gr.Slider(
                                minimum=3, maximum=10, value=5, step=1,
                                label="スタイル語数 Top-K",
                                info="音声Bから選出するスタイル語の数"
                            )

                        with gr.Group():
                            gr.Markdown("### ⚙️ 初期パラメータ範囲")
                            with gr.Row():
                                st_noise_min = gr.Slider(0.05, 0.5, value=0.1, step=0.05,
                                                         label="ノイズ強度 最小")
                                st_noise_max = gr.Slider(0.05, 0.5, value=0.4, step=0.05,
                                                         label="ノイズ強度 最大")
                            with gr.Row():
                                st_gs_min = gr.Slider(1.0, 15.0, value=3.0, step=0.5,
                                                      label="ガイダンス 最小")
                                st_gs_max = gr.Slider(1.0, 15.0, value=10.0, step=0.5,
                                                      label="ガイダンス 最大")

                        with gr.Group():
                            gr.Markdown("### 🔀 進化パラメータ")
                            st_mutation_noise = gr.Slider(0.0, 0.1, value=0.05, step=0.01,
                                                          label="突然変異 ノイズ強度σ")
                            st_mutation_gs = gr.Slider(0.0, 3.0, value=1.0, step=0.1,
                                                       label="突然変異 ガイダンスσ")
                            st_mutation_mask = gr.Slider(0.0, 0.1, value=0.05, step=0.01,
                                                         label="突然変異 マスクσ")
                            st_elite_count = gr.Slider(0, 3, value=1, step=1, label="エリート保存数")

                        with gr.Group():
                            gr.Markdown("### 🎮 コントロール")
                            st_init_button = gr.Button(
                                "🎨 スタイル転送を初期化", variant="primary", size="lg")
                            st_evolve_button = gr.Button(
                                "🧬 次世代を生成", variant="secondary", size="lg")

                    with gr.Column(scale=1):
                        st_style_words_display = gr.Markdown(
                            "#### スタイル語 (音声Bの特徴)\n初期化後に表示されます")
                        st_info_display = gr.Markdown("#### 情報\n準備中...")
                        st_status_display = gr.Textbox(
                            label="ステータス",
                            value="音声A・Bをアップロードして初期化してください",
                            interactive=False
                        )

                gr.Markdown("### 🎧 個体群 (スタイル変換結果)")
                st_selection_group = gr.CheckboxGroup(
                    choices=[], label="選択する個体",
                    info="気に入った結果を選択してください(複数選択可)"
                )
                st_audio_components = []
                st_status_components = []
                with gr.Row():
                    for i in range(population_size):
                        with gr.Column():
                            st_audio = gr.Audio(
                                label=f"個体 {i}", type="filepath", interactive=False)
                            st_status = gr.Textbox(
                                value="", label="遺伝子値", interactive=False,
                                lines=4, max_lines=5)
                            st_audio_components.append(st_audio)
                            st_status_components.append(st_status)

                def _get_st_status_list():
                    statuses = []
                    for i in range(population_size):
                        if i < len(interface.st_results):
                            genotype = interface.st_results[i][0]
                            statuses.append(IECInterface._get_individual_status(
                                genotype, i, self.show_directions))
                        else:
                            statuses.append("")
                    return statuses

                def _pack_st_outputs(audio_paths, style_words_md, info, message):
                    choices = [f"個体 {i}" for i in range(len(audio_paths))]
                    audio_outputs = audio_paths + [None] * (population_size - len(audio_paths))
                    status_outputs = _get_st_status_list()
                    return (audio_outputs
                            + [gr.CheckboxGroup(choices=choices, value=[]),
                               style_words_md, info, message]
                            + status_outputs)

                def st_init_wrapper(a_path, b_path, base_prompt, top_k,
                                    noise_min, noise_max, gs_min, gs_max):
                    paths, words_md, info, msg = interface.initialize_style_transfer(
                        a_path, b_path, base_prompt, top_k,
                        noise_min, noise_max, gs_min, gs_max)
                    return _pack_st_outputs(paths, words_md, info, msg)

                def st_evolve_wrapper(selected_labels, mutation_noise, mutation_gs,
                                      mutation_mask, elite_count):
                    paths, words_md, info, msg = interface.evolve_style_transfer(
                        selected_labels, mutation_noise, mutation_gs,
                        mutation_mask, elite_count)
                    return _pack_st_outputs(paths, words_md, info, msg)

                st_all_outputs = (st_audio_components
                                  + [st_selection_group,
                                     st_style_words_display,
                                     st_info_display,
                                     st_status_display]
                                  + st_status_components)

                st_init_button.click(
                    fn=st_init_wrapper,
                    inputs=[st_audio_a, st_audio_b, st_base_prompt, st_topk_slider,
                            st_noise_min, st_noise_max, st_gs_min, st_gs_max],
                    outputs=st_all_outputs
                )
                st_evolve_button.click(
                    fn=st_evolve_wrapper,
                    inputs=[st_selection_group, st_mutation_noise, st_mutation_gs,
                            st_mutation_mask, st_elite_count],
                    outputs=st_all_outputs
                )

            # ===== ベースライン比較タブ（Exp 5 対照条件: ランダム生成・進化なし） =====
            with gr.Tab("ベースライン比較"):
                gr.Markdown("""
                ### 🎲 ランダム生成ベースライン（進化なし）
                このタブでは IEC の進化機構（選択・淘汰・交叉・変異）を一切使用せず、
                ボタンを押すたびにプロンプトプールから独立に新しい音声候補を生成します。
                Exp 5（ユーザスタディ）で「進化あり」条件と比較する対照条件として使用してください。
                """)
                with gr.Row():
                    with gr.Column(scale=2):
                        with gr.Group():
                            gr.Markdown("### 🚀 生成")
                            baseline_prompt_input = gr.Textbox(
                                label="ベースプロンプト (空欄で完全ランダム)",
                                placeholder="例: music",
                                value=""
                            )
                            with gr.Row():
                                baseline_x_T_seed_input = gr.Textbox(
                                    label="固定x_T seed (空欄でランダム)",
                                    placeholder="例: 42", value="",
                                    scale=3,
                                )
                                baseline_copy_seed_button = gr.Button(
                                    "🔗 x_T選択フェーズのseedを使用", scale=2)
                            gr.Markdown(
                                "「通常生成」タブのx_T選択フェーズで選んだseedをコピーすれば、"
                                "x_T を固定した状態で進化なしランダム生成（複数世代）と比較できます。"
                            )
                            baseline_generate_button = gr.Button(
                                "🎲 ランダム個体群を生成（進化なし）", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        baseline_info_display = gr.Markdown("### 📊 情報\n準備中...")
                        baseline_status_display = gr.Textbox(
                            label="ステータス", value="ボタンを押してランダム生成を開始してください",
                            interactive=False
                        )

                gr.Markdown("### 🎧 個体群 (聴き比べてください。選択操作は不要です)")
                baseline_audio_components = []
                baseline_status_components = []
                with gr.Row():
                    for i in range(population_size):
                        with gr.Column():
                            b_audio = gr.Audio(label=f"個体 {i}", type="filepath", interactive=False)
                            b_status = gr.Textbox(
                                value="", label="生成元", interactive=False, lines=3, max_lines=4)
                            baseline_audio_components.append(b_audio)
                            baseline_status_components.append(b_status)

                def _get_baseline_status_list():
                    statuses = []
                    for i in range(population_size):
                        if i < len(interface.baseline_results):
                            genotype = interface.baseline_results[i][0]
                            statuses.append(IECInterface._get_individual_status(
                                genotype, i, self.show_directions))
                        else:
                            statuses.append("")
                    return statuses

                def _pack_baseline_outputs(audio_list, info, message):
                    audio_outputs = audio_list + [None] * (population_size - len(audio_list))
                    status_outputs = _get_baseline_status_list()
                    return [info, message] + audio_outputs + status_outputs

                def baseline_generate_wrapper(prompt, x_T_seed_str):
                    audio_list, info, message, seed_str = interface.generate_random_baseline(
                        prompt, x_T_seed_str)
                    return _pack_baseline_outputs(audio_list, info, message) + [seed_str]

                baseline_all_outputs = (
                    [baseline_info_display, baseline_status_display]
                    + baseline_audio_components
                    + baseline_status_components
                )

                baseline_generate_button.click(
                    fn=baseline_generate_wrapper,
                    inputs=[baseline_prompt_input, baseline_x_T_seed_input],
                    outputs=baseline_all_outputs + [baseline_x_T_seed_input]
                )
                baseline_copy_seed_button.click(
                    fn=lambda seed: seed,
                    inputs=[cond_x_T_seed_input],
                    outputs=[baseline_x_T_seed_input],
                )

    return demo


def launch_interface(
    model_name: str = "audioldm-s-full-v2",
    population_size: int = 6,
    duration: float = 5.0,
    share: bool = False,
    server_port: int = 7860
):
    """
    Gradioインターフェースを起動
    
    Args:
        model_name: AudioLDMモデル名
        population_size: 個体数
        duration: 音声長(秒)
        share: 公開リンクを生成するか
        server_port: サーバーポート
    """
    demo = create_gradio_interface(
        model_name=model_name,
        population_size=population_size,
        duration=duration
    )
    
    demo.launch(
        share=share,
        server_port=server_port,
        server_name="0.0.0.0"
    )


if __name__ == "__main__":
    # デフォルト設定で起動
    launch_interface(
        population_size=6,
        duration=5.0,
        share=False
    )
