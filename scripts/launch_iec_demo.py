#!/usr/bin/env python3
"""
CLAP-IEC デモ専用 Gradio Web Interface Launcher

二段階交互探索（x_Tガチャ ↔ CLAP-IEC）のデモシナリオに特化した
専用インターフェースの起動スクリプト。conditioning モードのみを扱う。
"""

import argparse
import os
import sys

from audioldm.iec_demo_gradio import launch_demo_interface


def wait_for_go() -> None:
    """--defer_launch：画面を作り終えたら知らせ、標準入力に 1 行（合図）が来るまでポートを開けずに待つ。
    run_self_trial.py が、前の段階の間に次の試行の画面を作っておくのに使う（2026-12-18）。
    合図を送る側が先に終わった（標準入力が閉じた）ときは、開けずに終える。"""
    print("READY：画面を作り終えました。合図を待っています", flush=True)
    if not sys.stdin.readline():
        print("合図が来ないまま標準入力が閉じたので、終わります", flush=True)
        raise SystemExit(0)
    print("GO：ポートを開けます", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="CLAP-IEC デモ: x_Tガチャ ↔ 意味空間IEC の二段階交互探索",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
  # デフォルト設定で起動（audioldm-m-full, 6個体, 5秒, ポート8080）
  NUMBA_CACHE_DIR=/tmp/numba_cache HF_HOME=/tmp/huggingface_cache \\
    python scripts/launch_iec_demo.py

  # カスタム設定
  NUMBA_CACHE_DIR=/tmp/numba_cache HF_HOME=/tmp/huggingface_cache \\
    python scripts/launch_iec_demo.py --model_name audioldm-m-full --duration 5.0 --port 8080

  # Winからは http://192.168.100.16:8080/ にアクセス
        """
    )
    parser.add_argument("--model_name", type=str, default="audioldm-m-full",
                        help="AudioLDMモデル名 (デフォルト: audioldm-m-full)")
    parser.add_argument("--population_size", type=int, default=6,
                        help="1世代あたりの個体数 (デフォルト: 6)")
    parser.add_argument("--backend", type=str, default="audioldm",
                        choices=["audioldm", "musicldm"],
                        help="生成バックエンド (デフォルト: audioldm)")
    parser.add_argument("--duration", type=float, default=None,
                        help="生成する音声の長さ(秒)。未指定なら各バックエンドの\n"
                             "訓練長（audioldm: 10.0 / musicldm: 10.24）。\n"
                             "訓練長から外れると品質が落ちるので原則そのままにする")
    parser.add_argument("--ddim_steps", type=int, default=50,
                        help="DDIM のステップ数 (既定: 50)。\n"
                             "生成時間はほぼステップ数に比例する。\n"
                             "50 は画像LDM(Stable Diffusion)の diffusers 既定と同じ水準で、\n"
                             "試聴で 200 との差が聴き取れなかったため採用。\n"
                             "参考: AudioLDM 公式は 200 / diffusers の AudioLDMPipeline は 10")
    parser.add_argument("--guidance_scale", type=float, default=None,
                        help="classifier-free guidance の強さ w。未指定なら各バックエンドの既定\n"
                             "（musicldm: 2.0 = MusicLDM の論文と diffusers の既定 / audioldm: 2.5）。\n"
                             "段階数と違い、w はモデルの既定から動かさない（2026-12-17）")
    parser.add_argument("--defer_launch", action="store_true",
                        help="実験用画面（--ui study）で、画面を作り終えてもポートを開けず、標準入力の合図を待つ。\n"
                             "run_self_trial.py が次の試行を前もって用意するのに使う")
    parser.add_argument("--precision", choices=["fp32", "fp16"], default=None,
                        help="生成の計算精度。未指定なら各バックエンドの既定\n"
                             "（musicldm: fp16 = 2026-12-18 から。本実験の時間を縮めるため / audioldm: fp32）。\n"
                             "文章の符号化はいつも fp32。fp16 で困ったときは --precision fp32 で戻せる")
    parser.add_argument("--present_seconds", type=float, default=None,
                        help="被験者に提示する音声長(秒)。未指定なら生成した全長を提示。\n"
                             "**生成長は訓練長に固定したまま、聴かせる長さだけ短くする。**\n"
                             "保存は常に全長なので客観分析(MFCC)には影響しない。\n"
                             "ユーザスタディでは 5.12 を推奨（探索コストが半分になる）")
    parser.add_argument("--show_directions", action="store_true",
                        help="初期化フェーズで引いた方向語を画面に表示する。\n"
                             "既定は非表示（被験者が音ではなく語で選ぶのを防ぐため）。\n"
                             "開発・パイロットでプールの中身を確認したいときだけ使う")
    parser.add_argument("--show_variation", action="store_true",
                        help="バリエーションガチャ（区間の振り直し）のUIを表示する。\n"
                             "既定は非表示（評価対象外・手打ち条件に同等機能がないため）")
    parser.add_argument("--cond_crossover", type=str, default="extrapolate",
                        choices=["extrapolate", "interpolate"],
                        help="第2段階の交叉 (既定: extrapolate)。\n"
                             "extrapolate: 非選択→選択の測地線を選択個体の先へ延長する。\n"
                             "             選ばなかった個体から離れる向きに進むので個体群が縮まない\n"
                             "interpolate: 従来の選択2体間の SLERP。世代ごとに個体群が縮む")
    parser.add_argument("--extrap_alpha", type=str, default="1.1,1.5",
                        help="外挿の alpha 範囲 lo,hi (既定: 1.1,1.5)。\n1.0 は選択個体そのもの（x_T 共有のため音まで同一）")
    parser.add_argument("--anchor_floor", type=float, default=0.45,
                        help="外挿した子の cos(子, c*) の下限 (既定: 0.45)。\n"
                             "下回ったら alpha を縮める。負の値で無効")
    parser.add_argument("--anchor_follow", type=float, default=0.0,
                        help="c* を毎世代、選んだ個体の重心へこの割合だけ寄せる (既定: 0 = 固定)。\n"
                             "c* は注入の中心・注入帯・外挿の下限の基準なので、固定だと探索が\n"
                             "出発点につなぎ止められる。0.3〜0.6 でハズレ出発からの回復が良くなる")
    parser.add_argument("--no_feedback", action="store_true",
                        help="選択非反映条件（ユーザスタディの対照 N）。画面・操作・第1段階は提案と\n"
                             "同じだが、第2段階の次世代に選択を使わず、毎世代 c* のまわりから注入だけで\n"
                             "作り直す（エリート・外挿・変異・追随なし）。two_axis でのみ有効")
    parser.add_argument("--method_label", type=str, default=None,
                        help="画面の見出しに出す方法名（例: 方法3）。3条件では提示順で呼ぶので\n"
                             "被験者ごとに指定する。未指定なら two_axis=方法1 / text_baseline=方法2")
    parser.add_argument("--trial_label", type=str, default=None,
                        help="実験用画面の見出しの先頭に出す試行の番号（例: 試行 1/6）。渡すと、\n"
                             "方法どうしが独立していることの一文も出す（練習では渡さない）")
    parser.add_argument("--min_right_steps", type=int, default=2,
                        help="実験用画面（P・N）で、右へ進むたびに続けて「次の候補を出す」を押す回数の\n"
                             "下限 (既定: 2)。届くまで「← 初期値を引き直す」を押せず、届いた区間が一度もない間は\n"
                             "決められない。0 で制限なし")
    parser.add_argument("--port", type=int, default=8080,
                        help="サーバーポート番号 (デフォルト: 8080)")
    parser.add_argument("--share", action="store_true",
                        help="Gradioの公開リンクを生成する")
    parser.add_argument("--mode", type=str, default="two_axis",
                        choices=["two_axis", "single_axis", "text_baseline"],
                        help="two_axis: 2軸交互探索(提案/方法1) / "
                             "single_axis: 単軸CLAP-IEC(温存・非使用) / "
                             "text_baseline: テキスト手打ちベースライン(対照/方法2) "
                             "(デフォルト: two_axis)")
    parser.add_argument("--condition", type=str, default=None,
                        help="ユーザスタディの条件ラベル (例: A / B)")
    parser.add_argument("--participant_id", type=str, default=None,
                        help="被験者ID。指定時は output/<participant>/<condition>/ に保存")
    parser.add_argument("--target_prompt_id", type=str, default=None,
                        help="お題(ターゲットプロンプト)の識別子")
    parser.add_argument("--min_search_seconds", type=float, default=0.0,
                        help="実験用の画面のみ：最初の操作からこの秒数までは「これに決める」を受け付けない\n"
                             "（最低時間。3方法で同じにする。既定 0 = なし）")
    parser.add_argument("--limit_seconds", type=float, default=0.0,
                        help="実験用の画面のみ：最初の操作からこの秒数を過ぎたら、画面の下に「時間になりました」を\n"
                             "出す（打ち切りはしない。既定 0 = 出さない）")
    parser.add_argument("--task_keyword", type=str, default=None,
                        help="お題のキーワード（例：「元気の出る曲」）。両条件の画面上部に同じ文言で出し、\n"
                             "session_meta.json と各ログに記録する（指導教員の提言 2026-10-20）")
    parser.add_argument("--order", type=str, default=None,
                        help="提示順 (例: AB / BA)")
    parser.add_argument("--translate_backend", type=str, default="auto",
                        choices=["auto", "gas", "google", "marian", "none"],
                        help="手打ち条件の日→英翻訳 (既定: auto)。\n"
                             "gas:    Google Apps Script のプロキシ。APIキー不要。推奨\n"
                             "google: Cloud Translation API v2。要 GOOGLE_TRANSLATE_API_KEY。\n"
                             "        逆翻訳も表示できるのでユーザスタディ推奨\n"
                             "marian: ローカル opus-mt-ja-en。品質不十分（誤訳の実例あり）\n"
                             "none:   素通し")
    parser.add_argument("--gas_translate_url", type=str, default=None,
                        help="GAS 翻訳プロキシの URL。\n"
                             "未指定なら環境変数 GAS_TRANSLATE_URL を見る")
    parser.add_argument("--semantic_pool", type=str, default=None,
                        help="意味方向プールのJSON (scripts/build_semantic_pool.py の出力)。\n"
                             "未指定なら人手構成の99語プールを使う")
    parser.add_argument("--injection_band", type=str, default=None,
                        help="変異・注入でプールから引く方向を、c* との cos 類似度が\n"
                             "この帯 lo,hi に入るものに限る。未指定ならプール全体から引く。\n"
                             "実験（説明文プール・MusicLDM）では 0.2,0.7：c* とほぼ同じ意味（cos 0.7 超）の\n"
                             "説明文と、c* から遠い側の半分（cos 0.2 未満）を除く\n"
                             "（docs/caption_pool_procedure.md 付録 A.7・A.8、2026-12-14）。\n"
                             "値が負で始まるときは --injection_band=-1,0.7 と = で書く")
    parser.add_argument("--output_dir", type=str, default="./output/iec_gradio",
                        help="セッション保存先のルート (ユーザスタディ時は ./output/iec_user_study 推奨)")
    parser.add_argument("--ui", type=str, default="auto", choices=["auto", "study", "demo"],
                        help="画面の種類 (既定: auto)。\n"
                             "study: 実験用（audioldm/study_ui.py）。設定の部品・専門用語を出さず、\n"
                             "       P・N・T を同じ見た目にする\n"
                             "demo:  オープンキャンパス用のデモ画面（iec_demo_gradio.py）\n"
                             "auto:  --condition を指定したら study、しなければ demo")
    parser.add_argument("--n_candidates", type=int, default=None,
                        help="実験用画面の左（音を1つ選ぶ）の候補数。既定は --population_size。\n"
                             "参加者は変えられない（2026-11-15 のシミュレーションで 6 を採用）")
    args = parser.parse_args()
    ui = args.ui if args.ui != "auto" else ("study" if args.condition else "demo")
    if ui == "study" and args.mode == "single_axis":
        parser.error("実験用画面は two_axis / text_baseline のみ")
    if args.defer_launch and ui != "study":
        parser.error("--defer_launch は実験用画面（--ui study）でのみ使えます")
    if ui == "study" and (args.show_directions or args.show_variation):
        parser.error("実験用画面では --show_directions / --show_variation は使えない（--ui demo で使う）")

    injection_band = None
    if args.injection_band:
        lo, hi = (float(v) for v in args.injection_band.split(","))
        if not (lo < hi):
            parser.error("--injection_band は lo,hi で lo < hi にしてください")
        injection_band = (lo, hi)

    lo, hi = (float(v) for v in args.extrap_alpha.split(","))
    if not (1.0 <= lo <= hi):
        parser.error("--extrap_alpha は lo,hi で 1.0 <= lo <= hi にしてください")
    extrap_alpha_range = (lo, hi)
    anchor_floor = args.anchor_floor if args.anchor_floor >= 0 else None
    if not (0.0 <= args.anchor_follow < 1.0):
        parser.error("--anchor_follow は 0 以上 1 未満にしてください")
    if args.no_feedback and args.mode != "two_axis":
        parser.error("--no_feedback は --mode two_axis でのみ使えます")

    semantic_pool = None
    if args.semantic_pool:
        from audioldm.prompt_pool import load_pool_json
        semantic_pool = load_pool_json(args.semantic_pool)
        print(f"意味方向プール: {args.semantic_pool} ({len(semantic_pool)} 方向)")
        # 埋め込みの読み込みはパイプライン側で行う。バックエンド構築後でないと
        # 実際に動いているモデル名と照合できないため（launcher は実モデルを知らない）。

    try:
        if ui == "study":
            from audioldm.study_ui import launch_study_interface
            print(f"画面: 実験用（{args.mode}、左の候補数 {args.n_candidates or args.population_size}）")
            launch_study_interface(
                mode=args.mode,
                server_port=args.port,
                share=args.share,
                before_launch=wait_for_go if args.defer_launch else None,
                population_size=args.population_size,
                n_candidates=args.n_candidates,
                method_label=args.method_label,
                trial_label=args.trial_label,
                min_right_steps=args.min_right_steps,
                task_keyword=args.task_keyword,
                min_search_seconds=args.min_search_seconds,
                limit_seconds=args.limit_seconds,
                model_name=args.model_name,
                duration=args.duration,
                backend=args.backend,
                ddim_steps=args.ddim_steps,
                guidance_scale=args.guidance_scale,
                present_seconds=args.present_seconds,
                precision=args.precision,
                cond_crossover=args.cond_crossover,
                extrap_alpha_range=extrap_alpha_range,
                anchor_floor=anchor_floor,
                anchor_follow=args.anchor_follow,
                selection_feedback=not args.no_feedback,
                condition=args.condition,
                participant_id=args.participant_id,
                target_prompt_id=args.target_prompt_id,
                order=args.order,
                output_dir=args.output_dir,
                injection_band=injection_band,
                prompt_pool=semantic_pool,
                pool_embeddings_path=args.semantic_pool,
                translate_backend=args.translate_backend,
                translate_url=args.gas_translate_url,
            )
            return
        launch_demo_interface(
            model_name=args.model_name,
            population_size=args.population_size,
            duration=args.duration,
            backend=args.backend,
            show_variation=args.show_variation,
            show_directions=args.show_directions,
            ddim_steps=args.ddim_steps,
            guidance_scale=args.guidance_scale,
            present_seconds=args.present_seconds,
            cond_crossover=args.cond_crossover,
            extrap_alpha_range=extrap_alpha_range,
            anchor_floor=anchor_floor,
            anchor_follow=args.anchor_follow,
            selection_feedback=not args.no_feedback,
            method_label=args.method_label,
            share=args.share,
            server_port=args.port,
            mode=args.mode,
            condition=args.condition,
            participant_id=args.participant_id,
            target_prompt_id=args.target_prompt_id,
            task_keyword=args.task_keyword,
            order=args.order,
            output_dir=args.output_dir,
            injection_band=injection_band,
            prompt_pool=semantic_pool,
            pool_embeddings_path=args.semantic_pool,
            translate_backend=args.translate_backend,
            translate_url=args.gas_translate_url,
        )
    except KeyboardInterrupt:
        print("\n\nサーバーを停止しました。")
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
