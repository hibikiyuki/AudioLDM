"""
CLAP-IEC デモ専用 Gradio UI
============================

二段階交互探索（x_Tガチャ ↔ CLAP-IEC）のデモシナリオを円滑に実行するための
専用インターフェース。conditioning モードに特化し、過去の GA モード／スタイル変換の
UI は一切含まない。

設計方針:
  - 左半分 = x_Tガチャ（音の質感を選ぶ）。プロンプト/seed/N を決めて候補を生成し、
    候補を1つ選んで IEC を開始する。
  - 右半分 = CLAP-IEC（音楽的方向を進化させる）。個体群を提示し、進化パラメータを
    設定して次世代を生成。必要なら「ガチャに戻る」で質感探索へ往復する。
  - スクロール最小・一画面完結を目指したコンパクトな二段組レイアウト。
  - 候補/個体は固定サイズのグリッドセルに表示し、個体数によらず1セルあたりの
    表示面積が常に一定（CSS Grid の固定トラックで担保）。
  - 選択は専用コンポーネントではなく、各セルのボタンをクリックして行う
    （選択中はボタンが primary 表示 + ✓ ラベルに変わる）。

ロジックは既存の :class:`audioldm.iec_gradio.IECInterface` をそのまま再利用する。
"""

import gradio as gr
from typing import Optional

from audioldm.iec_gradio import IECInterface
from audioldm.prompt_pool import DEFAULT_DEMO_PROMPT, DEMO_PROMPT_EXAMPLES


# x_Tガチャ候補の最大数（2列グリッド × 5行）。N スライダー範囲(4-10)に合わせる。
MAX_CANDIDATES = 10
# 候補グリッドの列数
CAND_COLS = 2


CUSTOM_CSS = """
/* お題のキーワード: 両条件で同じ見た目・同じ文言 */
.task-banner { border: 2px solid var(--color-accent); border-radius: 10px;
               padding: 6px 14px !important; margin-bottom: 6px; }
/* 選んだ音の履歴: 長くなるのでスクロールさせる */
.history-list { max-height: 420px; overflow-y: auto !important; }
/* 候補グリッド: 2列固定トラック。表示数によらず各セル幅 = 1/2 で一定 */
.cand-grid {
    display: grid !important;
    grid-template-columns: repeat(2, 1fr) !important;
    gap: 8px !important;
}
/* 個体グリッド: 2列固定トラック。個体数によらず各セル幅 = 1/2 で一定 */
.pop-grid {
    display: grid !important;
    grid-template-columns: repeat(2, 1fr) !important;
    gap: 8px !important;
}
/* セル共通: 固定の枠。min-width:0 でグリッド内の伸長を防ぐ */
.cell {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 8px !important;
    padding: 5px !important;
    min-width: 0 !important;
    overflow: visible !important;
}
.cell .wrap, .cell > div { min-width: 0 !important; overflow: visible !important; }
/* 個体の生成元キャプション: 高さ固定でセル高さを一定に保つ */
.cell-cap {
    font-size: 11px !important;
    line-height: 1.25 !important;
    height: 52px !important;
    overflow: hidden !important;
    margin: 2px 0 0 0 !important;
    color: var(--body-text-color-subdued) !important;
}
.cell-cap p { margin: 0 !important; }
/* 選択ボタンをコンパクトに */
.cell button { min-height: 30px !important; padding: 2px 4px !important; font-size: 12px !important; }
/* パネル見出し */
.panel-head { font-weight: 600; margin-bottom: 4px; }
footer { display: none !important; }

/* ===== 区間スライダー（つまみ2つ・自作） ===== */
.rs-box { margin: 6px 4px 2px 4px; }
.rs-label {
    font-size: 12px; color: var(--body-text-color-subdued);
    display: flex; justify-content: space-between; align-items: baseline;
    margin-bottom: 2px;
}
.rs-readout { font-weight: 600; color: var(--body-text-color); }
.rs-wrap { position: relative; height: 30px; }
.rs-track {
    position: absolute; top: 12px; left: 0; right: 0; height: 6px;
    border-radius: 3px; background: var(--border-color-primary);
}
.rs-range {
    position: absolute; top: 12px; height: 6px; border-radius: 3px;
    background: var(--color-accent, #f97316);
}
.rs-wrap input[type=range] {
    position: absolute; top: 4px; left: 0; width: 100%; height: 22px; margin: 0;
    -webkit-appearance: none; appearance: none;
    background: transparent; pointer-events: none;
}
.rs-wrap input[type=range]:focus { outline: none; }
/* トラックはCSSで描くので入力自体のトラックは透明。つまみだけ操作可能にする */
.rs-wrap input[type=range]::-webkit-slider-runnable-track {
    background: transparent; border: none; height: 22px;
}
.rs-wrap input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none; pointer-events: auto;
    width: 16px; height: 16px; margin-top: 3px; border-radius: 50%;
    background: var(--color-accent, #f97316); border: 2px solid #fff;
    cursor: pointer; box-shadow: 0 1px 3px rgba(0,0,0,.4);
}
.rs-wrap input[type=range]::-moz-range-track {
    background: transparent; border: none; height: 22px;
}
.rs-wrap input[type=range]::-moz-range-thumb {
    pointer-events: auto;
    width: 14px; height: 14px; border-radius: 50%;
    background: var(--color-accent, #f97316); border: 2px solid #fff;
    cursor: pointer;
}
/* Gradioの数値入力はDOMに残したまま視覚的に隠す（JSから値を同期するため） */
.rs-hidden {
    position: absolute !important; width: 1px !important; height: 1px !important;
    padding: 0 !important; margin: -1px !important; overflow: hidden !important;
    clip: rect(0,0,0,0) !important; white-space: nowrap !important; border: 0 !important;
}
"""

# 区間スライダー本体。Gradio 4.44 には RangeSlider が無いため自作する。
# 2本の input[type=range] を重ね、つまみだけ pointer-events:auto にして
# 「1ウィジェットで開始・終了の両端を指定」を実現する。
RANGE_SLIDER_HTML = """
<div class="rs-box" id="regen_range_widget">
  <div class="rs-label">
    <span>再生成する区間（区間外は固定）</span>
    <span class="rs-readout" id="rsReadout">50% – 100%</span>
  </div>
  <div class="rs-wrap">
    <div class="rs-track"></div>
    <div class="rs-range" id="rsRange"></div>
    <input type="range" id="rsStart" min="0" max="100" step="5" value="50"
           aria-label="再生成する区間の開始">
    <input type="range" id="rsEnd" min="0" max="100" step="5" value="100"
           aria-label="再生成する区間の終了">
  </div>
</div>
"""

# 候補音声の排他再生。別の候補を再生したら前のものを自動で止める。
# 同時に2つ聴くケースは無く、いちいち停止を押すのが探索の負担になるため
# （10秒提示だと特に効く）。play イベントはバブリングしないので document でキャプチャする。
#
# **提案条件と手打ち条件の両方に適用する。** 片方だけにすると聴取の手数に差が出て、
# それ自体が測定対象（探索コスト）なので交絡になる。
EXCLUSIVE_AUDIO_SNIPPET = """
  if (!window.__iecExclusiveAudioBound) {
    window.__iecExclusiveAudioBound = true;

    // Gradio 4.x の Audio は wavesurfer.js を使い、内部の <audio> 要素を
    // document.createElement("audio") で作るだけで **DOM に挿入しない**。
    // 切り離された要素のイベントは document まで伝播しないので、
    // document.addEventListener('play', ..., true) では拾えなかった。
    // → play() の呼び出し自体を差し替え、再生した要素を記録して他を止める。
    // wavesurfer は media の pause イベントを購読しているので（onMediaEvent("pause")）、
    // 外から pause しても再生ボタンの状態は正しく追従する。
    var reg = new Set();
    window.__iecAudioRegistry = reg;              // 動作確認用
    var origPlay = HTMLMediaElement.prototype.play;
    HTMLMediaElement.prototype.play = function () {
      reg.add(this);
      reg.forEach(function (el) {
        if (el !== this && !el.paused) {
          try { el.pause(); } catch (err) { /* 無視 */ }
        }
      }, this);
      return origPlay.apply(this, arguments);
    };

    // DOM に挿入された素のプレイヤー（長尺生成の出力など）も押さえる。
    document.addEventListener('play', function (ev) {
      if (!(ev.target instanceof HTMLMediaElement)) return;
      reg.add(ev.target);
    }, true);

    console.log('[IEC] 排他再生を有効化しました');
  }
"""

EXCLUSIVE_AUDIO_JS = "() => {" + EXCLUSIVE_AUDIO_SNIPPET + "}"

# 区間スライダー → 隠しGradio数値入力への同期。
# Gradio はコンポーネントを非同期マウントするため、要素が現れるまでポーリングする。
RANGE_SLIDER_JS = """
() => {
""" + EXCLUSIVE_AUDIO_SNIPPET + """
  const MINGAP = 5;
  function setGradioNumber(wrapId, val) {
    const wrap = document.getElementById(wrapId);
    if (!wrap) return;
    const input = wrap.querySelector('input');
    if (!input) return;
    if (String(input.value) === String(val)) return;
    // ネイティブsetter経由で入れないとフレームワーク側が変更を検知しないことがある
    const setter = Object.getOwnPropertyDescriptor(
      window.HTMLInputElement.prototype, 'value').set;
    setter.call(input, String(val));
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }
  function init() {
    const s = document.getElementById('rsStart');
    const e = document.getElementById('rsEnd');
    const bar = document.getElementById('rsRange');
    const out = document.getElementById('rsReadout');
    if (!s || !e || !bar || !out) return false;
    if (s.dataset.rsBound === '1') return true;
    s.dataset.rsBound = '1';
    function render() {
      const a = parseInt(s.value, 10), b = parseInt(e.value, 10);
      bar.style.left = a + '%';
      bar.style.width = Math.max(0, b - a) + '%';
      out.textContent = a + '% – ' + b + '%';
      setGradioNumber('regen_start_num', a);
      setGradioNumber('regen_end_num', b);
    }
    s.addEventListener('input', () => {
      let a = parseInt(s.value, 10);
      const b = parseInt(e.value, 10);
      if (a > b - MINGAP) { a = Math.max(0, b - MINGAP); s.value = a; }
      render();
    });
    e.addEventListener('input', () => {
      let b = parseInt(e.value, 10);
      const a = parseInt(s.value, 10);
      if (b < a + MINGAP) { b = Math.min(100, a + MINGAP); e.value = b; }
      render();
    });
    render();
    return true;
  }
  if (!init()) {
    const iv = setInterval(() => { if (init()) clearInterval(iv); }, 200);
    setTimeout(() => clearInterval(iv), 15000);
  }
}
"""


def task_banner(task_keyword: Optional[str]) -> None:
    """お題のキーワードを画面上部に出す（両条件で同じ文言。gr.Blocks の中で呼ぶ）。

    指導教員の提言（2026-10-20）：好みを漠然と聞くより、実験者が指定したキーワードに
    近づいていると感じるかを評価する。被験者が常にお題を確認できるようにする。
    """
    if task_keyword:
        gr.Markdown(f"### お題：「{task_keyword}」\nこの言葉に近いと感じる音を探してください。",
                    elem_classes=["task-banner"])


def build_history_area(interface: IECInterface, finalize, intro: str):
    """選んだ音の履歴（＝最終候補）を組み立てる。gr.Blocks の中で呼ぶこと。

    履歴そのものはサーバー側（interface.selection_history）にあり、選択操作のたびに
    interface 側で自動追加される。ここは表示・試聴・確定と「★ 残す」だけを受け持つ。
    提案条件と手打ち条件で同じものを使う（片方だけに置くと聴き比べの手間が変わり交絡になる）。

    Args:
        finalize: 確定時に呼ぶ記録関数 finalize(item, history_size)
        intro: 見出しの下に出す説明文
    Returns:
        (outputs, make_star, refresh)
        - 選択操作のイベントには .then(refresh, outputs=outputs) で表示を更新する
        - make_star(pick_fn) は「★ 残す」のイベント関数を作る（inputs なし、outputs=outputs）
    """
    gr.Markdown("---\n### 🗂 選んだ音の履歴（最終候補）\n" + intro)
    with gr.Row():
        history_radio = gr.Radio(
            choices=[], label="履歴（新しい順）", scale=1, elem_classes=["history-list"])
        with gr.Column(scale=1):
            preview = gr.Audio(
                label="試聴", type="filepath", interactive=False,
                show_download_button=True, show_share_button=False,
            )
            decide_btn = gr.Button("✅ これに決定", variant="primary")
            final_status = gr.Textbox(label="", value="", interactive=False,
                                      lines=2, visible=False)
    history_msg = gr.Markdown("")
    outputs = [history_radio, history_msg]

    def refresh(msg: str = ""):
        # 選択中の値は保つ（履歴は増えるだけなので選択肢から消えない）
        return gr.update(choices=interface.history_choices()), msg

    def on_pick(choice):
        item = interface.history_item(choice)
        return gr.update(value=item["path"] if item else None)

    def decide(choice):
        item = interface.history_item(choice)
        if item is None:
            return gr.update(value="⚠️ 履歴から1つ選んでください", visible=True)
        finalize(item, len(interface.selection_history))
        return gr.update(
            value=f"✅ 「{item['label']}」を最終音声として確定し、保存しました\n"
                  f"📁 {interface.session_dir}",
            visible=True,
        )

    def make_star(pick_fn):
        def _star():
            pick = pick_fn()
            if pick is None:
                return refresh("⚠️ 残せる音がありません")
            if interface.add_to_history(pick, "star"):
                return refresh(f"★ 「{pick['label']}」を履歴に残しました")
            return refresh(f"「{pick['label']}」は既に履歴にあります")
        return _star

    history_radio.change(fn=on_pick, inputs=[history_radio], outputs=[preview])
    decide_btn.click(fn=decide, inputs=[history_radio], outputs=[final_status])
    return outputs, make_star, refresh


def create_demo_interface(
    model_name: str = "audioldm-m-full",
    population_size: int = 6,
    duration: float = 5.0,
    mode: str = "two_axis",
    condition: str = None,
    participant_id: str = None,
    target_prompt_id: str = None,
    task_keyword: str = None,
    order: str = None,
    output_dir: str = "./output/iec_gradio",
    injection_band=None,
    prompt_pool=None,
    pool_embeddings=None,
    pool_embeddings_path=None,
    translate_backend="auto",
    translate_url=None,
    backend="audioldm",
    show_variation: bool = False,
    show_directions: bool = False,
    ddim_steps: int = 50,
    guidance_scale: float = 2.5,
    present_seconds=None,
    cond_crossover: str = "extrapolate",
    extrap_alpha_range=(1.1, 1.5),
    anchor_floor=0.45,
    anchor_follow=0.0,
    selection_feedback: bool = True,
    method_label: str = None,
) -> gr.Blocks:
    """CLAP-IEC デモ専用インターフェースを構築する。

    mode:
      - "two_axis"   : 提案手法（x_Tガチャ ↔ CLAP-IEC の2軸交互探索）。
      - "single_axis": 対照条件（CLAP-IEC 単独）。x_T はシステムが
        ランダムに1つ固定（shared）し、ユーザは意味軸 c のみを進化させる。
        左パネル（x_Tガチャ）と「ガチャに戻る」を無効化する。
    """
    is_single = (mode == "single_axis")
    interface = IECInterface(
        model_name=model_name,
        population_size=population_size,
        duration=duration,
        output_dir=output_dir,
        condition=condition,
        participant_id=participant_id,
        target_prompt_id=target_prompt_id,
        task_keyword=task_keyword,
        order=order,
        injection_band=injection_band,
        prompt_pool=prompt_pool,
        pool_embeddings=pool_embeddings,
        pool_embeddings_path=pool_embeddings_path,
        translate_backend=translate_backend,
        translate_url=translate_url,
        backend=backend,
        show_directions=show_directions,
        ddim_steps=ddim_steps,
        guidance_scale=guidance_scale,
        present_seconds=present_seconds,
        cond_crossover=cond_crossover,
        extrap_alpha_range=extrap_alpha_range,
        anchor_floor=anchor_floor,
        anchor_follow=anchor_follow,
        selection_feedback=selection_feedback,
    )
    # デモは常に conditioning モードで動作する
    interface.iec_system.ga_mode = "conditioning"
    POP = population_size

    with gr.Blocks(title="AudioLDM-IEC Demo", css=CUSTOM_CSS,
                   js=RANGE_SLIDER_JS) as demo:
        if is_single:
            gr.Markdown(
                f"## 🎼 AudioLDM-IEC（{method_label or '方法2'}）\n"
                "プロンプトを決めて開始し、提示された候補から好みを選んで進化させる。"
            )
        else:
            gr.Markdown(
                f"## 🎼 AudioLDM-IEC（{method_label or '方法1'}）\n"
                "**左**で音の質感（x_T）を選び → **右**で音楽的方向（CLAP）を進化させる。"
            )
        task_banner(task_keyword)

        # 状態: ガチャ選択 = 単一 index (未選択は -1), IEC選択 = index のリスト
        cand_selected_state = gr.State(-1)
        pop_selected_state = gr.State([])

        with gr.Row(equal_height=False):

            # ============================================================
            # 左パネル: x_Tガチャ（音の質感）— 単軸条件(方法2)では非表示
            # ============================================================
            with gr.Column(scale=1, visible=not is_single):
                gr.Markdown("### 🎯 初期化 / x_Tガチャ", elem_classes=["panel-head"])

                # 開始方法。「おまかせ」は初期化フェーズ（候補ごとに異なる c をプールから引く）。
                # プロンプト入力を一度も要求せずに出発点を選べる。
                start_mode_radio = gr.Radio(
                    choices=[
                        ("おまかせ（プロンプト入力なし）", "free"),
                        ("プロンプトから", "prompt"),
                    ],
                    value="free",
                    label="開始方法",
                )

                with gr.Row(visible=False) as prompt_row:
                    prompt_box = gr.Textbox(
                        label="プロンプト", value=DEFAULT_DEMO_PROMPT,
                        placeholder="例: acoustic guitar, warm and gentle",
                        scale=3,
                    )
                    # 英語を思いつけない来場者向け。選ぶと prompt_box に流し込むだけで、
                    # prompt_box 自体は手入力可能なまま残す。
                    preset_dropdown = gr.Dropdown(
                        choices=DEMO_PROMPT_EXAMPLES, value=DEFAULT_DEMO_PROMPT,
                        label="例から選ぶ", filterable=False,
                        allow_custom_value=False, scale=2,
                    )
                with gr.Row():
                    seed_box = gr.Textbox(
                        label="x_T seed (空欄でランダム)", value="", placeholder="例: 42",
                        scale=2,
                    )
                    # 候補数 N は第2階段（IEC個体数 POP）とは独立。初期化・ガチャは
                    # 1回だけの操作なので、毎世代の負担が乗る第2段階とは設計要件が違う。
                    n_slider = gr.Slider(
                        minimum=2, maximum=MAX_CANDIDATES, value=POP, step=1,
                        label=f"候補数 N（IEC個体数 {POP} とは独立）", scale=1,
                    )
                    gacha_button = gr.Button("🎲 候補を生成", variant="primary", scale=1)
                # --- バリエーションガチャ（既定で非表示） ---
                # 選んだ候補の区間 [開始%, 終了%] だけを塗り直して振り直す機能。
                # 既定で隠す理由：
                #   - ユーザスタディの評価対象ではない（プロトコル §4 のセッション
                #     フローは 初期化 → 第2段階 → 第1段階 の三段階のみ）
                #   - 手打ち条件に同等の機能がないため、出すと比較に交絡が入る
                #   - MusicLDM バックエンド（Phase A）では区間インペインティングに未対応
                # コードは残してあるので show_variation=True で復活できる
                #   50-100=後半 / 30-70=中間(両端固定) / 0-50=前半
                with gr.Group(visible=show_variation) as variation_group:
                    gr.HTML(RANGE_SLIDER_HTML)
                    regen_start_num = gr.Number(
                        value=50, elem_id="regen_start_num",
                        elem_classes=["rs-hidden"], show_label=False, container=False)
                    regen_end_num = gr.Number(
                        value=100, elem_id="regen_end_num",
                        elem_classes=["rs-hidden"], show_label=False, container=False)
                    variation_button = gr.Button(
                        "🔁 選んだ区間を振り直す", variant="secondary")

                # --- 候補グリッド（固定2列） ---
                cand_cells, cand_audios, cand_buttons = [], [], []
                cand_star_buttons = []
                with gr.Column(elem_classes=["cand-grid"]):
                    for i in range(MAX_CANDIDATES):
                        with gr.Group(elem_classes=["cell"], visible=False) as cell:
                            audio = gr.Audio(
                                type="filepath", show_label=False,
                                show_download_button=True, show_share_button=False,
                                interactive=False, waveform_options=gr.WaveformOptions(
                                    show_recording_waveform=False),
                            )
                            with gr.Row():
                                btn = gr.Button(f"候補 {i}", variant="secondary",
                                                size="sm", scale=2)
                                # 選ばなかったが残したい音を履歴へ（選んだ音は自動で入る）。
                                # IEC で方向を決め切った後、x_T だけ選び直して完結することもある
                                cand_star = gr.Button("★ 残す", variant="secondary",
                                                      size="sm", scale=1)
                        cand_cells.append(cell)
                        cand_audios.append(audio)
                        cand_buttons.append(btn)
                        cand_star_buttons.append(cand_star)

                start_iec_button = gr.Button(
                    "✅ 選んだ候補でIECを開始 →", variant="primary", size="lg")
                gacha_status = gr.Textbox(
                    label="状況", value="「候補を生成」を押してください（プロンプト入力は不要）",
                    interactive=False, lines=3,
                )

            # ============================================================
            # 右パネル: CLAP-IEC（音楽的方向）
            # ============================================================
            with gr.Column(scale=1):
                gr.Markdown("### 🧬 CLAP-IEC — 音楽的方向を進化", elem_classes=["panel-head"])

                # 単軸条件(方法2)用の開始パネル。x_T をランダム固定して直接IEC開始する。
                with gr.Row(visible=is_single) as single_start_row:
                    single_prompt_box = gr.Textbox(
                        label="プロンプト", value=DEFAULT_DEMO_PROMPT,
                        placeholder="例: acoustic guitar, warm and gentle",
                        scale=3,
                    )
                    single_preset_dropdown = gr.Dropdown(
                        choices=DEMO_PROMPT_EXAMPLES, value=DEFAULT_DEMO_PROMPT,
                        label="例から選ぶ", filterable=False,
                        allow_custom_value=False, scale=2,
                    )
                    single_start_button = gr.Button(
                        "▶ 開始", variant="primary", scale=1)

                # 世代構成の既定（外挿導入に合わせて再設計）:
                #   エリート1 + 外挿交叉3（うち round(3×0.7)=2 体に変異）+ 注入2
                # 交叉スロットが外挿で多様性を保つので、注入を1→2に増やしても
                # 到達度は落ちない（代理利用者シミュレーション）。μ も引き上げた。
                with gr.Accordion("⚙️ 進化パラメータ", open=False):
                    with gr.Row():
                        # 第2段階の初期個体群と、毎世代の注入の両方に効く。
                        # 0 だと注入が出発点の複製になり多様性が入らないので下限を設ける
                        alpha_slider = gr.Slider(
                            minimum=0.1, maximum=0.7, value=0.4, step=0.01,
                            label="多様性 α（初期個体群と毎世代の注入）",
                        )
                        elite_slider = gr.Slider(
                            minimum=0, maximum=3, value=1, step=1, label="エリート保存数",
                        )
                    with gr.Row():
                        p_mut_slider = gr.Slider(
                            minimum=0.0, maximum=1.0, value=0.7, step=0.05, label="変異確率 p_mut",
                        )
                        rand_slider = gr.Slider(
                            minimum=0, maximum=3, value=2, step=1, label="ランダム注入数",
                        )
                    with gr.Row():
                        mu_min_slider = gr.Slider(
                            minimum=0.01, maximum=0.30, value=0.15, step=0.01, label="変異 μ 下限",
                        )
                        mu_max_slider = gr.Slider(
                            minimum=0.01, maximum=0.40, value=0.35, step=0.01, label="変異 μ 上限",
                        )
                    weighted_checkbox = gr.Checkbox(
                        value=True, label="加重B-2サンプリング (CLAP高スコアのプロンプトを優先)",
                    )

                # --- 個体グリッド（固定2列） ---
                pop_cells, pop_audios, pop_buttons, pop_caps = [], [], [], []
                pop_star_buttons = []
                with gr.Column(elem_classes=["pop-grid"]):
                    for i in range(POP):
                        with gr.Group(elem_classes=["cell"], visible=False) as cell:
                            audio = gr.Audio(
                                type="filepath", show_label=False,
                                show_download_button=True, show_share_button=False,
                                interactive=False, waveform_options=gr.WaveformOptions(
                                    show_recording_waveform=False),
                            )
                            with gr.Row():
                                btn = gr.Button(f"個体 {i}", variant="secondary",
                                                size="sm", scale=2)
                                # 親に選ぶと履歴に自動で入る。★は選ばなかったが残したい音のため
                                star = gr.Button("★ 残す", variant="secondary",
                                                 size="sm", scale=1)
                            cap = gr.Markdown("", elem_classes=["cell-cap"])
                        pop_cells.append(cell)
                        pop_audios.append(audio)
                        pop_buttons.append(btn)
                        pop_star_buttons.append(star)
                        pop_caps.append(cap)

                with gr.Row():
                    evolve_button = gr.Button("🧬 次世代を生成", variant="primary", scale=2)
                    back_button = gr.Button(
                        "🔄 ガチャに戻る", variant="secondary", scale=1, visible=not is_single)
                    # 区間は左パネルの regen_start/end スライダーを共用する
                    # （スライダーを重複配置すると被験者が混乱するため）
                    # 区間インペイント系（バリエーションガチャと同じ機能群）なので同じフラグで出す。
                    # MusicLDM バックエンドは区間インペイント未対応で、評価対象でもない
                    lock_head_checkbox = gr.Checkbox(
                        label="区間外を固定", value=False, scale=1,
                        visible=(not is_single) and show_variation)
                iec_info = gr.Markdown("")
                iec_status = gr.Textbox(
                    label="IEC状況", value="左でx_Tを選んでIECを開始してください",
                    interactive=False, lines=2,
                )
                convergence = gr.Markdown("")

                gr.Markdown("---")
                with gr.Row():
                    long_dur_slider = gr.Slider(
                        minimum=5, maximum=60, value=20, step=5,
                        label="長尺生成 長さ (秒)", scale=3,
                    )
                    long_gen_button = gr.Button("🎵 長尺生成", variant="secondary", scale=1)
                long_audio_output = gr.Audio(
                    label="長尺出力", type="filepath",
                    show_download_button=True, show_share_button=False,
                    interactive=False,
                )
                long_status = gr.Textbox(
                    label="", value="", interactive=False, lines=1, visible=False,
                )

        # --- 選んだ音の履歴（左右どちらの選択も自動で入る。全幅）---
        history_outputs, make_star, refresh_history = build_history_area(
            interface, finalize=interface.finalize_iec,
            intro="左右で選んだ音はここに自動で残ります。選ばなかったけれど残したい音は"
                  "「★ 残す」で追加できます。最後にこの中から1つを「✅ これに決定」で確定してください。")

        # ================================================================
        # 出力リスト定義
        # ================================================================
        gacha_outputs = (
            cand_cells + cand_audios + cand_buttons
            + [cand_selected_state, gacha_status, seed_box]
        )
        pop_outputs = (
            pop_cells + pop_audios + pop_buttons + pop_caps
            + [pop_selected_state, iec_status, iec_info, convergence]
        )

        # ================================================================
        # 出力ビルダー
        # ================================================================
        def build_gacha_outputs(audio_list, msg, seed):
            n = len(audio_list)
            cells, audios, btns = [], [], []
            for j in range(MAX_CANDIDATES):
                if j < n:
                    cells.append(gr.update(visible=True))
                    audios.append(gr.update(value=audio_list[j]))
                else:
                    cells.append(gr.update(visible=False))
                    audios.append(gr.update(value=None))
                btns.append(gr.update(variant="secondary", value=f"候補 {j}"))
            return cells + audios + btns + [-1, msg, seed]

        def build_pop_outputs(audio_list, info, msg, conv=""):
            n = len(audio_list)
            cells, audios, btns, caps = [], [], [], []
            for j in range(POP):
                if j < n:
                    geno = interface.current_results[j][0]
                    cap_text = IECInterface._get_individual_status(
                        geno, j, interface.show_directions)
                    cells.append(gr.update(visible=True))
                    audios.append(gr.update(value=audio_list[j]))
                    caps.append(gr.update(value=cap_text.replace("\n", "  \n")))
                else:
                    cells.append(gr.update(visible=False))
                    audios.append(gr.update(value=None))
                    caps.append(gr.update(value=""))
                btns.append(gr.update(variant="secondary", value=f"個体 {j}"))
            return cells + audios + btns + caps + [[], msg, info, conv]

        # ================================================================
        # アクション
        # ================================================================
        def do_generate_gacha(prompt, n, seed_str, start_mode):
            # "free" = 初期化フェーズ（候補ごとに異なる c をプールから引く）
            per_candidate_c = (start_mode == "free")
            audio_list, msg, new_seed = interface.run_seed_selection(
                prompt, int(n), seed_str, per_candidate_c=per_candidate_c)
            return build_gacha_outputs(audio_list, msg, new_seed)

        def toggle_start_mode(start_mode):
            """「プロンプトから」を選んだときだけプロンプト入力欄を出す。"""
            return gr.update(visible=(start_mode == "prompt"))

        def do_variation_gacha(cand_sel, n, regen_start_pct, regen_end_pct):
            # インペイントには参照となる既存の候補が必要なので、必ず1つ選ばせる
            if cand_sel is None or cand_sel < 0:
                noop = [gr.update() for _ in range(MAX_CANDIDATES * 3)]
                return noop + [-1, "⚠️ 塗り直したい候補を1つ選択してください", gr.update()]
            audio_list, msg, seed = interface.run_variation_gacha(
                int(cand_sel), int(n),
                float(regen_start_pct) / 100.0, float(regen_end_pct) / 100.0)
            return build_gacha_outputs(audio_list, msg, seed)

        def do_start_iec(cand_sel, alpha, weighted):
            if cand_sel is None or cand_sel < 0:
                noop = [gr.update() for _ in range(POP * 4)]
                return noop + [[], "⚠️ x_T候補を1つ選択してください", gr.update(), gr.update()]
            audio_list, info, msg, _seed = interface.select_seed_winner(
                f"候補 {cand_sel}", alpha, weighted_b2=weighted)
            return build_pop_outputs(audio_list, info, msg, "")

        def do_start_single(prompt, alpha, weighted):
            # 単軸条件(方法2): x_T をランダムに1つ固定(shared)し、conditioning個体群を初期化する。
            # ガチャ(Phase 1)を経由せず、ユーザは意味軸 c のみを進化させる。
            audio_list, info, msg, _seed = interface.initialize_generation(
                prompt=prompt,
                variation_strength=0.0,
                ga_mode="conditioning",
                cond_slerp_alpha=float(alpha),
                cond_x_T_seed_str="",
                x_T_mode="shared",
                weighted_b2=weighted,
            )
            return build_pop_outputs(audio_list, info, msg, "")

        def do_evolve(pop_sel, elite, p_mut, mu_min, mu_max, rand_n, weighted):
            if not pop_sel:
                noop = [gr.update() for _ in range(POP * 4)]
                return noop + [pop_sel, "⚠️ 少なくとも1つの個体を選択してください",
                               gr.update(), gr.update()]
            audio_list, info, msg, conv = interface.evolve_generation(
                pop_sel,
                mutation_rate=0.0, mutation_strength=0.0,
                elite_count=int(elite), fresh_count=0,
                crossover_mode="z0", sdedit_strength=0.0,
                p_mut=float(p_mut), mutation_mu_min=float(mu_min),
                mutation_mu_max=float(mu_max),
                random_sample_count=int(rand_n), random_b1_count=0,
                x_T_mode="shared", weighted_b2=weighted,
            )
            return build_pop_outputs(audio_list, info, msg, conv)

        def do_back_to_gacha(pop_sel, n, lock_region, regen_start_pct, regen_end_pct):
            if not pop_sel or len(pop_sel) != 1:
                noop_cells = [gr.update() for _ in range(MAX_CANDIDATES * 3)]
                return noop_cells + [
                    -1, "⚠️ c*として継承する個体を1つだけ選択してください", gr.update()]
            audio_list, msg, seed = interface.return_to_gacha(
                pop_sel, int(n), lock_region=bool(lock_region),
                regen_start=float(regen_start_pct) / 100.0,
                regen_end=float(regen_end_pct) / 100.0)
            return build_gacha_outputs(audio_list, msg, seed)

        def do_generate_long(pop_sel, dur):
            path, msg = interface.generate_long_audio(pop_sel, float(dur))
            return path, gr.update(value=msg, visible=True)

        # --- 選択トグル（候補: 単一選択） ---
        def make_cand_select(idx):
            def _fn():
                btns = []
                for j in range(MAX_CANDIDATES):
                    if j == idx:
                        btns.append(gr.update(variant="primary", value=f"✓ 候補 {j}"))
                    else:
                        btns.append(gr.update(variant="secondary", value=f"候補 {j}"))
                return btns + [idx]
            return _fn

        for i, btn in enumerate(cand_buttons):
            btn.click(fn=make_cand_select(i), inputs=[],
                      outputs=cand_buttons + [cand_selected_state])

        # --- 選択トグル（個体: 複数選択） ---
        def make_pop_toggle(idx):
            def _fn(selected):
                s = set(selected or [])
                if idx in s:
                    s.discard(idx)
                else:
                    s.add(idx)
                s = sorted(s)
                btns = []
                for j in range(POP):
                    if j in s:
                        btns.append(gr.update(variant="primary", value=f"✓ 個体 {j}"))
                    else:
                        btns.append(gr.update(variant="secondary", value=f"個体 {j}"))
                return btns + [s]
            return _fn

        for i, btn in enumerate(pop_buttons):
            btn.click(fn=make_pop_toggle(i), inputs=[pop_selected_state],
                      outputs=pop_buttons + [pop_selected_state])

        # --- プロンプト例プルダウン → テキストボックス ---
        # プルダウンは「入力補助」であり真の入力源ではない。値を流し込んだあとは
        # テキストボックス側を自由に書き換えられる（生成時に読むのは常に textbox）。
        def apply_preset(choice):
            return gr.update() if not choice else gr.update(value=choice)

        preset_dropdown.change(
            fn=apply_preset, inputs=[preset_dropdown], outputs=[prompt_box])
        single_preset_dropdown.change(
            fn=apply_preset, inputs=[single_preset_dropdown],
            outputs=[single_prompt_box])

        # --- メインアクションの結線 ---
        start_mode_radio.change(
            fn=toggle_start_mode,
            inputs=[start_mode_radio],
            outputs=[prompt_row],
        )
        gacha_button.click(
            fn=do_generate_gacha,
            inputs=[prompt_box, n_slider, seed_box, start_mode_radio],
            outputs=gacha_outputs,
        )
        variation_button.click(
            fn=do_variation_gacha,
            inputs=[cand_selected_state, n_slider, regen_start_num, regen_end_num],
            outputs=gacha_outputs,
        )
        start_iec_button.click(
            fn=do_start_iec,
            inputs=[cand_selected_state, alpha_slider, weighted_checkbox],
            outputs=pop_outputs,
        ).then(fn=refresh_history, inputs=[], outputs=history_outputs)
        single_start_button.click(
            fn=do_start_single,
            inputs=[single_prompt_box, alpha_slider, weighted_checkbox],
            outputs=pop_outputs,
        )
        evolve_button.click(
            fn=do_evolve,
            inputs=[pop_selected_state, elite_slider, p_mut_slider,
                    mu_min_slider, mu_max_slider, rand_slider, weighted_checkbox],
            outputs=pop_outputs,
        ).then(fn=refresh_history, inputs=[], outputs=history_outputs)
        back_button.click(
            fn=do_back_to_gacha,
            inputs=[pop_selected_state, n_slider, lock_head_checkbox,
                    regen_start_num, regen_end_num],
            outputs=gacha_outputs,
        ).then(fn=refresh_history, inputs=[], outputs=history_outputs)
        long_gen_button.click(
            fn=do_generate_long,
            inputs=[pop_selected_state, long_dur_slider],
            outputs=[long_audio_output, long_status],
        )
        for i, star in enumerate(pop_star_buttons):
            star.click(fn=make_star(lambda i=i: interface.make_iec_final_pick(i)),
                       inputs=[], outputs=history_outputs)
        for i, star in enumerate(cand_star_buttons):
            star.click(fn=make_star(lambda i=i: interface.make_gacha_final_pick(i)),
                       inputs=[], outputs=history_outputs)

    return demo


def create_text_baseline_interface(
    model_name: str = "audioldm-m-full",
    population_size: int = 6,
    duration: float = 5.0,
    condition: str = None,
    participant_id: str = None,
    target_prompt_id: str = None,
    task_keyword: str = None,
    order: str = None,
    output_dir: str = "./output/iec_gradio",
    injection_band=None,
    prompt_pool=None,
    pool_embeddings=None,
    pool_embeddings_path=None,
    translate_backend="auto",
    translate_url=None,
    backend="audioldm",
    show_variation: bool = False,
    show_directions: bool = False,
    ddim_steps: int = 50,
    guidance_scale: float = 2.5,
    present_seconds=None,
    method_label: str = None,
) -> gr.Blocks:
    """テキスト手打ちベースライン専用インターフェース（ユーザスタディ 条件B）。

    提案手法と同じ AudioLDM バックエンドで、プロンプト入力 → 生成（毎回新seedで
    population_size 個）→ 試聴 → 書き換え → 再生成 のループを提供する。進化・選択の
    次世代反映は行わない純粋な text-to-audio。ユーザは気に入った候補を最終候補として
    確保し、最後に確定する。
    """
    interface = IECInterface(
        model_name=model_name,
        population_size=population_size,
        duration=duration,
        output_dir=output_dir,
        condition=condition,
        participant_id=participant_id,
        target_prompt_id=target_prompt_id,
        task_keyword=task_keyword,
        order=order,
        injection_band=injection_band,
        prompt_pool=prompt_pool,
        pool_embeddings=pool_embeddings,
        pool_embeddings_path=pool_embeddings_path,
        translate_backend=translate_backend,
        translate_url=translate_url,
        backend=backend,
        show_directions=show_directions,
        ddim_steps=ddim_steps,
        guidance_scale=guidance_scale,
        present_seconds=present_seconds,
    )
    interface.iec_system.ga_mode = "conditioning"
    POP = population_size

    with gr.Blocks(title="AudioLDM Text Baseline", css=CUSTOM_CSS,
                   js=EXCLUSIVE_AUDIO_JS) as demo:
        gr.Markdown(
            f"## ⌨️ AudioLDM（{method_label or '方法2'}）\n"
            "プロンプトを入力して生成 → 気に入った音を「★ 残す」で履歴に残す（いくつでも）。"
            "思う音にならなければ**プロンプトを書き換えて再生成**してください。"
        )
        task_banner(task_keyword)

        with gr.Row():
            prompt_box = gr.Textbox(
                label="プロンプト（日本語で入力できます）", value="",
                placeholder="欲しい音を言葉で表現してください（例: 暖かくてやわらかいピアノ／warm mellow piano）",
                scale=4,
            )
            gen_button = gr.Button("🎲 生成", variant="primary", scale=1)

        # --- 候補グリッド（固定2列） ---
        cells, audios, buttons = [], [], []
        with gr.Column(elem_classes=["pop-grid"]):
            for i in range(POP):
                with gr.Group(elem_classes=["cell"], visible=False) as cell:
                    audio = gr.Audio(
                        type="filepath", show_label=False,
                        show_download_button=True, show_share_button=False,
                        interactive=False, waveform_options=gr.WaveformOptions(
                            show_recording_waveform=False),
                    )
                    btn = gr.Button("★ 残す", variant="secondary", size="sm")
                cells.append(cell)
                audios.append(audio)
                buttons.append(btn)

        status = gr.Textbox(
            label="状況", value="プロンプトを入力して「生成」を押してください",
            interactive=False, lines=2,
        )
        info_md = gr.Markdown("")

        # 提案条件と同じ履歴エリア（公平性）。手打ち条件には「選ぶ」操作が無いので★だけで入る
        history_outputs, make_star, _ = build_history_area(
            interface, finalize=interface.finalize_text_baseline,
            intro="気に入った音は「★ 残す」でここに残せます。"
                  "最後にこの中から1つを「✅ これに決定」で確定してください。")

        gen_outputs = cells + audios + [status, info_md]

        def build_outputs(audio_list, msg, info):
            n = len(audio_list)
            cs, aus = [], []
            for j in range(POP):
                if j < n:
                    cs.append(gr.update(visible=True))
                    aus.append(gr.update(value=audio_list[j]))
                else:
                    cs.append(gr.update(visible=False))
                    aus.append(gr.update(value=None))
            return cs + aus + [msg, info]

        def do_gen(prompt):
            audio_list, info, msg = interface.generate_text_baseline(prompt)
            return build_outputs(audio_list, msg, info)

        gen_button.click(fn=do_gen, inputs=[prompt_box], outputs=gen_outputs)

        for i, btn in enumerate(buttons):
            btn.click(fn=make_star(lambda i=i: interface.make_text_final_pick(i)),
                      inputs=[], outputs=history_outputs)

    return demo


def launch_demo_interface(
    model_name: str = "audioldm-m-full",
    population_size: int = 6,
    duration: float = None,
    share: bool = False,
    server_port: int = 8080,
    mode: str = "two_axis",
    condition: str = None,
    participant_id: str = None,
    target_prompt_id: str = None,
    task_keyword: str = None,
    order: str = None,
    output_dir: str = "./output/iec_gradio",
    injection_band=None,
    prompt_pool=None,
    pool_embeddings=None,
    pool_embeddings_path=None,
    translate_backend="auto",
    translate_url=None,
    backend="audioldm",
    show_variation: bool = False,
    show_directions: bool = False,
    ddim_steps: int = 50,
    guidance_scale: float = 2.5,
    present_seconds=None,
    cond_crossover: str = "extrapolate",
    extrap_alpha_range=(1.1, 1.5),
    anchor_floor=0.45,
    anchor_follow=0.0,
    selection_feedback: bool = True,
    method_label: str = None,
):
    """デモ専用インターフェースを起動する（mode によりUIを切り替える）。"""
    if mode == "text_baseline":
        # 手打ちベースラインは意味方向プールを使わないため injection_band は渡さない
        demo = create_text_baseline_interface(
            model_name=model_name,
            population_size=population_size,
            duration=duration,
            condition=condition,
            participant_id=participant_id,
            target_prompt_id=target_prompt_id,
            task_keyword=task_keyword,
            order=order,
            output_dir=output_dir,
            translate_backend=translate_backend,
            translate_url=translate_url,
            backend=backend,
            ddim_steps=ddim_steps,
            guidance_scale=guidance_scale,
            present_seconds=present_seconds,
            method_label=method_label,
        )
    else:
        demo = create_demo_interface(
            model_name=model_name,
            population_size=population_size,
            duration=duration,
            mode=mode,
            condition=condition,
            participant_id=participant_id,
            target_prompt_id=target_prompt_id,
            task_keyword=task_keyword,
            order=order,
            output_dir=output_dir,
            injection_band=injection_band,
            prompt_pool=prompt_pool,
            pool_embeddings=pool_embeddings,
            pool_embeddings_path=pool_embeddings_path,
            translate_backend=translate_backend,
            translate_url=translate_url,
            backend=backend,
            show_variation=show_variation,
            show_directions=show_directions,
            ddim_steps=ddim_steps,
            guidance_scale=guidance_scale,
            present_seconds=present_seconds,
            cond_crossover=cond_crossover,
            extrap_alpha_range=extrap_alpha_range,
            anchor_floor=anchor_floor,
            anchor_follow=anchor_follow,
            selection_feedback=selection_feedback,
            method_label=method_label,
        )
    demo.launch(share=share, server_port=server_port, server_name="0.0.0.0")


if __name__ == "__main__":
    launch_demo_interface()
