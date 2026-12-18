"""
ユーザスタディ用の画面（2026-11-15）
====================================

デモ画面（iec_demo_gradio.py）はオープンキャンパス用に作ったもので、参加者に見せては
いけない部品（x_T seed 欄・候補数スライダー・進化パラメータ・長尺生成・「プロンプトから」
開始など）や専門用語が残っていた。実験ではこの画面を使う。

方針:
  - 画面の構成はここで一から組む。ボタンを押したときの処理・ログ・P/N の切り替えは
    IECInterface をそのまま呼ぶ（ログの形式は変えない）。
  - P・N・T を同じ見た目にする。P と N は文言まで完全に同じ（違いは参加者に伏せる）。
  - 参加者が変えられる設定は置かない。候補数・進化の設定は起動時に固定し、ログに残す。
  - 状況欄の文はこの画面で作る（IECInterface のメッセージは専門用語を含み、N でも
    「c* を継承」と出るため使わない）。

画面の操作は StudyController にまとめ、Gradio に依存させない。テスト
（scripts/test_study_ui.py）はこれを直接動かして、P と N の表示が同じことを確かめる。
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import gradio as gr

from audioldm.iec_demo_gradio import EXCLUSIVE_AUDIO_JS
from audioldm.iec_gradio import IECInterface
from audioldm.stage_follow import FOLLOW_HEAD

# study_v2（2026-11-21）：右の最初の6個を並べ替える（選んだ音が必ず1番目に来ていた）。
#   決めた後は決め直さない。段階の切り替わりにタブが自分でついていく（stage_follow）
# study_v3（2026-11-21）：T は最初の生成の6個から1つ ★ を付けるまで生成し直せない（T の「最初の音」）。
#   最低時間（min_search_seconds）までは「これに決める」を受け付けない。入力欄の例文をなくす
# study_v4（2026-11-21）：上限（limit_seconds）を過ぎたら、画面の下に帯で知らせる（打ち切りはしない）
# study_v5（2026-11-23）：音を作るボタンは、押した瞬間に「音を作っています」を全面に出す。
#   「これに決める」が受け付けられたら、すぐに「次の画面を準備しています」を出す
#   （押せたのかどうか分からない、という自己試行の指摘）
# study_v6（2026-11-23）：変異を μ 0.15〜0.35 から 0.5〜0.6 に強める。右の1歩が x_T の引き直しより小さく、
#   音として動いていなかった（scripts/diagnose_audio_motion.py）。代理利用者シミュレーションで P − N が広がり
#   （scripts/sim_step_size.py）、MusicLDM の試聴で面影が残ることを確かめた（scripts/listen_mutation_check.py）
# study_v7（2026-11-24）：変異を μ 0.4〜0.5 に下げる。μ が 0.5 を超えると、子は親より無作為な説明文の側に
#   近くなり「選択よりランダムの寄与が大きい」ことになる。上限を 0.5 にしても、シミュレーションの P − N は
#   ほぼ変わらず（+0.025、v6 は +0.028）、変異の1歩が注入（α 0.4）とそろう（scripts/sim_step_size.py の parity）。
#   MusicLDM の試聴で、やりすぎ感が薄れたことを確かめた（listen_mutation_check.py --tag mu04_05）。
#   あわせて、1世代の中で変異・注入が同じ説明文を引かないようにした（iec_pipeline.py、P・N 共通）
# study_v8（2026-11-25）：操作の不親切を直す（P・N・T 共通）。
#   再生：枠のどこを押しても再生・一時停止、数字キー 1〜6 でも鳴る。音量・速度・送り・時刻は出さない
#   （速度を変えて聴かれると判断の条件がそろわない）。聴いた枠に「✓ 聴いた」、鳴っている枠を枠線で示す。
#   選ぶ：左は「この音にする」（1つだけ）、右は「✓ 選んだ／押すと取り消し」。選ぶたびに状況欄で次の操作を示す。
#   配置：説明文は教示に移し、画面は状況欄の1行だけ。「残した音」を右端の列に置き、1画面に収める。
#   使っていない側（左右）を薄くする。「残した音」は押すとその場で鳴る
# study_v9（2026-11-25）：T に「言葉のヒント」を出す（T だけ。P・N は v8 と同じ）。
#   入力欄だけの T は、いまの音楽生成の道具より弱い比較相手になる（道具はスタイルのタグなどを添えている）。
#   MusicCaps のタグを頻度で機械的に取った一覧（scripts/build_text_hints.py → study_text_hints.json）を最初から開いて出し、
#   押すと日本語が入力欄に入る（下に英語のタグを小さく添える）。書き方の例は空欄の型だけ（具体的な文はお題に寄る）
# study_v10（2026-11-27、自己試行の指摘）：P・N・T 共通。
#   再生：別の音を鳴らしたら、止めた音は頭に戻す（「A → B → A」で A が途中から鳴らない。audioldm/exclusive_audio.py）。
#   音量：提示用の音に上限（RMS −12 dBFS・聞こえの大きさ A 特性 −16 dB）を設け、超える音は下げる
#   （audioldm/present_level.py）。事前アンケートの最初に、A 特性 −16 ちょうどの音で音量を合わせてもらう。
#   T のヒントから「歌なし」（instrumental）を外す。プールは歌のない曲だけなので、ほぼ全曲に付いていて手がかりにならない
# study_v11（2026-12-01、ゼミ(10)の指示とパイロット 1 人目の結果）：
#   P・N：右へ進むたびに「次の候補を出す」を続けて MIN_RIGHT_STEPS（2）回押すまで、「← 左に戻る」を押せない。
#   2 回に達した区間が一度もない間は「これに決める」も受け付けない。左の「候補を出す」（やり直し）は止めない。
#   パイロットでは全試行で右を 1 回だけ進めて左に戻るか決めており、個体群で世代を進める部分が測れていなかった。
#   P・N・T：見出しに「試行 k/6」と、3 つの方法が互いに独立していることの一文を出す
#   （パイロットの参加者は、元気の 3 試行が終わるまで一続きの実験だと思っていた）
# study_v12（2026-12-05、パイロット 1 人目の画面の直し）：P・N・T 共通。
#   終え方：「★ 残す」を押すと、その音が「残した音」の一覧で選ばれた状態になる（残す → これに決める の 2 手で終えられる）。
#   一覧の音は、参加者が押したときだけ鳴らす（★ で選ばれた状態になっても鳴らさない。試聴の欄は空にする）。
#   提示用の音に下限（A 特性 −40 dB に満たない音を上げる。audioldm/present_level.py の fit_level）。
#   ページを日本語扱いにする（ブラウザの翻訳の知らせを出さない。audioldm/stage_follow.py）
# study_v13（2026-12-07）：T だけ。ヒントの上の「書き方の例：（ジャンル）の曲。（楽器）が鳴っている。…」を、
#   書き方は自由という一文（HINTS_FREE_NOTE）に替える。ヒントを押すと語が「、」でつながるので、例の文の形と画面自身が
#   食い違い、ヒントだけで書く人が「例を守れていない」と感じうる。PILOT01 の T の入力 9 本はすべて語の並びだった。
#   形（語の並びか文か）で c は 1 語を替えるのと同じくらい動く（cos 平均 0.54）が、どちらがよいかは分からないので、
#   形を勧めない。書く観点は分類の見出し（ジャンル・楽器・テンポ・雰囲気・音の感じ）で足りる
# study_v14（2026-12-08、パイロット 2 人目の振り返り）：
#   P・N：「選ぶ」（左の「この音にする」・右の「選ぶ」）を押した時点で「残した音」に入れ、選択を取り消したら一覧からも
#   外す（左は別の音に選び直したとき）。候補が入れ替わった後は外さない（次の候補のもとにした音・右へ進んだ音）。
#   P・N の「★ 残す」はなくす。PILOT01・02 の P・N で押された ★ 22 回のうち 20 回は、同じ音を「選ぶ」でも選んでおり、
#   ★ だけで残した音が最終音になったことはない。選んだ時点で入るなら、★ は同じことの二度押しになる。
#   T：「★ 残す」はそのまま（T で音を残す操作はこれだけ）。もう一度押すと取り消し、一覧からも外す（P・N の選択と同じ扱い）。
#   T の「最初の音」は、最初の生成の 6 個から無作為に 1 つ（参加者に ★ を求めない）。最初の 1 つを残すまで生成し直せない
#   手順は、T だけにある不自然な手間だった。参加者が選んだ音ではなくなるので、最初の音と最終音の聴き比べでは T の伸びが
#   大きめに出うる（提案手法に不利な向き）。
#   P・N・T 共通：状況欄は、入力が足りない・まだ使えないときだけ赤く目立たせる。使えないボタンはグレーにし、押されたら
#   状況欄に理由を出す（本当に押せなくすると、押したことも理由も伝わらない）。見出しの横に経過時間（カウントアップ）。
#   波形を押すと、その位置から鳴る（study_v8 の「枠のどこを押しても再生」は、波形の上だけ外す）
#   （12-09 自己試行、参加者に出す前なので版は据え置き）P・N：右で続けて押した回数が下限に届いたその回に、
#   「← 左に戻る」（初回は「これに決める」も）が使えるようになったことを状況欄に添える。届いた後は毎回は言わない
# study_v15（2026-12-10、本人の自己試行の指摘）：P・N 共通。「← 左に戻る」で右の候補を消さない。
#   v14 までは戻ると右を片づけたので、戻った先の左の 6 個に気に入る音がないと、その曲調を保ったまま出し直す手段が
#   なかった（「候補を出す」は最初からのやり直し）。戻る操作が実質 1 回きりの賭けになっていた。
#   v15 では、戻った後も右の候補と選択が残り、(1) 左で選んで右へ進む（従来どおり）、(2) 左で選ばずに右で続ける
#   （次の候補を出す。戻る直前の右の状態から。IECInterface.resume_stage2）、(3) もう一度戻って左を出し直す、ができる。
#   右で続けて押した回数は、戻っても数え直さない（右へ進んだときだけ数え直す。下限の規則は v11 と同じ）。
#   使っている側は画面が印で伝える（phase_html。右に候補があっても、左に戻ったら左を明るくする）
#   あわせて、見出しとボタンの言葉を、生成モデルの何を固定し何を変えるかで言う（c を「条件」、x_T を「初期値」と呼ぶ）。
#   「① 出発点を選ぶ」→「① 音を1つ選ぶ」、「この音で右へ →」→「この音で探す →」、
#   「② 選んで次へ」→「② 初期値はそのまま、条件を変えて探す」、「← 左に戻る」→「← 初期値を引き直す」。
#   v14 までの手引きは「左に戻る」を「曲調は近いまま、音色や響きが変わる」と聞こえ方で説明していた。x_T を変えても
#   曲調は動き、N では戻った先の左が出発点の条件で出るので、この説明は P と N の両方では成り立たなかった。
#   どの条件で初期値を引き直すかは言わない（P は右で選んだ音の条件、N は出発点の条件）。
#   「乱数」は使わない（x_T のシードとも、右の変異・交叉・注入が使う乱数とも読める）。「出発点」は画面では使わない
#   （「初期値」と同じく「はじまり」を指し、探索のはじまりと 1 つの音の生成のはじまりの違いが伝わらない）
UI_VERSION = "study_v15"
TEXT_HINTS_PATH = Path(__file__).with_name("study_text_hints.json")

# 右で続けて「次の候補を出す」を押す回数の下限（P・N 共通。2026-12-01 ゼミ(10)の指示）
MIN_RIGHT_STEPS = 2
# 見出しの下に出す一文（試行の番号を渡したときだけ。P・N・T 共通）
TRIAL_NOTE = "3つの方法は、それぞれ別のやり方です。前の試行で出した音や残した音は、ここには引き継がれません。"

# 第2段階の設定（参加者には見せない。μ はデモ画面の既定値とは違う）
#   エリート1 + 外挿交叉3（うち2体に変異）+ 注入2、注入の α 0.4。変異は μ 0.4〜0.5（2026-11-24、study_v7）
STUDY_EVOLVE = {
    "alpha": 0.4,
    "elite": 1,
    "p_mut": 0.7,
    "mu_min": 0.4,
    "mu_max": 0.5,
    "inject": 2,
    "weighted": True,
}


def _noop_progress(*_args, **_kwargs) -> None:
    """IECInterface の進捗表示（「CLAP embedding で…」など専門用語を含む）を出さない。"""


# ======================================================================
# 画面の文言（P と N で共通。条件で変えてはいけない）
# ======================================================================
# 画面の説明文は教示（local/ユーザスタディ_教示_草案.md §3）で読み上げ、画面には「今やること」の1行だけを出す
#
# 見出しとボタンの言葉（study_v15）。c を「条件」、x_T を「初期値」と呼び、何を固定して何を変えるかで言う。
# 3 つのボタンが出す 6 個は、P でも N でも次のとおり（どの条件・初期値かは言わない。N では選択が返らないため）。
#   候補を出す        ：条件も初期値も、それぞれ違う
#   次の候補を出す    ：初期値は同じで、条件がそれぞれ違う
#   ← 初期値を引き直す：条件は同じで、初期値がそれぞれ違う
# 状況欄の文（MSG）はボタンの名前を「」で引く。名前を変えたら MSG も直す（test_study_ui [14] が突き合わせる）
LEFT_TITLE = "① 音を1つ選ぶ"
RIGHT_TITLE = "② 初期値はそのまま、条件を変えて探す"
GEN_LABEL = "候補を出す"
START_LABEL = "この音で探す →"
NEXT_LABEL = "次の候補を出す"
BACK_LABEL = "← 初期値を引き直す"

MSG = {
    "left_ready": "「候補を出す」を押してください。",
    "left_shown": "左に候補を{n}個出しました。聴いて、気に入った音を1つ選び、「この音で探す」を押してください。"
                  "気に入る音がなければ、「候補を出す」でもう一度出し直せます。",
    "left_need_one": "左で音を1つ選んでから押してください。",
    "left_none": "先に「候補を出す」を押してください。",
    # 右で探している間に左の音を選ぼうとした（左の候補は薄く残っているが、そこから右へは進み直せない）
    "left_not_now": "いまは右で探しています。左からやり直すときは、左の「候補を出す」を押してください。",
    "right_shown": "右に{n}個出しました。気に入った音を選んで（いくつでも）、「次の候補を出す」を押してください。",
    # 右で続けて押す回数の下限に届くまで、右に出すたびに後ろへ足す
    "right_steps_left": "あと{k}回押すと、「← 初期値を引き直す」が使えるようになります。",
    "right_steps_left_first": "あと{k}回押すと、「← 初期値を引き直す」と「これに決める」が使えるようになります。",
    # 下限に届いたその回だけ添える（12-09。届いたことに気づけるように）
    "right_steps_done": "「← 初期値を引き直す」が使えるようになりました。",
    "right_steps_done_first": "「← 初期値を引き直す」と「これに決める」が使えるようになりました。",
    "back_too_early": "初期値を引き直すには、右で「次の候補を出す」をあと{k}回押してください。",
    "decide_before_steps": "まだ決められません。右で「次の候補を出す」を続けて{m}回押すまで探してください。",
    "right_need_some": "右で気に入った音を1つ以上選んでから押してください。",
    # 「← 初期値を引き直す」は、右で選んでいる音が 1 つのときだけ（0 個・2 個以上のとき）
    "right_need_one": "「← 初期値を引き直す」は、右で音を1つだけ選んでいるときに使えます。",
    "right_none": "先に左で音を選び、「この音で探す」を押してください。",
    # study_v15：右の候補は残る。右で続ける・左を出し直す、もできることを添える。
    # どの条件で引き直したかは言わない（P は右で選んだ音の条件、N は出発点の条件）
    "back_shown": "左に、初期値を引き直した候補を{n}個出しました。気に入った音を1つ選び、「この音で探す」を押してください。"
                  "右の候補も残っています。右で続けることも、もう一度「← 初期値を引き直す」を押して左を出し直すこともできます。",
    # 選ぶたびに出す（次に何を押せばよいか・取り消し方）。選んだ音は、その時点で「残した音」に入る（study_v14）
    "left_picked": "左の {no} を選びました（「残した音」に入りました）。よければ「この音で探す」を押してください。"
                   "ほかの音を押すと選び直せます。",
    "right_picked": "右の {nos} を選んでいます（選んだ音は「残した音」に入ります。もう一度押すと取り消せます）。"
                    "「次の候補を出す」で次へ進みます。",
    "right_picked_none": "右で選んでいる音はありません。気に入った音を選んで「次の候補を出す」を押してください。",
    "restart_ask": "「候補を出す」を押すと、右の候補が消えて最初からやり直しになります。"
                   "左の下の確認から、どちらかを選んでください。",
    "restart_cancel": "やり直さずに、右の候補を残しました。このまま続けられます。",
    "text_ready": "欲しい音を日本語で書いて「生成」を押してください。",
    "text_need_prompt": "欲しい音を書いてから「生成」を押してください。",
    "text_shown": "{n}個の音を出しました。気に入った音は「★ 残す」で「残した音」に入れられます。",
    "time_up": "時間になりました。「残した音」の中から1つ選んで、「これに決める」を押してください。",
    "decide_too_early": "まだ決められません。あと{rest}ほど探してください（時間になると決められるようになります）。",
    "star_added": "★ {label} を残しました。「残した音」で、この音が選ばれています（もう一度押すと取り消せます）。",
    "star_removed": "{label} を「残した音」から外しました。",
    "star_none": "残せる音がありません。",
    "decide_need": "「残した音」から1つ選んでから押してください。",
    "decided": "{label} に決めました。そのままお待ちください。",
    "already_decided": "もう決めてあります。そのままお待ちください。",
    "error": "うまく生成できませんでした。実験者に声をかけてください。",
    "busy": "音を作っています。少しお待ちください。",
    "busy_decide": "受け付けています。",
}

class Err(str):
    """状況欄に赤く目立たせて出す文（入力が足りない・まだ使えない・生成の失敗。study_v14）。

    ふつうの str として比べられる（テストは文の中身で確かめる）。目立たせるかどうかだけを、型で画面に伝える。"""


def _err(key: str, **kw) -> Err:
    return Err(MSG[key].format(**kw) if kw else MSG[key])


HISTORY_MARK = {"selected": "", "returned": "", "star": "★"}

# 候補の枠の「選ぶ」ボタン（左は1つだけ、右はいくつでも。見た目の言葉で区別する）
LEFT_PICK, LEFT_PICKED = "この音にする", "✓ この音にした"
RIGHT_PICK, RIGHT_PICKED = "選ぶ", "✓ 選んだ\n押すと取り消し"
# T の「★ 残す」（study_v14 から、もう一度押すと取り消し。右の「選ぶ」と同じ見せ方）
STAR, STARRED = "★ 残す", "★ 残した\n押すと取り消し"
HEARD_MARK = "✓ 聴いた"
# 使えないボタンに付ける印（グレーにする。押せはするが、押すと状況欄に理由が赤く出る）
BTN_OFF = "btn-off"


def cell_no_text(i: int, heard: bool = False) -> str:
    """枠の番号（聴いた枠には印を付ける）。"""
    return f"{i + 1}　{HEARD_MARK}" if heard else f"{i + 1}"


# ---- T の「言葉のヒント」（study_v9） ----
HINTS_TITLE = "言葉のヒント（押すと入力欄に入ります）"
HINTS_FREE_NOTE = "書き方は自由です。ヒントを使わなくても、語を並べるだけでも、文で書いてもかまいません。"   # study_v13
HINT_SEPARATORS = ("、", "。", ",", ".", " ", "　", "\n")


def load_text_hints(path: Path = TEXT_HINTS_PATH) -> Dict:
    """一覧を読む（scripts/build_text_hints.py が書き出したもの）。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def hint_label(item: Dict) -> str:
    """ボタンの文字。1行目が日本語（入力欄に入る語）、2行目が英語のタグ（CSS で小さく出す）。"""
    return f"{item['ja']}\n{item['en']}"


def insert_hint(current: Optional[str], word: str) -> str:
    """入力欄の最後に語を足す。前が区切りで終わっていなければ「、」でつなぐ。"""
    cur = current or ""
    if not cur.strip():
        return word
    return cur + word if cur.endswith(HINT_SEPARATORS) else cur + "、" + word


# やり直しの確認（右へ進んだ後に「候補を出す」を押したとき）。
# ボタンの名前だけで、どちらが消すほうか分かるようにする
CONFIRM_TEXT = ("**右の候補を消して、最初からやり直しますか？**  \n"
                "左に関係のない新しい候補が出ます。右の候補は消えます（残した音は消えません）。")
CONFIRM_NO = "やり直さずに右を続ける"
CONFIRM_YES = "右を消して最初からやり直す"


def _failed(message: str) -> bool:
    return message.startswith("エラー") or message.startswith("⚠️")


class StudyController:
    """実験用画面の操作（Gradio に依存しない）。

    状態は phase（いま使っている側）で持つ。左で候補を出し直す（やり直し）と、右の候補は片づける。
    study_v15 から、右から左へ戻っても右の候補は残す（phase は "left"）。左で選んで右へ進めば右は
    入れ替わり、左で選ばずに右を続ける（次の候補を出す）か、もう一度戻る（左の出し直し）こともできる。
    右を続けた後（phase "right"）は、残っている左の候補からは右へ進めない（どの出発点から生まれた
    音か分かりにくくなるため。左からやり直すときは「候補を出す」）。
    """

    def __init__(self, interface: IECInterface, n_candidates: int, min_search_seconds: float = 0.0,
                 limit_seconds: float = 0.0, min_right_steps: int = MIN_RIGHT_STEPS):
        self.itf = interface
        self.n_candidates = int(n_candidates)
        # 右で続けて「次の候補を出す」を押す回数の下限。右へ進むたびに数え直す。
        # 下限に届くまで「← 初期値を引き直す」を押せない。届いた区間が一度もない間は決められない（P・N）
        self.min_right_steps = max(0, int(min_right_steps))
        self.run_steps = 0
        self.steps_reached = self.min_right_steps == 0
        # 最低時間：最初の操作（候補を出す・生成）からこの秒数までは決められない。3方法で同じ
        self.min_search_seconds = float(min_search_seconds or 0.0)
        # 上限：最初の操作からこの秒数を過ぎたら、画面の下に知らせを出す（打ち切りはしない）
        self.limit_seconds = float(limit_seconds or 0.0)
        self.time_up_logged = False
        self.started_at: Optional[datetime] = None
        # T の「最初の音」：最初の生成の6個から無作為に1つ（P・N の「左で最初に選んだ音」に当たる）。
        # study_v3〜v13 は参加者に ★ を付けてもらっていた。v14 から参加者には求めない
        self.text_first_pick: Optional[Dict] = None
        self._rng = random.Random()
        # 「残した音」に入れた音のうち、まだ取り消せるもの：(側, 枠) → 履歴の key。
        # 候補が入れ替わったら（次の候補・右へ・初期値の引き直し・出し直し・T の生成）空にする（_commit）
        self.pending: Dict[Tuple[str, int], str] = {}
        self.left_pick: Optional[int] = None      # 左でいま選んでいる枠
        # 「残した音」の一覧で選ばれている音（画面の一覧と同じ値。「これに決める」を使えるかの判定に使う）
        self.list_choice: Optional[str] = None
        # 直前の「選ぶ」・★ で一覧に入れた（または既にあった）音。一覧でこれを選んだ状態にする（study_v12 の 2 手の終え方）
        self.last_keep_choice: Optional[str] = None
        self.phase: Optional[str] = None   # None / "left" / "right"
        self.left_paths: List[str] = []
        self.right_paths: List[str] = []
        self.text_paths: List[str] = []
        self.translation_note = ""
        # 今の出発点から右へ進んだか。進んだ後の「候補を出す」は最初からのやり直しになるので、
        # 画面で一度確かめる（うっかり押して探索を失うのを防ぐ）。「← 初期値を引き直す」では切れない
        self.line_started = False
        self.decided = False
        # 右の最初の6個を並べ替える。並べ替えないと、左で選んだ音が必ず1番目に来て、
        # 「1番目＝さっきの音」と覚えられてしまう（2026-11-18 自己試行で判明。P・N とも）
        system = getattr(interface, "iec_system", None)
        if system is not None:
            system.shuffle_initial = True
        meta = getattr(interface, "session_meta", None)
        if isinstance(meta, dict):
            meta["ui"] = UI_VERSION
            meta["n_candidates_left"] = self.n_candidates
            meta["study_evolve"] = dict(STUDY_EVOLVE)
            meta["play_logged"] = True   # 再生をログに残す版（集計で「記録なし」と 0 を分ける）
            meta["shuffle_initial"] = system is not None
            meta["min_search_seconds"] = self.min_search_seconds
            meta["limit_seconds"] = self.limit_seconds
            meta["min_right_steps"] = self.min_right_steps

    # ---------------- 左：音を1つ選ぶ（LEFT_TITLE） ----------------
    def generate_left(self) -> str:
        self._mark_start()
        paths, msg, _seed = self.itf.run_seed_selection(
            "", self.n_candidates, "", per_candidate_c=True, progress=_noop_progress)
        if _failed(msg) or not paths:
            return _err("error")
        self._commit()
        self.left_paths, self.right_paths, self.phase = list(paths), [], "left"
        self.line_started = False
        self.run_steps = 0
        return MSG["left_shown"].format(n=len(paths))

    def pick_left(self, index: Optional[int]) -> str:
        """左の「この音にする」。選んだ時点で「残した音」に入れる。別の音に選び直したら、前の音は外す（study_v14）。"""
        if self.phase != "left" or not self.left_paths:
            return _err("left_not_now") if self.phase == "right" else _err("left_none")
        if index is None or not (0 <= index < len(self.left_paths)):
            return _err("left_need_one")
        if self.left_pick is not None and self.left_pick != index:
            self._unkeep("left", self.left_pick, "repick")
        self.left_pick = index
        self._keep("left", index)
        return MSG["left_picked"].format(no=index + 1)

    def needs_restart_confirm(self) -> bool:
        """「候補を出す」を押したとき、確かめてから出すか（右へ進んだ後なら確かめる）。"""
        return self.line_started

    def log_restart_confirm(self, answer: str) -> None:
        """やり直しの確認を残す。answer: "shown"（確認を出した）/ "yes"（やり直した）/ "no"（やめた）。
        "no" はうっかり押した回数の目安になる。"""
        self.itf._log({"timestamp": datetime.now().isoformat(), "action": "restart_confirm",
                       "answer": answer, "phase": self.phase})

    def start_right(self, cand_index: int) -> str:
        if self.phase != "left" or not self.left_paths:
            return _err("left_not_now") if self.phase == "right" else _err("left_none")
        if cand_index is None or not (0 <= cand_index < len(self.left_paths)):
            return _err("left_need_one")
        paths, _info, msg, _seed = self.itf.select_seed_winner(
            f"候補 {cand_index}", STUDY_EVOLVE["alpha"],
            weighted_b2=STUDY_EVOLVE["weighted"], progress=_noop_progress)
        if _failed(msg) or not paths:
            return _err("error")
        self._commit()
        self.right_paths, self.phase = list(paths), "right"
        self.line_started = True
        self.run_steps = 0
        return self._right_msg(len(paths))

    # ---------------- 右：初期値はそのまま、条件を変えて探す（RIGHT_TITLE） ----------------
    def toggle_right(self, index: int, selected: Optional[List[int]]) -> Tuple[List[int], str]:
        """右の「選ぶ」（押すたびに選ぶ・取り消す）。選んだ時点で「残した音」に入れ、取り消したら外す（study_v14）。
        返り値：選んでいる枠（並べた後）と状況欄の文。"""
        s = set(selected or [])
        # 左に戻った後も、右の候補が残っていれば選べる（study_v15）
        if not (0 <= index < len(self.right_paths)):
            return sorted(s), _err("right_none")
        if index in s:
            s.discard(index)
            self._unkeep("right", index, "unpick")
        else:
            s.add(index)
            self._keep("right", index)
        nos = sorted(s)
        if not nos:
            return nos, MSG["right_picked_none"]
        return nos, MSG["right_picked"].format(nos="・".join(str(j + 1) for j in nos))

    def next_right(self, selected: List[int]) -> str:
        if not self.right_paths:
            return _err("right_none")
        if not selected:
            return _err("right_need_some")
        if self.phase == "left":
            # 左に戻った後、左で選ばずに右を続ける（study_v15）。戻る前の右の状態に戻してから次を作る
            self.itf.resume_stage2()
        paths, _info, msg, _conv = self.itf.evolve_generation(
            sorted(selected), 0.0, 0.0, STUDY_EVOLVE["elite"],
            fresh_count=0, crossover_mode="z0", sdedit_strength=0.0,
            p_mut=STUDY_EVOLVE["p_mut"], mutation_mu_min=STUDY_EVOLVE["mu_min"],
            mutation_mu_max=STUDY_EVOLVE["mu_max"],
            random_sample_count=STUDY_EVOLVE["inject"], random_b1_count=0,
            x_T_mode="shared", weighted_b2=STUDY_EVOLVE["weighted"],
            progress=_noop_progress)
        if _failed(msg) or not paths:
            return _err("error")
        self._commit()
        self.right_paths, self.phase = list(paths), "right"
        first = not self.steps_reached
        self.run_steps += 1
        if self.run_steps >= self.min_right_steps:
            self.steps_reached = True
        return self._right_msg(len(paths), just_reached=self.run_steps == self.min_right_steps, first=first)

    def steps_to_go(self) -> int:
        """右であと何回「次の候補を出す」を押せば、左に戻れるか（0 なら戻れる）。"""
        return max(0, self.min_right_steps - self.run_steps)

    def can_back_left(self) -> bool:
        """「← 初期値を引き直す」を押せるか（右に候補があり、続けて押した回数が下限に届いている）。
        左に戻った後も押せる（左の出し直し。study_v15）。戻っても回数は数え直さない（右へ進んだときだけ）。"""
        return bool(self.right_paths) and self.steps_to_go() == 0

    def _right_msg(self, n: int, just_reached: bool = False, first: bool = False) -> str:
        msg = MSG["right_shown"].format(n=n)
        k = self.steps_to_go()
        if k > 0:
            key = "right_steps_left" if self.steps_reached else "right_steps_left_first"
            msg += MSG[key].format(k=k)
        elif just_reached:
            msg += MSG["right_steps_done_first" if first else "right_steps_done"]
        return msg

    def back_left(self, selected: List[int]) -> str:
        """「← 初期値を引き直す」（左に戻る）。右の候補は残す（study_v15。v14 までは片づけていたので、戻った先の左に
        気に入る音がないと、同じ条件のまま初期値を引き直す手段がなかった）。左に戻った後にもう一度押すと、
        同じように左を出し直す（戻る前の右の状態から。IECInterface.return_to_gacha）。"""
        if not self.right_paths:
            return _err("right_none")
        if self.steps_to_go() > 0:
            # 画面ではボタンをグレーにしてあり、押されたらここで断って理由を出す（届いた回数をログに残す）
            self.itf._log({"timestamp": datetime.now().isoformat(), "action": "back_left_too_early",
                           "run_steps": self.run_steps, "min_right_steps": self.min_right_steps})
            return _err("back_too_early", k=self.steps_to_go())
        if not selected or len(selected) != 1:
            return _err("right_need_one")
        paths, msg, _seed = self.itf.return_to_gacha(
            list(selected), self.n_candidates, lock_region=False, progress=_noop_progress)
        if _failed(msg) or not paths:
            return _err("error")
        self._commit()
        self.left_paths, self.phase = list(paths), "left"
        return MSG["back_shown"].format(n=len(paths))

    # ---------------- T：書いて生成 ----------------
    def generate_text(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            return _err("text_need_prompt")
        self._mark_start()
        paths, _info, msg = self.itf.generate_text_baseline(prompt, progress=_noop_progress)
        if _failed(msg) or not paths:
            return _err("error")
        self._commit()
        self.text_paths = list(paths)
        if self.text_first_pick is None:
            self._draw_text_first()
        entry = next((e for e in reversed(self.itf.interaction_log)
                      if e.get("action") == "text_baseline_generate"), {})
        lines = []
        if entry.get("translated"):
            lines.append(f"生成に使った英文：{entry.get('prompt_en', '')}")
            if entry.get("back_translation_ja"):
                lines.append(f"英文を日本語に戻すと：{entry['back_translation_ja']}")
            lines.append("意図と違っていたら、書き換えて生成し直してください。")
        self.translation_note = "  \n".join(lines)
        return MSG["text_shown"].format(n=len(paths))

    def _draw_text_first(self) -> None:
        """T の「最初の音」を、最初の生成の6個から無作為に1つ決めて残す（study_v14）。

        参加者には見せず、「残した音」にも入れない。最初の音と最終音の聴き比べ（アンケート）と集計が
        text_first_pick を読む。P・N の最初の音は参加者が選んだ音なので、T だけ無作為になる。
        参加者が選ぶより「最初の音」が平均的に近くなりにくく、T の伸びは大きめに出うる（提案手法に不利な向き）。"""
        index = self._rng.randrange(len(self.text_paths))
        pick = self.itf.make_text_final_pick(index)
        if pick is None:
            return
        self.text_first_pick = pick
        label = self.history_label({**pick, "no": "", "reason": ""}).lstrip("# ").strip()
        self.itf._log({"timestamp": datetime.now().isoformat(), "action": "text_first_pick", "how": "random",
                       "round": getattr(self.itf, "_text_baseline_round", None), "index": index,
                       "audio_path": pick.get("path"), "label": label})

    def log_hint(self, category: str, item: Dict, before: str, after: str) -> None:
        """言葉のヒントを押したことを残す（どの語を使ったか・入力欄がどう変わったか）。"""
        self.itf._log({"timestamp": datetime.now().isoformat(), "action": "hint_click",
                       "category": category, "ja": item["ja"], "en": item["en"],
                       "prompt_before": before, "prompt_after": after,
                       "round": getattr(self.itf, "_text_baseline_round", None)})

    # ---------------- 残した音（履歴） ----------------
    @staticmethod
    def history_label(item: Dict) -> str:
        """履歴の表示名。先頭の「#番号」で IECInterface.history_item が引けるようにする。"""
        no, idx = item.get("no"), (item.get("index") or 0) + 1
        src = item.get("source")
        if src == "gacha":
            where = f"左 {item.get('gacha_round', 1)}回目の{idx}"
        elif src == "iec":
            where = f"右 {(item.get('generation') or 0) + 1}回目の{idx}"
        else:
            where = f"生成 {item.get('round', 1)}回目の{idx}"
        text = f"#{no} {where}"
        mark = HISTORY_MARK.get(item.get("reason", ""), "")
        if mark:
            text += f" {mark}"
        if item.get("prompt"):
            text += f"「{item['prompt']}」"
        return text

    def history_choices(self) -> List[str]:
        return [self.history_label(h)
                for h in reversed(getattr(self.itf, "selection_history", []) or [])]

    def history_path(self, choice: Optional[str]) -> Optional[str]:
        item = self.itf.history_item(choice)
        return item["path"] if item else None

    _PICKERS = {"left": "make_gacha_final_pick", "right": "make_iec_final_pick", "text": "make_text_final_pick"}

    def _keep(self, side: str, index: int) -> Optional[Dict]:
        """候補を「残した音」に入れる（P・N の「選ぶ」、T の ★）。新しく入れたときだけ、取り消せるように控える。
        同じ音が既に一覧にあれば（P の右に残る前の回の音など）足さず、それを選んだ状態にする。"""
        pick = getattr(self.itf, self._PICKERS[side])(index)
        self.last_keep_choice = None
        if pick is None:
            return None
        if self.itf.add_to_history(pick, "star" if side == "text" else "selected"):
            self.pending[(side, index)] = pick["key"]
        item = next((h for h in getattr(self.itf, "selection_history", []) or []
                     if h.get("key") == pick.get("key")), None)
        self.last_keep_choice = self.history_label(item) if item else None
        return pick

    def _unkeep(self, side: str, index: int, cause: str) -> bool:
        """選択・★ の取り消し。その操作で一覧に入れた音なら外す（前から一覧にあった音は外さない）。"""
        self.last_keep_choice = None
        key = self.pending.pop((side, index), None)
        return key is not None and self.itf.remove_from_history(key, cause) is not None

    def _commit(self) -> None:
        """候補が入れ替わった。それまでに一覧へ入れた音は、もう取り消しでは外さない。"""
        self.pending.clear()
        self.left_pick = None
        self.last_keep_choice = None

    def star(self, index: int) -> str:
        """T の「★ 残す」。押すたびに残す・取り消す（取り消すと一覧からも外す。study_v14）。"""
        if not (0 <= index < len(self.text_paths)):
            self.last_keep_choice = None
            return _err("star_none")
        pick = self.itf.make_text_final_pick(index)
        if pick is None:
            self.last_keep_choice = None
            return _err("star_none")
        label = self.history_label({**pick, "no": "", "reason": ""}).lstrip("# ").strip()
        if ("text", index) in self.pending:
            self._unkeep("text", index, "unstar")
            return MSG["star_removed"].format(label=label)
        self._keep("text", index)
        return MSG["star_added"].format(label=label)

    def starred(self) -> List[int]:
        """T で、いま ★ が付いている枠（いま出ている候補のうち、取り消せるもの）。"""
        return sorted(i for side, i in self.pending if side == "text")

    def list_value(self) -> Optional[str]:
        """一覧で選んだ状態にする音。直前に入れた音があればそれ、なければ今の選択（外された音なら空）。"""
        choices = self.history_choices()
        if self.last_keep_choice is not None and self.last_keep_choice in choices:
            self.list_choice = self.last_keep_choice
        elif self.list_choice not in choices:
            self.list_choice = None
        return self.list_choice

    # ---------------- ボタンが使えるか（使えないものはグレーにする。押されたら理由を出す） ----------------
    def start_ready(self) -> bool:
        return self.phase == "left" and self.left_pick is not None

    def next_ready(self, selected: Optional[List[int]]) -> bool:
        return bool(self.right_paths) and bool(selected)

    def back_ready(self, selected: Optional[List[int]]) -> bool:
        return self.can_back_left() and len(selected or []) == 1

    def decide_ready(self, text_mode: bool) -> bool:
        return (not self.decided and self.itf.history_item(self.list_choice) is not None
                and self.remaining_seconds() <= 0 and (text_mode or self.steps_reached))

    # ---------------- 最低時間 ----------------
    def _mark_start(self) -> None:
        if self.started_at is None:
            self.started_at = datetime.now()

    def time_up(self) -> bool:
        """上限を過ぎていて、まだ決めていないか。初めて過ぎたときにログに残す。"""
        if self.limit_seconds <= 0 or self.started_at is None or self.decided:
            return False
        if (datetime.now() - self.started_at).total_seconds() < self.limit_seconds:
            return False
        if not self.time_up_logged:
            self.time_up_logged = True
            self.itf._log({"timestamp": datetime.now().isoformat(), "action": "time_up_shown",
                           "limit_seconds": self.limit_seconds})
        return True

    def remaining_seconds(self) -> float:
        """最低時間まであと何秒か（0 なら決められる）。まだ何も操作していなければ最低時間そのもの。"""
        if self.min_search_seconds <= 0:
            return 0.0
        if self.started_at is None:
            return self.min_search_seconds
        return max(0.0, self.min_search_seconds - (datetime.now() - self.started_at).total_seconds())

    # ---------------- 再生の記録 ----------------
    def log_play(self, side: str, index: Optional[int] = None, event: str = "play",
                 choice: Optional[str] = None) -> None:
        """音の再生をログに残す（画面には何も返さない）。

        side: "left" / "right" / "text"（候補）/ "history"（残した音の試聴）
        event: "play"（再生開始。一時停止からの再開も1回と数える）/
               "pause"（一時停止。別の音を再生して止まった場合を含む）/ "stop"（最後まで再生）
               最後まで再生したときは pause と stop が続けて届く（Gradio 4.44 の挙動）。
               聴いた長さは play から次の pause までで測る。
        どの提示の音かを後で照合できるよう、ファイルと提示の番号（左は gacha_round、
        右は generation、T は round）を残す。
        """
        entry: Dict = {"timestamp": datetime.now().isoformat(), "action": "play",
                       "event": event, "side": side, "phase": self.phase}
        if side == "history":
            item = self.itf.history_item(choice)
            if item is None:
                return
            entry.update(history_no=item.get("no"), audio_path=item.get("path"),
                         source=item.get("source"))
        else:
            paths = {"left": self.left_paths, "right": self.right_paths,
                     "text": self.text_paths}.get(side, [])
            if index is None or not (0 <= index < len(paths)):
                return
            entry.update(index=index, audio_path=paths[index])
            if side == "left":
                entry["gacha_round"] = getattr(self.itf, "_gacha_round", None)
            elif side == "right":
                pop = getattr(getattr(self.itf, "iec_system", None), "population", None)
                entry["generation"] = getattr(pop, "generation_number", None)
            else:
                entry["round"] = getattr(self.itf, "_text_baseline_round", None)
        self.itf._log(entry)   # 条件・参加者 ID は保存時に付く

    def decide(self, choice: Optional[str], text_mode: bool) -> str:
        """最終音を決める。決めた後に押し直しても決め直さない（試行スクリプトは最初の決定で次へ進む）。"""
        if self.decided:
            return MSG["already_decided"]
        item = self.itf.history_item(choice)
        if item is None:
            return _err("decide_need")
        if not text_mode and not self.steps_reached:
            self.itf._log({"timestamp": datetime.now().isoformat(), "action": "decide_before_steps",
                           "run_steps": self.run_steps, "min_right_steps": self.min_right_steps})
            return _err("decide_before_steps", m=self.min_right_steps)
        rest = self.remaining_seconds()
        if rest > 0:
            self.itf._log({"timestamp": datetime.now().isoformat(), "action": "decide_too_early",
                           "remaining_seconds": round(rest, 1)})
            m, sec = divmod(int(rest + 0.999), 60)
            return _err("decide_too_early", rest=(f"{m}分" if m else "") + (f"{sec}秒" if sec or not m else ""))
        self.decided = True
        size = len(getattr(self.itf, "selection_history", []) or [])
        if text_mode:
            self.itf.finalize_text_baseline(item, size)
        else:
            self.itf.finalize_iec(item, size)
        label = self.history_label(item).split(" ", 1)[-1]
        return MSG["decided"].format(label=label)


# ======================================================================
# 見た目
# ======================================================================
STUDY_CSS = """
:root, .gradio-container {
    --study-accent: #2f6db5;
    font-family: "Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans JP",
                 "Yu Gothic", "Meiryo", sans-serif !important;
}
.gradio-container { max-width: 1560px !important; margin: 0 auto !important; }
footer { display: none !important; }
.study-head h2 { margin: 0 0 2px 0 !important; font-size: 20px !important; }
.study-intro { color: var(--body-text-color-subdued); font-size: 14px; }
.task-banner {
    border-left: 5px solid var(--study-accent); border-radius: 4px;
    padding: 6px 14px !important; margin: 6px 0 !important;
    background: var(--background-fill-secondary);
}
.task-banner h3 { margin: 0 !important; font-size: 20px !important; }
.trial-note { color: var(--body-text-color-subdued); font-size: 13px; margin: 0 0 4px 2px !important; }
.panel {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 8px !important; padding: 10px !important;
}
.panel-title h3 { margin: 0 0 4px 0 !important; font-size: 16px !important; }
.panel-help { font-size: 13px; color: var(--body-text-color-subdued); margin-bottom: 6px; }
.grid2, .grid3 { display: grid !important; gap: 8px !important; }
.grid2 { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
.grid3 { grid-template-columns: repeat(3, minmax(0, 1fr)) !important; }
@media (max-width: 760px) { .grid3 { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; } }
.cell {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 6px !important; padding: 4px !important; min-width: 0 !important;
}
.cell-no p { margin: 0 0 0 4px !important; font-size: 13px; font-weight: 600; }
.cell button { min-height: 30px !important; font-size: 13px !important; }
.status-line {
    border-radius: 6px; padding: 8px 12px !important; margin: 6px 0 !important;
    background: var(--background-fill-secondary); font-size: 14px;
}
.status-line p { margin: 0 !important; }
/* 入力が足りない・まだ使えないときだけ赤く目立たせる（study_v14）。同じ文が続いても気づけるよう、
   出すたびに flash-a と flash-b を入れ替えて、枠の光り方を最初からやり直す */
.status-line.status-error {
    background: #fdecea !important; border: 2px solid #c0392b !important; color: #7a1a10 !important;
    font-weight: 600;
}
.status-line.status-error p { color: #7a1a10 !important; }
@keyframes study-flash-a { from { box-shadow: 0 0 0 6px rgba(192, 57, 43, .45); } to { box-shadow: 0 0 0 0 rgba(192, 57, 43, 0); } }
@keyframes study-flash-b { from { box-shadow: 0 0 0 6px rgba(192, 57, 43, .45); } to { box-shadow: 0 0 0 0 rgba(192, 57, 43, 0); } }
.status-error.flash-a { animation: study-flash-a .9s ease-out; }
.status-error.flash-b { animation: study-flash-b .9s ease-out; }
/* 使えないボタン（study_v14）：グレーにする。押せはするが、押すと状況欄に理由が赤く出る */
button.btn-off, button.btn-off:hover {
    opacity: .45 !important; filter: grayscale(100%) !important; box-shadow: none !important;
    cursor: not-allowed !important;
}
/* 経過時間（study_v14）：見出しの右。上限を過ぎたら色を変える（打ち切りはしない） */
.head-row { align-items: stretch !important; gap: 8px !important; }
.clock-box { flex: 0 0 auto !important; min-width: 150px !important; }
.study-clock {
    height: 100%; display: flex; align-items: center; justify-content: center;
    border-radius: 4px; padding: 6px 14px; margin: 6px 0;
    background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary);
    font-size: 18px; font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap;
}
.study-clock.over { background: #fff4d6; border-color: #e0a100; color: #3a2a00; }
.history-list { max-height: 360px; overflow-y: auto !important; }
.confirm-box {
    border: 2px solid #c0392b !important; border-radius: 6px !important;
    padding: 8px 10px !important; margin: 6px 0 !important;
}
.confirm-text p { margin: 0 0 6px 0 !important; font-size: 14px; }
.reset-btn {
    background: #fff !important; color: #c0392b !important;
    border: 1px solid #c0392b !important; font-weight: 600 !important;
}
.translation p { font-size: 13px; margin: 0 !important; }
/* 上限の知らせ：画面の下に固定した帯（どこまでスクロールしていても見える。操作は止めない） */
.gradio-container { padding-bottom: 72px !important; }
.block.time-up {
    position: fixed !important; left: 0; right: 0; bottom: 0; z-index: 1000;
    margin: 0 !important; padding: 12px 20px !important; text-align: center;
    background: #fff4d6; border-top: 3px solid #e0a100; color: #3a2a00;
}
.time-up p { margin: 0 !important; font-size: 17px; font-weight: 600; }

/* ---- 候補の枠（study_v8） ---- */
/* 音の部品は「波形」と「再生ボタン」だけ。音量・速度・送り・時刻は出さない（速度を変えて聴かれると条件がそろわない） */
.cell .control-wrapper, .cell .rewind, .cell .skip, .cell .timestamps, .cell .settings-wrapper,
.history-audio .control-wrapper, .history-audio .rewind, .history-audio .skip { display: none !important; }
.cell .controls, .history-audio .controls { justify-content: center !important; margin: 0 !important; }
.cell .play-pause-wrapper { margin: 0 auto !important; }
.cell .play-pause-button { transform: scale(1.25); }
/* 波形を押すと、その位置から鳴る（study_v14。v8〜v13 は波形を押せなくして枠全体で再生にしていた）。
   位置合わせは波形の部品（wavesurfer）が行い、止まっていれば PLAY_HEAD が再生を押す */
.cell .waveform-container, .history-audio .waveform-container { cursor: pointer; }
.cell .component-wrapper { padding: 2px 6px !important; }
.cell .block { padding: 0 !important; }
.cell { cursor: pointer; transition: box-shadow .15s, border-color .15s; }
.cell[data-playing="1"] { border: 2px solid var(--study-accent) !important; box-shadow: 0 0 0 3px rgba(47, 109, 181, .25); }
.cell-no p { color: var(--body-text-color); }
.cell button { white-space: pre-line !important; line-height: 1.15 !important; padding: 2px 4px !important; }
.grid3x { display: grid !important; gap: 6px !important; grid-template-columns: repeat(3, minmax(0, 1fr)) !important; }
/* 使っていない側（左右）を薄くする。押せなくはしない（やり直しは左の「候補を出す」から） */
.panel-left, .panel-right { transition: opacity .2s; }
/* いま使っている側の印（study_v15）。見せない */
.phase-mark { display: none !important; }
body[data-study-active="right"] .panel-left, body[data-study-active="left"] .panel-right { opacity: .45; }
body[data-study-active="right"] .panel-left:hover, body[data-study-active="left"] .panel-right:hover { opacity: .8; }
.history-col { border: 1px solid var(--border-color-primary) !important; border-radius: 8px !important; padding: 10px !important; }
.history-col .history-list { max-height: 280px; }
.gradio-container > .main > .wrap > .contain > .column { gap: 8px !important; }
.status-line { padding: 6px 12px !important; margin: 0 !important; }

/* ---- T の言葉のヒント（study_v9）：1行目が日本語、2行目が英語のタグ（小さく） ---- */
.hints-col { border-left: 1px solid var(--border-color-primary); padding-left: 10px !important; gap: 2px !important; }
.hints-title p { margin: 0 !important; font-size: 14px; font-weight: 600; }
.hints-template p { margin: 0 0 4px 0 !important; font-size: 13px; color: var(--body-text-color-subdued); }
.hint-cat p { margin: 4px 0 0 0 !important; font-size: 12px; font-weight: 600; color: var(--body-text-color-subdued); }
.hint-row { flex-wrap: wrap !important; gap: 4px !important; }
.hint-row > * { flex: 0 0 auto !important; min-width: 0 !important; }
/* ::first-line は flex の箱には効かないので、ボタンを inline-block にする */
button.hint-btn {
    display: inline-block !important; text-align: center !important;
    white-space: pre-line !important; line-height: 1.12 !important; padding: 2px 7px !important;
    font-size: 10px !important; font-weight: 400 !important; min-width: 0 !important; width: auto !important;
    color: var(--body-text-color-subdued) !important;
}
button.hint-btn::first-line { font-size: 13px; color: var(--body-text-color); }
"""

# 再生の操作（study_v8）：枠のどこを押しても再生・一時停止、数字キー 1〜6 でも鳴らす。
# 鳴っている枠に印を付け、いま操作している側（左右）を body に書く（CSS が使っていない側を薄くする）。
# 再生ボタンの状態は aria-label で読む（Gradio 4.44 は日本語の訳がなく、日本語のブラウザでも "Play"/"Pause"）
PLAY_HEAD = """
<script>
(() => {
  if (window.__studyPlayBound) return;
  window.__studyPlayBound = true;
  const shown = (el) => !!(el && el.offsetParent);
  const playBtn = (cell) => cell.querySelector('.play-pause-button');
  const isPlaying = (b) => {
    const lab = (b && b.getAttribute('aria-label')) || '';
    return /pause/i.test(lab) || lab === '暂停' || lab === 'Пауза';
  };
  const activeSide = () => document.body.dataset.studyActive || 'left';
  document.addEventListener('click', (ev) => {
    const t = ev.target;
    if (!t || !t.closest) return;
    // 波形の上：押した位置から鳴らす（study_v14）。位置は波形の部品が先に合わせているので、
    // 止まっていれば再生ボタンを押すだけ。鳴っている最中なら、そのまま押した位置から続く
    const wave = t.closest('.waveform-container');
    if (wave) {
      const box = wave.closest('.cell, .history-audio');
      const b = box && box.querySelector('.play-pause-button');
      if (b) setTimeout(() => { if (!isPlaying(b)) b.click(); }, 0);
      return;
    }
    // 枠の波形以外のどこを押しても再生・一時停止（ボタンの上は、そのボタン自身の動き）
    const cell = t.closest('.cell');
    if (!cell || t.closest('button')) return;
    const b = playBtn(cell);
    if (b) b.click();
  });
  // 経過時間（study_v14）：画面から届いた経過秒（data-elapsed）を起点に、ブラウザの時計で数え上げる。
  // 起点はブラウザで受け取った時刻にするので、サーバーとブラウザの時計がずれていてもよい
  const fmtClock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
  setInterval(() => {
    document.querySelectorAll('.study-clock').forEach((el) => {
      const e = el.dataset.elapsed;
      if (e === undefined || e === '') return;
      if (el.dataset.base === undefined) el.dataset.base = String(performance.now() - parseFloat(e) * 1000);
      const s = Math.max(0, (performance.now() - parseFloat(el.dataset.base)) / 1000);
      const txt = `経過時間 ${fmtClock(s)}`;
      if (el.textContent !== txt) el.textContent = txt;
      const lim = parseFloat(el.dataset.limit || '0');
      el.classList.toggle('over', lim > 0 && s >= lim);
    });
  }, 250);
  // 数字キー：いま操作している側の n 番目の枠を鳴らす（文字を打っている間は使わない）
  document.addEventListener('keydown', (ev) => {
    if (ev.ctrlKey || ev.metaKey || ev.altKey || ev.isComposing) return;
    const t = ev.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    const n = parseInt(ev.key, 10);
    if (!(n >= 1 && n <= 9)) return;
    const scope = document.querySelector('.panel-main') || document.querySelector('.panel-' + activeSide()) || document;
    const cell = [...scope.querySelectorAll('.cell')].filter(shown)[n - 1];
    const b = cell && playBtn(cell);
    if (b) { ev.preventDefault(); b.click(); }
  });
  setInterval(() => {
    document.querySelectorAll('.cell').forEach((c) => {
      const on = shown(c) && isPlaying(playBtn(c));
      if ((c.dataset.playing === '1') !== on) c.dataset.playing = on ? '1' : '';
    });
    // いま使っている側は画面が印（.study-phase）で伝える（study_v15：左に戻っても右の候補が残るため）。
    // 確認（やり直すか）が出ている間は左。印がなければ、右に候補が出ていれば右
    const right = [...document.querySelectorAll('.panel-right .cell')].some(shown);
    const confirm = [...document.querySelectorAll('.confirm-box')].some(shown);
    const mark = document.querySelector('.study-phase');
    const phase = mark ? mark.dataset.phase : '';
    const act = confirm ? 'left' : (phase === 'left' || phase === 'right') ? phase : (right ? 'right' : 'left');
    if (document.body.dataset.studyActive !== act) document.body.dataset.studyActive = act;
  }, 200);
})();
</script>
"""

# 押した瞬間に出す「作っています」（全面。二度押しも防ぐ）。
# サーバーの返事を待たずにブラウザだけで出し、処理が終わったら消す。
# 万一消す合図が届かなくても、2 分で自分で消える
BUSY_HEAD = """
<style>
#study-busy {
  position: fixed; inset: 0; z-index: 9000; display: none;
  align-items: center; justify-content: center;
  background: rgba(255, 255, 255, 0.55); cursor: wait;
}
#study-busy span {
  padding: 18px 28px; border-radius: 10px; font-size: 20px; font-weight: 600;
  background: #fff; color: #222; border: 2px solid #2f6db5;
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.15);
  font-family: "Hiragino Sans", "Noto Sans JP", "Yu Gothic", "Meiryo", sans-serif;
}
@media (prefers-color-scheme: dark) {
  #study-busy { background: rgba(0, 0, 0, 0.45); }
  #study-busy span { background: #1e1e1e; color: #eee; }
}
</style>
<script>
(() => {
  let timer = null;
  const box = () => {
    let el = document.getElementById("study-busy");
    if (!el && document.body) {
      el = document.createElement("div");
      el.id = "study-busy";
      el.appendChild(document.createElement("span"));
      document.body.appendChild(el);
    }
    return el;
  };
  window.studyBusy = (msg) => {
    const el = box();
    if (!el) return;
    el.firstChild.textContent = msg;
    el.style.display = "flex";
    clearTimeout(timer);
    timer = setTimeout(() => { el.style.display = "none"; }, 120000);
  };
  window.studyIdle = () => {
    const el = document.getElementById("study-busy");
    if (el) el.style.display = "none";
    clearTimeout(timer);
  };
})();
</script>
"""


def _busy_click(trigger, fn, inputs, outputs, msg: str = MSG["busy"]):
    """押した瞬間に「作っています」を出し、処理が終わったら消す。
    trigger は btn.click や textbox.submit（イベントを登録する関数）。"""
    # js は本来の処理の前にブラウザで動き、入力をそのまま返す（Gradio 4.44 では、ブラウザだけの
    # イベント（fn=None）の後ろに .then でつないだ処理は呼ばれないので、この形にする）
    show = (f"(...args) => {{ window.studyBusy({json.dumps(msg, ensure_ascii=False)}); "
            f"return args.length === 1 ? args[0] : args; }}")
    return (trigger(fn, inputs=inputs, outputs=outputs, js=show)
            .then(None, None, None, js="() => window.studyIdle()", queue=False, show_progress="hidden"))


def _wire_decide(ctrl: "StudyController", decide_btn, history_radio, status, text_mode: bool) -> None:
    """「これに決める」。受け付けられたら、サーバーが止まるのを待たずに「次の画面を準備しています」を出す。
    断られたとき（まだ早い・選んでいない）は出さない。"""
    flag = gr.Textbox(value="", visible=False)

    def _fn(choice):
        msg = ctrl.decide(choice, text_mode=text_mode)
        return _status(msg), ("1" if ctrl.decided else "")

    # ブラウザだけの処理の後ろにさらにつなぐと呼ばれないので、消すのと次の画面の知らせを1つにまとめる
    show = (f"(c) => {{ window.studyBusy({json.dumps(MSG['busy_decide'], ensure_ascii=False)}); return c; }}")
    decide_btn.click(_fn, inputs=[history_radio], outputs=[status, flag], js=show).then(
        None, [flag], None, queue=False, show_progress="hidden",
        js="(f) => { window.studyIdle(); if (f === '1' && window.stageFollowWait) window.stageFollowWait(); }")


STUDY_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.gray,
    radius_size=gr.themes.sizes.radius_sm,
)


def _audio() -> gr.Audio:
    return gr.Audio(
        type="filepath", show_label=False, interactive=False,
        show_download_button=False, show_share_button=False,
        waveform_options=gr.WaveformOptions(show_recording_waveform=False),
    )


def clock_html(ctrl: "StudyController") -> str:
    """経過時間の欄（study_v14）。最初の操作（候補を出す・生成）から数える。ブラウザが 1 秒ごとに数え上げる
    （PLAY_HEAD）。3 つの方法で同じものを出す（手法と関係のない部品なので、条件でそろえる）。"""
    limit = f"{ctrl.limit_seconds:g}" if ctrl.limit_seconds > 0 else "0"
    if ctrl.started_at is None:
        return f'<div class="study-clock" data-elapsed="" data-limit="{limit}">経過時間 0:00</div>'
    s = max(0.0, (datetime.now() - ctrl.started_at).total_seconds())
    return (f'<div class="study-clock" data-elapsed="{s:.1f}" data-limit="{limit}">'
            f'経過時間 {int(s) // 60}:{int(s) % 60:02d}</div>')


def phase_html(ctrl: "StudyController") -> str:
    """いま使っている側（左・右）の印（study_v15）。画面には出さない。

    v14 までは、右に候補が出ていれば右を使っているとブラウザが判断していた。v15 から左に戻っても
    右の候補が残るので、どちらを使っているかを画面から伝える。"""
    return f'<div class="study-phase" data-phase="{ctrl.phase or "left"}"></div>'


def _header(ctrl: "StudyController", method_label: Optional[str], task_keyword: Optional[str],
            trial_label: Optional[str] = None) -> gr.HTML:
    """見出しとお題を1行に（縦を詰めて1画面に収める）。右に経過時間。使い方の説明は教示で読み上げる。

    trial_label（例「試行 1/6」）を渡すと見出しの先頭に出し、その下に、方法どうしが
    独立していることの一文を添える（練習では渡さない）。返り値は経過時間の欄（操作のたびに描き直す）。"""
    head = method_label or "音をさがす"
    if trial_label:
        head = f"{trial_label}　{head}"
    if task_keyword:
        head += f"　　お題：「{task_keyword}」"
    with gr.Row(equal_height=True, elem_classes=["head-row"]):
        gr.Markdown(f"### {head}", elem_classes=["task-banner"])
        clock = gr.HTML(clock_html(ctrl), elem_classes=["clock-box"])
    if trial_label:
        gr.Markdown(TRIAL_NOTE, elem_classes=["trial-note"])
    return clock


def _btn(ready: bool):
    """使えるボタンはふつうに、使えないボタンはグレーに（押すと状況欄に理由が出る）。"""
    return gr.update(elem_classes=[] if ready else [BTN_OFF])


def _history_area():
    """右端の列。一覧で押した音はその場で鳴る（選んでから再生、の2手間をなくす）。"""
    with gr.Column(scale=2, min_width=240, elem_classes=["history-col"]):
        gr.Markdown("### 残した音", elem_classes=["panel-title"])
        radio = gr.Radio(choices=[], label="新しい順（押すと鳴ります）", elem_classes=["history-list"])
        preview = gr.Audio(label="いま選んでいる音", type="filepath", interactive=False, autoplay=True,
                           show_download_button=False, show_share_button=False,
                           elem_classes=["history-audio"])
        decide_btn = gr.Button("これに決める", variant="primary", elem_classes=[BTN_OFF])
    return radio, preview, decide_btn


_FLASH = {"n": 0}


def _status(text: str):
    """状況欄。入力が足りない・まだ使えないとき（Err）だけ赤く目立たせる（study_v14）。"""
    if isinstance(text, Err):
        _FLASH["n"] += 1
        return gr.update(value=text, elem_classes=["status-line", "status-error",
                                                   "flash-a" if _FLASH["n"] % 2 else "flash-b"])
    return gr.update(value=text, elem_classes=["status-line"])


def _list_outputs(ctrl: "StudyController"):
    """「選ぶ」・★ の後の一覧と試聴の欄。入れた音を一覧で選んだ状態にし、試聴の欄は空にする（ここでは鳴らさない）。
    取り消して外れた音が選ばれていたら、選択を外す。"""
    before = ctrl.list_choice
    value = ctrl.list_value()
    return (gr.update(choices=ctrl.history_choices(), value=value),
            gr.update(value=None) if value != before else gr.update())


def _wire_history_preview(ctrl: "StudyController", history_radio, preview, decide_btn, text_mode: bool) -> None:
    """一覧で押した音を試聴の欄で鳴らす。参加者が押したとき（input）だけで、「選ぶ」・★ で選ばれた状態に
    なったとき（プログラムからの変更）は鳴らさない（study_v12）。「これに決める」が使えるかも描き直す。"""
    def _fn(c):
        ctrl.list_choice = c
        return gr.update(value=ctrl.history_path(c)), _btn(ctrl.decide_ready(text_mode))

    history_radio.input(_fn, inputs=[history_radio], outputs=[preview, decide_btn])


def _ticker(ctrl: "StudyController", decide_btn, text_mode: bool) -> None:
    """時間で変わる表示を確かめる（2 秒ごと）。上限を過ぎたら画面の下に帯で知らせ、最低時間を過ぎたら
    「これに決める」のグレーを外す。上限も最低時間も決めていなければ何も置かない（練習）。"""
    if ctrl.limit_seconds <= 0 and ctrl.min_search_seconds <= 0:
        return
    outputs = [decide_btn]
    banner = None
    if ctrl.limit_seconds > 0:
        banner = gr.Markdown(MSG["time_up"], visible=False, elem_classes=["time-up"])
        outputs.append(banner)
    shown = {"up": False, "ready": None}

    def check():
        ready = ctrl.decide_ready(text_mode)
        out = [gr.update() if ready == shown["ready"] else _btn(ready)]
        shown["ready"] = ready
        if banner is not None:
            now = ctrl.time_up()
            out.append(gr.update() if now == shown["up"] else gr.update(visible=now))
            shown["up"] = now
        return out

    gr.Timer(2).tick(check, inputs=None, outputs=outputs, show_progress="hidden")


PLAY_EVENTS = ("play", "pause", "stop")


def _wire_play(ctrl: StudyController, audio: gr.Audio, side: str, index: Optional[int] = None,
               choice_input=None, mark=None) -> None:
    """再生・一時停止・最後まで再生をログに残す。

    mark（枠の番号の Markdown）を渡すと、再生を始めたときに「✓ 聴いた」を付ける。
    候補が入れ替わると、描画し直すときに番号だけに戻す。
    queue=False：生成中でも待たされずにその場で記録する（生成の列に並ばない）。
    """
    for ev in PLAY_EVENTS:
        if choice_input is None:
            if mark is not None and ev == "play":
                def fn(e=ev):
                    ctrl.log_play(side, index, e)
                    return gr.update(value=cell_no_text(index, heard=True))
                outputs = [mark]
            else:
                fn = (lambda e=ev: ctrl.log_play(side, index, e))
                outputs = None
            inputs = []
        else:
            fn = (lambda c, e=ev: ctrl.log_play(side, None, e, choice=c))
            inputs, outputs = [choice_input], None
        getattr(audio, ev)(fn, inputs=inputs, outputs=outputs, queue=False,
                           show_progress="hidden")


# ======================================================================
# P・N（左右2段の画面）
# ======================================================================
def build_two_axis_blocks(ctrl: StudyController, population_size: int,
                          method_label: Optional[str], task_keyword: Optional[str],
                          trial_label: Optional[str] = None) -> gr.Blocks:
    K, POP = ctrl.n_candidates, population_size

    with gr.Blocks(title="音をさがす", css=STUDY_CSS, theme=STUDY_THEME,
                   js=EXCLUSIVE_AUDIO_JS, head=FOLLOW_HEAD + BUSY_HEAD + PLAY_HEAD) as demo:
        clock = _header(ctrl, method_label, task_keyword, trial_label)
        status = gr.Markdown(MSG["left_ready"], elem_classes=["status-line"])
        left_sel = gr.State(-1)
        right_sel = gr.State([])

        # 枠：番号・音・「選ぶ」の 1 つ（study_v14 で P・N の「★ 残す」をなくした。選んだ時点で残した音に入る）
        def _cells(n, pick_label):
            cells, audios, btns, nos = [], [], [], []
            with gr.Column(elem_classes=["grid3x"]):
                for i in range(n):
                    with gr.Group(elem_classes=["cell"], visible=False) as cell:
                        no = gr.Markdown(cell_no_text(i), elem_classes=["cell-no"])
                        a = _audio()
                        b = gr.Button(pick_label, size="sm")
                    cells.append(cell); audios.append(a); btns.append(b); nos.append(no)
            return cells, audios, btns, nos

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=420, elem_classes=["panel", "panel-left"]):
                gr.Markdown(f"### {LEFT_TITLE}", elem_classes=["panel-title"])
                gen_btn = gr.Button(GEN_LABEL, variant="primary")
                # 右へ進んだ後に押したときだけ出す確認（うっかり押して探索を失わないように）
                with gr.Group(visible=False, elem_classes=["confirm-box"]) as confirm_box:
                    gr.Markdown(CONFIRM_TEXT, elem_classes=["confirm-text"])
                    with gr.Row():
                        no_btn = gr.Button(CONFIRM_NO, variant="primary", size="sm")
                        yes_btn = gr.Button(CONFIRM_YES, size="sm", elem_classes=["reset-btn"])
                l_cells, l_audios, l_btns, l_nos = _cells(K, LEFT_PICK)
                start_btn = gr.Button(START_LABEL, variant="primary", elem_classes=[BTN_OFF])

            with gr.Column(scale=5, min_width=420, elem_classes=["panel", "panel-right"]):
                gr.Markdown(f"### {RIGHT_TITLE}", elem_classes=["panel-title"])
                r_cells, r_audios, r_btns, r_nos = _cells(POP, RIGHT_PICK)
                with gr.Row():
                    next_btn = gr.Button(NEXT_LABEL, variant="primary", scale=2, elem_classes=[BTN_OFF])
                    # 使えない間（右で 2 回進める前・右で選んでいる音が 1 つでないとき）はグレー。
                    # 押されたら状況欄に理由を出す（study_v11〜v13 は押せなくしていた）
                    back_btn = gr.Button(BACK_LABEL, scale=1, elem_classes=[BTN_OFF])

            history_radio, preview, decide_btn = _history_area()
        _ticker(ctrl, decide_btn, text_mode=False)

        # ---------- 描画 ----------
        shown_paths = {"left": [], "right": []}   # 前に描いた候補（入れ替わった側だけ「聴いた」を外す）

        def _grid(side, paths, n, pick_label, usable, picked=(), picked_label=None):
            """候補の枠を描き直す。候補が変わっていない側は、音と「聴いた」をそのまま残す
            （左に戻っても右は残る。study_v15）。picked の枠は「選んだ」の見た目にする。"""
            changed = list(paths) != shown_paths[side]
            shown_paths[side] = list(paths)
            cells, audios, btns, nos = [], [], [], []
            for j in range(n):
                show = j < len(paths)
                cells.append(gr.update(visible=show))
                audios.append(gr.update(value=paths[j] if show else None) if changed else gr.update())
                on = j in picked
                btns.append(gr.update(value=picked_label if on else pick_label,
                                      variant="primary" if on else "secondary",
                                      elem_classes=[] if usable else [BTN_OFF]))
                nos.append(gr.update(value=cell_no_text(j)) if changed else gr.update())
            return cells, audios, btns, nos

        # 操作のたびに描き直すボタン（使えるか）と、経過時間・一覧
        BTNS = [start_btn, next_btn, back_btn, decide_btn]
        # いま使っている側の印（見えない。PLAY_HEAD が読んで、使っていない側を薄くし、数字キーの側を決める）
        phase_mark = gr.HTML(phase_html(ctrl), elem_classes=["phase-mark"])
        ALL = (l_cells + l_audios + l_btns + l_nos + r_cells + r_audios + r_btns + r_nos
               + BTNS + [left_sel, right_sel, status, history_radio, preview, confirm_box, clock, phase_mark])

        def buttons(sel=None):
            return [_btn(ctrl.start_ready()), _btn(ctrl.next_ready(sel)), _btn(ctrl.back_ready(sel)),
                    _btn(ctrl.decide_ready(text_mode=False))]

        def render(msg, ask=False, rsel=()):
            """rsel：右の候補が残るとき（左に戻ったとき）に、選んだままにしておく右の枠。"""
            rsel = sorted(j for j in rsel if 0 <= j < len(ctrl.right_paths))
            lc, la, lb, ln = _grid("left", ctrl.left_paths, K, LEFT_PICK, ctrl.phase == "left")
            rc, ra, rb, rn = _grid("right", ctrl.right_paths, POP, RIGHT_PICK, bool(ctrl.right_paths),
                                   picked=rsel, picked_label=RIGHT_PICKED)
            hist, prev = _list_outputs(ctrl)
            return (lc + la + lb + ln + rc + ra + rb + rn + buttons(rsel)
                    + [-1, rsel, _status(msg), hist, prev, gr.update(visible=ask), clock_html(ctrl),
                       phase_html(ctrl)])

        def keep(msg, ask=False):
            """入力が足りないとき：候補と選択はそのまま、文だけ出す（確認は閉じる）。"""
            n = len(ALL) - 6
            return [gr.update()] * n + [_status(msg), gr.update(), gr.update(), gr.update(visible=ask),
                                        gr.update(), gr.update()]

        def act(fn, needs_change, keep_right_sel=False):
            """keep_right_sel：右の候補が変わらなければ、右の選択をそのまま残す（「← 初期値を引き直す」。study_v15）。"""
            def _run(*args):
                before = (ctrl.phase, tuple(ctrl.left_paths), tuple(ctrl.right_paths))
                msg = fn(*args)
                after = (ctrl.phase, tuple(ctrl.left_paths), tuple(ctrl.right_paths))
                if needs_change and before == after:
                    return keep(msg)
                rsel = (args[0] or []) if keep_right_sel and before[2] == after[2] else ()
                return render(msg, rsel=rsel)
            return _run

        def on_gen():
            if ctrl.needs_restart_confirm():
                ctrl.log_restart_confirm("shown")
                return keep(MSG["restart_ask"], ask=True)
            return render(ctrl.generate_left())

        def on_yes():
            if not ctrl.needs_restart_confirm():      # 二度押しなど：確認を閉じるだけ
                return keep(MSG["left_shown"].format(n=len(ctrl.left_paths)))
            ctrl.log_restart_confirm("yes")
            return render(ctrl.generate_left())

        def on_no():
            ctrl.log_restart_confirm("no")
            return keep(MSG["restart_cancel"])

        _busy_click(gen_btn.click, on_gen, [], ALL)
        _busy_click(yes_btn.click, on_yes, [], ALL)
        no_btn.click(on_no, inputs=[], outputs=ALL)
        _busy_click(start_btn.click,
                    act(lambda s: ctrl.start_right(s if s is not None and s >= 0 else None), True),
                    [left_sel], ALL)
        _busy_click(next_btn.click, act(lambda s: ctrl.next_right(s or []), True), [right_sel], ALL)
        _busy_click(back_btn.click, act(lambda s: ctrl.back_left(s or []), True, keep_right_sel=True),
                    [right_sel], ALL)

        # ---------- 選ぶ（左は1つ、右はいくつでも）。選んだ時点で「残した音」に入る（study_v14） ----------
        # 選ぶたびに、次に押すものを状況欄に出し、一覧でその音を選んだ状態にする。ボタンが使えるかも描き直す
        PICK_OUT = [status, history_radio, preview] + BTNS

        def pick_left(idx):
            def _fn(cur):
                msg = ctrl.pick_left(idx)
                if isinstance(msg, Err):
                    return [gr.update()] * K + [cur, _status(msg), gr.update(), gr.update()] + buttons()
                hist, prev = _list_outputs(ctrl)
                return ([gr.update(value=LEFT_PICKED if j == idx else LEFT_PICK,
                                   variant="primary" if j == idx else "secondary") for j in range(K)]
                        + [idx, _status(msg), hist, prev] + buttons())
            return _fn

        def toggle_right(idx):
            def _fn(sel):
                nos, msg = ctrl.toggle_right(idx, sel)
                if isinstance(msg, Err):
                    return [gr.update()] * POP + [sel, _status(msg), gr.update(), gr.update()] + buttons(sel)
                hist, prev = _list_outputs(ctrl)
                return ([gr.update(value=RIGHT_PICKED if j in nos else RIGHT_PICK,
                                   variant="primary" if j in nos else "secondary") for j in range(POP)]
                        + [nos, _status(msg), hist, prev] + buttons(nos))
            return _fn

        for i, b in enumerate(l_btns):
            b.click(pick_left(i), inputs=[left_sel], outputs=l_btns + [left_sel] + PICK_OUT)
        for i, b in enumerate(r_btns):
            b.click(toggle_right(i), inputs=[right_sel], outputs=r_btns + [right_sel] + PICK_OUT)

        # ---------- 決める ----------
        _wire_history_preview(ctrl, history_radio, preview, decide_btn, text_mode=False)
        _wire_decide(ctrl, decide_btn, history_radio, status, text_mode=False)

        # ---------- 再生の記録（再生を始めた枠に「聴いた」を付ける） ----------
        for i, a in enumerate(l_audios):
            _wire_play(ctrl, a, "left", i, mark=l_nos[i])
        for i, a in enumerate(r_audios):
            _wire_play(ctrl, a, "right", i, mark=r_nos[i])
        _wire_play(ctrl, preview, "history", choice_input=history_radio)
    return demo


# ======================================================================
# T（書いて生成する画面）
# ======================================================================
def build_text_blocks(ctrl: StudyController, population_size: int,
                      method_label: Optional[str], task_keyword: Optional[str],
                      trial_label: Optional[str] = None) -> gr.Blocks:
    POP = population_size
    hints = load_text_hints()
    meta = getattr(ctrl.itf, "session_meta", None)
    if isinstance(meta, dict):
        meta["text_hints"] = hints.get("version")   # どの一覧を出したか（集計で版を分ける）
    with gr.Blocks(title="音をさがす", css=STUDY_CSS, theme=STUDY_THEME,
                   js=EXCLUSIVE_AUDIO_JS, head=FOLLOW_HEAD + BUSY_HEAD + PLAY_HEAD) as demo:
        clock = _header(ctrl, method_label, task_keyword, trial_label)
        status = gr.Markdown(MSG["text_ready"], elem_classes=["status-line"])

        with gr.Row(equal_height=False):
            with gr.Column(scale=10, min_width=420, elem_classes=["panel", "panel-main"]):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=340):
                        with gr.Row(equal_height=False):
                            prompt_box = gr.Textbox(
                                label="欲しい音（日本語で書けます）", value="", scale=4,
                                placeholder="ここに書いてください")
                            # 入力欄が空の間はグレー（押すと状況欄に理由が出る）
                            gen_btn = gr.Button("生成", variant="primary", scale=1, elem_classes=[BTN_OFF])
                        translation = gr.Markdown("", elem_classes=["translation"])
                        cells, audios, stars, nos = [], [], [], []
                        with gr.Column(elem_classes=["grid3x"]):
                            for i in range(POP):
                                with gr.Group(elem_classes=["cell"], visible=False) as cell:
                                    no = gr.Markdown(cell_no_text(i), elem_classes=["cell-no"])
                                    a = _audio()
                                    s = gr.Button(STAR, size="sm")
                                cells.append(cell); audios.append(a); stars.append(s); nos.append(no)
                    # 言葉のヒント（最初から開いておく。たたむと使われない）
                    hint_btns = []
                    with gr.Column(scale=6, min_width=300, elem_classes=["hints-col"]):
                        gr.Markdown(HINTS_TITLE, elem_classes=["hints-title"])
                        gr.Markdown(HINTS_FREE_NOTE, elem_classes=["hints-template"])
                        for cat in hints["categories"]:
                            gr.Markdown(cat["label"], elem_classes=["hint-cat"])
                            with gr.Row(elem_classes=["hint-row"]):
                                for item in cat["items"]:
                                    b = gr.Button(hint_label(item), size="sm", min_width=0, scale=0,
                                                  elem_classes=["hint-btn"])
                                    hint_btns.append((b, cat["id"], item))

            history_radio, preview, decide_btn = _history_area()
        _ticker(ctrl, decide_btn, text_mode=True)

        def star_btns():
            on = set(ctrl.starred())
            return [gr.update(value=STARRED if j in on else STAR, variant="primary" if j in on else "secondary")
                    for j in range(POP)]

        OUT = cells + audios + nos + stars + [status, translation, history_radio, preview, decide_btn, clock]

        def do_gen(prompt):
            before = tuple(ctrl.text_paths)
            msg = ctrl.generate_text(prompt)
            if tuple(ctrl.text_paths) == before:
                return [gr.update()] * (4 * POP) + [_status(msg)] + [gr.update()] * 5
            cs = [gr.update(visible=j < len(ctrl.text_paths)) for j in range(POP)]
            au = [gr.update(value=ctrl.text_paths[j] if j < len(ctrl.text_paths) else None)
                  for j in range(POP)]
            ns = [gr.update(value=cell_no_text(j)) for j in range(POP)]   # 新しい音は「聴いた」を外す
            hist, prev = _list_outputs(ctrl)
            return (cs + au + ns + star_btns()
                    + [_status(msg), gr.update(value=ctrl.translation_note), hist, prev,
                       _btn(ctrl.decide_ready(text_mode=True)), clock_html(ctrl)])

        _busy_click(gen_btn.click, do_gen, [prompt_box], OUT)
        _busy_click(prompt_box.submit, do_gen, [prompt_box], OUT)
        # 入力欄が空かどうかで「生成」のグレーを切り替える（ヒントで入ったときも。生成の列に並ばない）
        prompt_box.change(lambda v: _btn(bool((v or "").strip())), inputs=[prompt_box], outputs=[gen_btn],
                          queue=False, show_progress="hidden")

        def add_hint(cat_id, item):
            def _fn(cur):
                new = insert_hint(cur, item["ja"])
                ctrl.log_hint(cat_id, item, cur or "", new)
                return gr.update(value=new)
            return _fn

        # queue=False：生成中でも待たされずに入る（生成の列に並ばない）
        for b, cat_id, item in hint_btns:
            b.click(add_hint(cat_id, item), inputs=[prompt_box], outputs=[prompt_box],
                    queue=False, show_progress="hidden")

        # ★ 残す（押すたびに残す・取り消す。取り消すと一覧からも外す。study_v14）
        def star(i):
            def _fn():
                msg = ctrl.star(i)
                hist, prev = _list_outputs(ctrl)
                return star_btns() + [_status(msg), hist, prev, _btn(ctrl.decide_ready(text_mode=True))]
            return _fn

        for i, s in enumerate(stars):
            s.click(star(i), inputs=[], outputs=stars + [status, history_radio, preview, decide_btn])
        _wire_history_preview(ctrl, history_radio, preview, decide_btn, text_mode=True)
        _wire_decide(ctrl, decide_btn, history_radio, status, text_mode=True)

        for i, a in enumerate(audios):
            _wire_play(ctrl, a, "text", i, mark=nos[i])
        _wire_play(ctrl, preview, "history", choice_input=history_radio)
    return demo


# ======================================================================
# 組み立て・起動
# ======================================================================
def create_study_interface(
    mode: str,
    population_size: int = 6,
    n_candidates: Optional[int] = None,
    method_label: Optional[str] = None,
    task_keyword: Optional[str] = None,
    interface: Optional[IECInterface] = None,
    min_search_seconds: float = 0.0,
    limit_seconds: float = 0.0,
    trial_label: Optional[str] = None,
    min_right_steps: int = MIN_RIGHT_STEPS,
    **interface_kwargs,
) -> Tuple[gr.Blocks, StudyController]:
    """実験用の画面を作る。

    mode: "two_axis"（P・N。N は selection_feedback=False で起動する）/ "text_baseline"（T）
    n_candidates: 左（音を1つ選ぶ）の候補数。既定は population_size。
    interface: テスト用。渡さなければ interface_kwargs から IECInterface を作る。
    min_search_seconds: 最低時間（秒）。最初の操作からこの時間までは「これに決める」を受け付けない。
    limit_seconds: 上限（秒）。最初の操作からこの時間を過ぎたら、画面の下に知らせを出す（打ち切りはしない）。
    trial_label: 見出しの先頭に出す試行の番号（例「試行 1/6」）。渡すと、方法どうしが独立していることの一文も出す。
    min_right_steps: P・N で、右へ進むたびに続けて「次の候補を出す」を押す回数の下限（既定 2）。
    """
    if mode not in ("two_axis", "text_baseline"):
        raise ValueError(f"実験用の画面は two_axis / text_baseline のみ: {mode}")
    if interface is None:
        if mode == "text_baseline":
            # 手打ち条件は意味方向プールと第2段階の設定を使わない（デモ画面と同じ）
            for k in ("injection_band", "prompt_pool", "pool_embeddings", "pool_embeddings_path",
                      "cond_crossover", "extrap_alpha_range", "anchor_floor", "anchor_follow",
                      "selection_feedback"):
                interface_kwargs.pop(k, None)
        interface = IECInterface(population_size=population_size, task_keyword=task_keyword,
                                 show_directions=False, **interface_kwargs)
        interface.iec_system.ga_mode = "conditioning"
    ctrl = StudyController(interface, n_candidates or population_size, min_search_seconds, limit_seconds,
                           min_right_steps=min_right_steps)
    build = build_text_blocks if mode == "text_baseline" else build_two_axis_blocks
    demo = build(ctrl, population_size, method_label, task_keyword, trial_label)
    return demo, ctrl


def launch_study_interface(mode: str, server_port: int = 8080, share: bool = False,
                           before_launch: Optional[Callable[[], None]] = None, **kwargs):
    """画面を作って起動する。before_launch は、作り終えてからポートを開ける前に呼ぶ
    （scripts/run_self_trial.py が次の試行の画面を前の段階の間に作っておき、合図で開けるため。2026-12-18）。"""
    demo, _ = create_study_interface(mode, **kwargs)
    if before_launch is not None:
        before_launch()
    demo.launch(share=share, server_port=server_port, server_name="0.0.0.0", show_api=False)
