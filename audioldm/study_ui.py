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
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
UI_VERSION = "study_v13"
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
MSG = {
    "left_ready": "「候補を出す」を押してください。",
    "left_shown": "左に候補を{n}個出しました。聴いて、気に入った音を1つ選び、「この音で右へ」を押してください。"
                  "ピンとくる音がなければ、「候補を出す」でもう一度出し直せます。",
    "left_need_one": "左で音を1つ選んでから押してください。",
    "left_none": "先に「候補を出す」を押してください。",
    "right_shown": "右に{n}個出しました。気に入った音を選んで（いくつでも）、「次の候補を出す」を押してください。",
    # 右で続けて押す回数の下限に届くまで、右に出すたびに後ろへ足す
    "right_steps_left": "あと{k}回押すと、「← 左に戻る」が使えるようになります。",
    "right_steps_left_first": "あと{k}回押すと、「← 左に戻る」と「これに決める」が使えるようになります。",
    "back_too_early": "左に戻るには、右で「次の候補を出す」をあと{k}回押してください。",
    "decide_before_steps": "まだ決められません。右で「次の候補を出す」を続けて{m}回押すまで探してください。",
    "right_need_some": "右で気に入った音を1つ以上選んでから押してください。",
    "right_need_one": "右で音を1つだけ選んでから押してください。",
    "right_none": "先に左で音を選び、「この音で右へ」を押してください。",
    "back_shown": "左に新しい候補を{n}個出しました。気に入った音を1つ選び、「この音で右へ」を押してください。",
    # 選ぶたびに出す（次に何を押せばよいか・取り消し方）
    "left_picked": "左の {no} にしました。よければ「この音で右へ」を押してください（ほかの音を押すと選び直せます）。",
    "right_picked": "右の {nos} を選んでいます。「次の候補を出す」で次へ進みます（もう一度押すと取り消せます）。",
    "right_picked_none": "右で選んでいる音はありません。気に入った音を選んで「次の候補を出す」を押してください。",
    "restart_ask": "「候補を出す」を押すと、右の候補が消えて最初からやり直しになります。"
                   "左の下の確認から、どちらかを選んでください。",
    "restart_cancel": "やり直さずに、右の候補を残しました。このまま続けられます。",
    "text_ready": "欲しい音を日本語で書いて「生成」を押してください。",
    "text_need_prompt": "欲しい音を書いてから「生成」を押してください。",
    "text_shown": "{n}個の音を出しました。",
    "text_shown_first": "{n}個の音を出しました。まず、この中でいちばん近いと思う音に「★ 残す」を付けてください。",
    "text_first_need": "まず、いま出ている音の中でいちばん近いと思う音に「★ 残す」を付けてください。"
                       "そのあとで、生成し直せます。",
    "text_first_done": "★ {label} を残しました。ここからは自由に探してください。",
    "time_up": "時間になりました。「残した音」の中から1つ選んで、「これに決める」を押してください。",
    "decide_too_early": "まだ決められません。あと{rest}ほど探してください（時間になると決められるようになります）。",
    "star_added": "★ {label} を残しました。「残した音」で、この音が選ばれています。",
    "star_dup": "{label} はもう残してあります。「残した音」で、この音が選ばれています。",
    "star_none": "残せる音がありません。",
    "decide_need": "「残した音」から1つ選んでから押してください。",
    "decided": "{label} に決めました。そのままお待ちください。",
    "already_decided": "もう決めてあります。そのままお待ちください。",
    "error": "うまく生成できませんでした。実験者に声をかけてください。",
    "busy": "音を作っています。少しお待ちください。",
    "busy_decide": "受け付けています。",
}

HISTORY_MARK = {"selected": "", "returned": "", "star": "★"}

# 候補の枠の「選ぶ」ボタン（左は1つだけ、右はいくつでも。見た目の言葉で区別する）
LEFT_PICK, LEFT_PICKED = "この音にする", "✓ この音にした"
RIGHT_PICK, RIGHT_PICKED = "選ぶ", "✓ 選んだ\n押すと取り消し"
HEARD_MARK = "✓ 聴いた"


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

    状態は phase で持つ。左（出発点を選ぶ）と右（選んで次へ）は同時には動かさない。
    左で候補を出し直したり、右から左へ戻ったりすると、右の候補は片づける。
    片づけないと、古い右の候補で「次の候補を出す」が押せてしまい、どの出発点から
    生まれた音か分かりにくくなる。
    """

    def __init__(self, interface: IECInterface, n_candidates: int, min_search_seconds: float = 0.0,
                 limit_seconds: float = 0.0, min_right_steps: int = MIN_RIGHT_STEPS):
        self.itf = interface
        self.n_candidates = int(n_candidates)
        # 右で続けて「次の候補を出す」を押す回数の下限。右へ進むたびに数え直す。
        # 下限に届くまで「← 左に戻る」を押せない。届いた区間が一度もない間は決められない（P・N）
        self.min_right_steps = max(0, int(min_right_steps))
        self.run_steps = 0
        self.steps_reached = self.min_right_steps == 0
        # 最低時間：最初の操作（候補を出す・生成）からこの秒数までは決められない。3方法で同じ
        self.min_search_seconds = float(min_search_seconds or 0.0)
        # 上限：最初の操作からこの秒数を過ぎたら、画面の下に知らせを出す（打ち切りはしない）
        self.limit_seconds = float(limit_seconds or 0.0)
        self.time_up_logged = False
        self.started_at: Optional[datetime] = None
        # T の「最初の音」：最初の生成の6個から ★ を付けた音（P・N の「左で最初に選んだ音」に当たる）
        self.text_first_pick: Optional[Dict] = None
        self.phase: Optional[str] = None   # None / "left" / "right"
        self.left_paths: List[str] = []
        self.right_paths: List[str] = []
        self.text_paths: List[str] = []
        self.translation_note = ""
        # 今の出発点から右へ進んだか。進んだ後の「候補を出す」は最初からのやり直しになるので、
        # 画面で一度確かめる（うっかり押して探索を失うのを防ぐ）。「← 左に戻る」では切れない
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

    # ---------------- 左：出発点を選ぶ ----------------
    def generate_left(self) -> str:
        self._mark_start()
        paths, msg, _seed = self.itf.run_seed_selection(
            "", self.n_candidates, "", per_candidate_c=True, progress=_noop_progress)
        if _failed(msg) or not paths:
            return MSG["error"]
        self.left_paths, self.right_paths, self.phase = list(paths), [], "left"
        self.line_started = False
        self.run_steps = 0
        return MSG["left_shown"].format(n=len(paths))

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
            return MSG["left_none"]
        if cand_index is None or not (0 <= cand_index < len(self.left_paths)):
            return MSG["left_need_one"]
        paths, _info, msg, _seed = self.itf.select_seed_winner(
            f"候補 {cand_index}", STUDY_EVOLVE["alpha"],
            weighted_b2=STUDY_EVOLVE["weighted"], progress=_noop_progress)
        if _failed(msg) or not paths:
            return MSG["error"]
        self.right_paths, self.phase = list(paths), "right"
        self.line_started = True
        self.run_steps = 0
        return self._right_msg(len(paths))

    # ---------------- 右：選んで次へ ----------------
    def next_right(self, selected: List[int]) -> str:
        if self.phase != "right":
            return MSG["right_none"]
        if not selected:
            return MSG["right_need_some"]
        paths, _info, msg, _conv = self.itf.evolve_generation(
            sorted(selected), 0.0, 0.0, STUDY_EVOLVE["elite"],
            fresh_count=0, crossover_mode="z0", sdedit_strength=0.0,
            p_mut=STUDY_EVOLVE["p_mut"], mutation_mu_min=STUDY_EVOLVE["mu_min"],
            mutation_mu_max=STUDY_EVOLVE["mu_max"],
            random_sample_count=STUDY_EVOLVE["inject"], random_b1_count=0,
            x_T_mode="shared", weighted_b2=STUDY_EVOLVE["weighted"],
            progress=_noop_progress)
        if _failed(msg) or not paths:
            return MSG["error"]
        self.right_paths = list(paths)
        self.run_steps += 1
        if self.run_steps >= self.min_right_steps:
            self.steps_reached = True
        return self._right_msg(len(paths))

    def steps_to_go(self) -> int:
        """右であと何回「次の候補を出す」を押せば、左に戻れるか（0 なら戻れる）。"""
        return max(0, self.min_right_steps - self.run_steps)

    def can_back_left(self) -> bool:
        """「← 左に戻る」を押せるか（右にいて、続けて押した回数が下限に届いている）。"""
        return self.phase == "right" and self.steps_to_go() == 0

    def _right_msg(self, n: int) -> str:
        msg = MSG["right_shown"].format(n=n)
        k = self.steps_to_go()
        if k > 0:
            key = "right_steps_left" if self.steps_reached else "right_steps_left_first"
            msg += MSG[key].format(k=k)
        return msg

    def back_left(self, selected: List[int]) -> str:
        if self.phase != "right":
            return MSG["right_none"]
        if self.steps_to_go() > 0:
            # 画面ではボタンを押せなくしてあるが、念のため受け付けない（届いた回数をログに残す）
            self.itf._log({"timestamp": datetime.now().isoformat(), "action": "back_left_too_early",
                           "run_steps": self.run_steps, "min_right_steps": self.min_right_steps})
            return MSG["back_too_early"].format(k=self.steps_to_go())
        if not selected or len(selected) != 1:
            return MSG["right_need_one"]
        paths, msg, _seed = self.itf.return_to_gacha(
            list(selected), self.n_candidates, lock_region=False, progress=_noop_progress)
        if _failed(msg) or not paths:
            return MSG["error"]
        self.left_paths, self.right_paths, self.phase = list(paths), [], "left"
        self.run_steps = 0
        return MSG["back_shown"].format(n=len(paths))

    # ---------------- T：書いて生成 ----------------
    def generate_text(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            return MSG["text_need_prompt"]
        if self.text_paths and self.text_first_pick is None:
            return MSG["text_first_need"]
        self._mark_start()
        paths, _info, msg = self.itf.generate_text_baseline(prompt, progress=_noop_progress)
        if _failed(msg) or not paths:
            return MSG["error"]
        self.text_paths = list(paths)
        entry = next((e for e in reversed(self.itf.interaction_log)
                      if e.get("action") == "text_baseline_generate"), {})
        lines = []
        if entry.get("translated"):
            lines.append(f"生成に使った英文：{entry.get('prompt_en', '')}")
            if entry.get("back_translation_ja"):
                lines.append(f"英文を日本語に戻すと：{entry['back_translation_ja']}")
            lines.append("意図と違っていたら、書き換えて生成し直してください。")
        self.translation_note = "  \n".join(lines)
        if self.text_first_pick is None:
            return MSG["text_shown_first"].format(n=len(paths))
        return MSG["text_shown"].format(n=len(paths))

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

    def star(self, side: str, index: int) -> str:
        pick = {
            "left": self.itf.make_gacha_final_pick,
            "right": self.itf.make_iec_final_pick,
            "text": self.itf.make_text_final_pick,
        }[side](index)
        if side == "left" and self.phase != "left":
            pick = None
        if side == "right" and self.phase != "right":
            pick = None
        self.last_star_choice = None
        if pick is None:
            return MSG["star_none"]
        label = self.history_label({**pick, "no": "", "reason": ""}).lstrip("# ").strip()
        added = self.itf.add_to_history(pick, "star")
        # 残した音（新しく足したものも、前からあったものも）を、一覧で選ばれた状態にする（study_v12）
        item = next((h for h in getattr(self.itf, "selection_history", []) or []
                     if h.get("key") == pick.get("key")), None)
        self.last_star_choice = self.history_label(item) if item else None
        if side == "text" and self.text_first_pick is None:
            self.text_first_pick = pick
            self.itf._log({"timestamp": datetime.now().isoformat(), "action": "text_first_pick",
                           "round": getattr(self.itf, "_text_baseline_round", None), "index": index,
                           "audio_path": pick.get("path"), "label": label})
            return MSG["text_first_done"].format(label=label)
        if added:
            return MSG["star_added"].format(label=label)
        return MSG["star_dup"].format(label=label)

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
            return MSG["decide_need"]
        if not text_mode and not self.steps_reached:
            self.itf._log({"timestamp": datetime.now().isoformat(), "action": "decide_before_steps",
                           "run_steps": self.run_steps, "min_right_steps": self.min_right_steps})
            return MSG["decide_before_steps"].format(m=self.min_right_steps)
        rest = self.remaining_seconds()
        if rest > 0:
            self.itf._log({"timestamp": datetime.now().isoformat(), "action": "decide_too_early",
                           "remaining_seconds": round(rest, 1)})
            m, sec = divmod(int(rest + 0.999), 60)
            return MSG["decide_too_early"].format(rest=(f"{m}分" if m else "") + (f"{sec}秒" if sec or not m else ""))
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
.cell .waveform-container { pointer-events: none; }        /* 波形を押しても位置を飛ばさない（枠全体で再生） */
.cell .component-wrapper { padding: 2px 6px !important; }
.cell .block { padding: 0 !important; }
.cell { cursor: pointer; transition: box-shadow .15s, border-color .15s; }
.cell[data-playing="1"] { border: 2px solid var(--study-accent) !important; box-shadow: 0 0 0 3px rgba(47, 109, 181, .25); }
.cell-no p { color: var(--body-text-color); }
.cell button { white-space: pre-line !important; line-height: 1.15 !important; padding: 2px 4px !important; }
.grid3x { display: grid !important; gap: 6px !important; grid-template-columns: repeat(3, minmax(0, 1fr)) !important; }
/* 使っていない側（左右）を薄くする。押せなくはしない（やり直しは左の「候補を出す」から） */
.panel-left, .panel-right { transition: opacity .2s; }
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
  // 枠のどこを押しても再生・一時停止（ボタンの上は、そのボタン自身の動き）
  document.addEventListener('click', (ev) => {
    const t = ev.target;
    if (!t || !t.closest) return;
    const cell = t.closest('.cell');
    if (!cell || t.closest('button')) return;
    const b = playBtn(cell);
    if (b) b.click();
  });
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
    // 右に候補が出ていれば右、確認（やり直すか）が出ている間と右が空のときは左
    const right = [...document.querySelectorAll('.panel-right .cell')].some(shown);
    const confirm = [...document.querySelectorAll('.confirm-box')].some(shown);
    const act = right && !confirm ? 'right' : 'left';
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


def _header(method_label: Optional[str], task_keyword: Optional[str],
            trial_label: Optional[str] = None) -> None:
    """見出しとお題を1行に（縦を詰めて1画面に収める）。使い方の説明は教示で読み上げる。

    trial_label（例「試行 1/6」）を渡すと見出しの先頭に出し、その下に、方法どうしが
    独立していることの一文を添える（練習では渡さない）。"""
    head = method_label or "音をさがす"
    if trial_label:
        head = f"{trial_label}　{head}"
    if task_keyword:
        head += f"　　お題：「{task_keyword}」"
    gr.Markdown(f"### {head}", elem_classes=["task-banner"])
    if trial_label:
        gr.Markdown(TRIAL_NOTE, elem_classes=["trial-note"])


def _history_area():
    """右端の列。一覧で押した音はその場で鳴る（選んでから再生、の2手間をなくす）。"""
    with gr.Column(scale=2, min_width=240, elem_classes=["history-col"]):
        gr.Markdown("### 残した音", elem_classes=["panel-title"])
        radio = gr.Radio(choices=[], label="新しい順（押すと鳴ります）", elem_classes=["history-list"])
        preview = gr.Audio(label="いま選んでいる音", type="filepath", interactive=False, autoplay=True,
                           show_download_button=False, show_share_button=False,
                           elem_classes=["history-audio"])
        decide_btn = gr.Button("これに決める", variant="primary")
    return radio, preview, decide_btn


def _status(text: str):
    return gr.update(value=text)


def _star_outputs(ctrl: "StudyController", msg: str):
    """「★ 残す」の後：状況欄・一覧（残した音を選んだ状態に）・試聴の欄（空にする。★ では鳴らさない）。"""
    choice = getattr(ctrl, "last_star_choice", None)
    if choice is None:
        return _status(msg), gr.update(choices=ctrl.history_choices()), gr.update()
    return _status(msg), gr.update(choices=ctrl.history_choices(), value=choice), gr.update(value=None)


def _wire_history_preview(ctrl: "StudyController", history_radio, preview) -> None:
    """一覧で押した音を試聴の欄で鳴らす。参加者が押したとき（input）だけで、★ で選ばれた状態に
    なったとき（プログラムからの変更）は鳴らさない（study_v12）。"""
    history_radio.input(lambda c: gr.update(value=ctrl.history_path(c)),
                        inputs=[history_radio], outputs=[preview])


def _time_up_banner(ctrl: "StudyController") -> None:
    """上限を過ぎたら、画面の下に帯で知らせる。5 秒ごとに確かめる（上限を決めていなければ何も置かない）。"""
    if ctrl.limit_seconds <= 0:
        return
    banner = gr.Markdown(MSG["time_up"], visible=False, elem_classes=["time-up"])
    shown = {"v": False}

    def check():
        now = ctrl.time_up()
        if now == shown["v"]:
            return gr.update()
        shown["v"] = now
        return gr.update(visible=now)

    gr.Timer(5).tick(check, inputs=None, outputs=banner, show_progress="hidden")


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
        _header(method_label, task_keyword, trial_label)
        status = gr.Markdown(MSG["left_ready"], elem_classes=["status-line"])
        left_sel = gr.State(-1)
        right_sel = gr.State([])

        def _cells(n, pick_label):
            cells, audios, btns, stars, nos = [], [], [], [], []
            with gr.Column(elem_classes=["grid3x"]):
                for i in range(n):
                    with gr.Group(elem_classes=["cell"], visible=False) as cell:
                        no = gr.Markdown(cell_no_text(i), elem_classes=["cell-no"])
                        a = _audio()
                        with gr.Row():
                            b = gr.Button(pick_label, size="sm", scale=2)
                            s = gr.Button("★ 残す", size="sm", scale=1)
                    cells.append(cell); audios.append(a); btns.append(b); stars.append(s); nos.append(no)
            return cells, audios, btns, stars, nos

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=420, elem_classes=["panel", "panel-left"]):
                gr.Markdown("### ① 出発点を選ぶ", elem_classes=["panel-title"])
                gen_btn = gr.Button("候補を出す", variant="primary")
                # 右へ進んだ後に押したときだけ出す確認（うっかり押して探索を失わないように）
                with gr.Group(visible=False, elem_classes=["confirm-box"]) as confirm_box:
                    gr.Markdown(CONFIRM_TEXT, elem_classes=["confirm-text"])
                    with gr.Row():
                        no_btn = gr.Button(CONFIRM_NO, variant="primary", size="sm")
                        yes_btn = gr.Button(CONFIRM_YES, size="sm", elem_classes=["reset-btn"])
                l_cells, l_audios, l_btns, l_stars, l_nos = _cells(K, LEFT_PICK)
                start_btn = gr.Button("この音で右へ →", variant="primary")

            with gr.Column(scale=5, min_width=420, elem_classes=["panel", "panel-right"]):
                gr.Markdown("### ② 選んで次へ", elem_classes=["panel-title"])
                r_cells, r_audios, r_btns, r_stars, r_nos = _cells(POP, RIGHT_PICK)
                with gr.Row():
                    next_btn = gr.Button("次の候補を出す", variant="primary", scale=2)
                    # 右で続けて押した回数が下限に届くまで押せない（描画のたびに切り替える）
                    back_btn = gr.Button("← 左に戻る", scale=1, interactive=False)

            history_radio, preview, decide_btn = _history_area()
        _time_up_banner(ctrl)

        # ---------- 描画 ----------
        shown_paths = {"left": [], "right": []}   # 前に描いた候補（入れ替わった側だけ「聴いた」を外す）

        def _grid(side, paths, n, pick_label):
            changed = list(paths) != shown_paths[side]
            shown_paths[side] = list(paths)
            cells, audios, btns, nos = [], [], [], []
            for j in range(n):
                show = j < len(paths)
                cells.append(gr.update(visible=show))
                audios.append(gr.update(value=paths[j] if show else None))
                btns.append(gr.update(value=pick_label, variant="secondary"))
                nos.append(gr.update(value=cell_no_text(j)) if changed else gr.update())
            return cells, audios, btns, nos

        ALL = (l_cells + l_audios + l_btns + l_nos + r_cells + r_audios + r_btns + r_nos
               + [back_btn, left_sel, right_sel, status, history_radio, confirm_box])

        def render(msg, ask=False):
            lc, la, lb, ln = _grid("left", ctrl.left_paths, K, LEFT_PICK)
            rc, ra, rb, rn = _grid("right", ctrl.right_paths, POP, RIGHT_PICK)
            return (lc + la + lb + ln + rc + ra + rb + rn
                    + [gr.update(interactive=ctrl.can_back_left()), -1, [], _status(msg),
                       gr.update(choices=ctrl.history_choices()),
                       gr.update(visible=ask)])

        def keep(msg, ask=False):
            """入力が足りないとき：候補と選択はそのまま、文だけ出す（確認は閉じる）。"""
            n = len(ALL) - 3
            return [gr.update()] * n + [_status(msg), gr.update(), gr.update(visible=ask)]

        def act(fn, needs_change):
            def _run(*args):
                before = (ctrl.phase, tuple(ctrl.left_paths), tuple(ctrl.right_paths))
                msg = fn(*args)
                after = (ctrl.phase, tuple(ctrl.left_paths), tuple(ctrl.right_paths))
                if needs_change and before == after:
                    return keep(msg)
                return render(msg)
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
        _busy_click(back_btn.click, act(lambda s: ctrl.back_left(s or []), True), [right_sel], ALL)

        # ---------- 選ぶ（左は1つ、右はいくつでも）。選ぶたびに、次に押すものを状況欄に出す ----------
        def pick_left(idx):
            def _fn():
                return [gr.update(value=LEFT_PICKED if j == idx else LEFT_PICK,
                                  variant="primary" if j == idx else "secondary")
                        for j in range(K)] + [idx, _status(MSG["left_picked"].format(no=idx + 1))]
            return _fn

        def toggle_right(idx):
            def _fn(sel):
                s = set(sel or [])
                s.symmetric_difference_update({idx})
                msg = (MSG["right_picked"].format(nos="・".join(str(j + 1) for j in sorted(s))) if s
                       else MSG["right_picked_none"])
                return [gr.update(value=RIGHT_PICKED if j in s else RIGHT_PICK,
                                  variant="primary" if j in s else "secondary")
                        for j in range(POP)] + [sorted(s), _status(msg)]
            return _fn

        for i, b in enumerate(l_btns):
            b.click(pick_left(i), inputs=[], outputs=l_btns + [left_sel, status])
        for i, b in enumerate(r_btns):
            b.click(toggle_right(i), inputs=[right_sel], outputs=r_btns + [right_sel, status])

        # ---------- 残す・決める ----------
        def star(side, i):
            def _fn():
                return _star_outputs(ctrl, ctrl.star(side, i))
            return _fn

        for i, s in enumerate(l_stars):
            s.click(star("left", i), inputs=[], outputs=[status, history_radio, preview])
        for i, s in enumerate(r_stars):
            s.click(star("right", i), inputs=[], outputs=[status, history_radio, preview])
        _wire_history_preview(ctrl, history_radio, preview)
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
        _header(method_label, task_keyword, trial_label)
        status = gr.Markdown(MSG["text_ready"], elem_classes=["status-line"])

        with gr.Row(equal_height=False):
            with gr.Column(scale=10, min_width=420, elem_classes=["panel", "panel-main"]):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=340):
                        with gr.Row(equal_height=False):
                            prompt_box = gr.Textbox(
                                label="欲しい音（日本語で書けます）", value="", scale=4,
                                placeholder="ここに書いてください")
                            gen_btn = gr.Button("生成", variant="primary", scale=1)
                        translation = gr.Markdown("", elem_classes=["translation"])
                        cells, audios, stars, nos = [], [], [], []
                        with gr.Column(elem_classes=["grid3x"]):
                            for i in range(POP):
                                with gr.Group(elem_classes=["cell"], visible=False) as cell:
                                    no = gr.Markdown(cell_no_text(i), elem_classes=["cell-no"])
                                    a = _audio()
                                    s = gr.Button("★ 残す", size="sm")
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
        _time_up_banner(ctrl)

        OUT = cells + audios + nos + [status, translation]

        def do_gen(prompt):
            before = tuple(ctrl.text_paths)
            msg = ctrl.generate_text(prompt)
            if tuple(ctrl.text_paths) == before:
                return [gr.update()] * (3 * POP) + [_status(msg), gr.update()]
            cs = [gr.update(visible=j < len(ctrl.text_paths)) for j in range(POP)]
            au = [gr.update(value=ctrl.text_paths[j] if j < len(ctrl.text_paths) else None)
                  for j in range(POP)]
            ns = [gr.update(value=cell_no_text(j)) for j in range(POP)]   # 新しい音は「聴いた」を外す
            return cs + au + ns + [_status(msg), gr.update(value=ctrl.translation_note)]

        _busy_click(gen_btn.click, do_gen, [prompt_box], OUT)
        _busy_click(prompt_box.submit, do_gen, [prompt_box], OUT)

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

        def star(i):
            def _fn():
                return _star_outputs(ctrl, ctrl.star("text", i))
            return _fn

        for i, s in enumerate(stars):
            s.click(star(i), inputs=[], outputs=[status, history_radio, preview])
        _wire_history_preview(ctrl, history_radio, preview)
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
    n_candidates: 左（出発点を選ぶ）の候補数。既定は population_size。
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


def launch_study_interface(mode: str, server_port: int = 8080, share: bool = False, **kwargs):
    demo, _ = create_study_interface(mode, **kwargs)
    demo.launch(share=share, server_port=server_port, server_name="0.0.0.0", show_api=False)
