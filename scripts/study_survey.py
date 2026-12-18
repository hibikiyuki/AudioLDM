#!/usr/bin/env python3
"""ユーザスタディのアンケート画面。

実験の流れ（2026-11-17 ゼミで変更）：お題ごとに P・N・T の3方法を行う。
  お題1：方法1 → 方法2 → 方法3 → 3つの音の聴き比べ
  お題2：方法1 → 方法2 → 方法3 → 3つの音の聴き比べ
本実験のお題は「楽しい曲」「悲しい曲」（2026-12-15 ゼミ (11)。順番は参加者で入れ替える。local/本実験_起動コマンド.md）。
方法の順番（--order、6通り）は参加者ごとに変え、2つのお題で同じにする。お題1つだけの形（--keywords に1つ）にもできる。

段階：
  pre        事前アンケート
  trial<k>   試行 k の直後（k=1..3×お題数）。1 ページ目は最終音について Q1〜Q7・自由記述、2 ページ目は
             最初の音と最終音を名前を付けて並べ、最初の音の近さと好み（survey_v9。3方法とも。
             T の最初の音は、最初の生成の6個から画面が無作為に選んだ音）
  block<b>   お題 b の3試行の後。3方法の最終音を、方法を伏せ順番を入れ替えて X・Y・Z として並べる
  overall    全体
  done       終わりの画面（保存するものはない。run_self_trial.py が最後に出す）

GPU もモデルも使わない。質問の文言は scripts/survey_items.yaml に書く。
回答は <pid_dir>/survey/<段階>.json に保存し、保存のたびに survey_log.jsonl にも追記する。

使い方（リポジトリ直下で）:
    # 段階を実験者が切り替える（確認・やり直し用）
    python scripts/study_survey.py --pid_dir output/iec_self_trial/SELF_xxx --order PNT
    # 1つの段階だけを出す（run_self_trial.py が試行の合間にこの形で起動する）
    python scripts/study_survey.py --pid_dir ... --order PNT --stage trial2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
import sys
from datetime import datetime
from pathlib import Path

import gradio as gr
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_study_logs import CLASS_LABEL, assign_pair, resolve, summarize_session  # noqa: E402



def _load_follow_head() -> str:
    """audioldm/stage_follow.py だけを読む（audioldm パッケージ全体を読み込むと librosa まで読み、遅く、落ちることもある）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("stage_follow", ROOT / "audioldm" / "stage_follow.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FOLLOW_HEAD


FOLLOW_HEAD = _load_follow_head()


def _load_exclusive_audio_js() -> str:
    """audioldm/exclusive_audio.py だけを読む（実験画面と同じ「1つずつ鳴らす・止めた音は頭から」）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("exclusive_audio", ROOT / "audioldm" / "exclusive_audio.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EXCLUSIVE_AUDIO_JS


EXCLUSIVE_AUDIO_JS = _load_exclusive_audio_js()
# 音量合わせの音（事前アンケートの画面のいちばん上で鳴らす。scripts/make_volume_check.py で作る）
VOLUME_CHECK_WAV = ROOT / "audioldm" / "volume_check.wav"

LIKERT = [str(i) for i in range(1, 8)]
LIKERT_MID = "どちらでもない"
# 2026-11-25（survey_v2）：1〜7 の下に両端と真ん中の言葉を出す／Q5 を「楽だったか」に向きをそろえる（Q5_ease）／
# 試行の後は A・B の聴き比べを先に答え、次のページで最終音を聴きながら Q1〜 に答える／
# 順位と評価が食い違ったら一度だけ確かめる／参加者の画面に実験者用の欄を出さない
# 2026-12-05（survey_v4）：楽器・作曲の経験に「学校の授業だけ」を分けた。ページを日本語扱いにした（翻訳の知らせを出さない）。
# 2026-11-27（survey_v3）：順位は「1位はどれ？」と順位ごとの行で選ぶ（3×3）。保存の形は v2 と同じ {項目: "n位"}／
# 音は1つずつ鳴らし（別の音を鳴らすと前の音は止まる）、止めた音は次に鳴らすとき頭から
# 2026-12-07（survey_v5）：録画の確認。事前アンケートの一番上に目立つ枠（recording_note）、最後に必須の質問
# recording_checked（選択肢は「確かめた」だけ。選ばないと保存できない）。ほかの質問と保存の形は v4 と同じ
# 2026-12-08（survey_v6）：全体のアンケートに、各方法の最終音をお題ごとに方法の番号で並べる（11-30 に決めていたが
# 実装しておらず、PILOT02 で音が出なかった）。質問と保存の形は v5 と同じ
# 2026-12-09（survey_v7）：二択の R1 と順位の B_rank を削り、7 件法だけにする（同じ比較を二重に聞かない。
# 食い違いの確認の文もなくなる）。全体のアンケートで、方法の番号に「文字で書く方法／選ぶ方法」を添える
# （どちらの画面だったかは伏せる必要がない。P と N はどちらも「選ぶ方法」なので区別は出ない）
# 2026-12-11（survey_v8）：事前アンケートの music_ai・prompt_ai・listen_freq の選択肢の刻みを直す
# （回数・頻度・1 日あたりの時間で区切る）。id と保存の形は v7 と同じ
# 2026-12-15（survey_v9、ゼミ (11)）：試行ごとのページを入れ替える。1 ページ目で最終音だけを聴いて Q1〜Q7・自由記述
# （Q6・Q7 を足した）、2 ページ目で最初の音と最終音を名前を付けて伏せずに並べ、最初の音の近さ R_first と好み
# R_first_pref を問う（A・B の R2・R3 はなくなる）。最終音＝最初の音なら 2 ページ目は出さない。全体の S3 を
# S3a（選ぶ方法 2 つに違いを感じたか、選択肢）と S3b（自由記述）に分ける。既定のお題を「楽しい曲」「悲しい曲」にする
# 2026-12-18（survey_v10）：全体の S3b（自由記述）を削る（インタビュー G と重なる。全体を 45 分に近づけるため）
SURVEY_VERSION = "survey_v10"


def likert_choices(low: str, high: str) -> list[tuple[str, str]]:
    """1〜7 の選択肢。1・4・7 の下に言葉を添える（値は "1"〜"7" のまま）。"""
    words = {1: low, 4: LIKERT_MID, 7: high}
    return [(f"{i}\n{words[i]}" if i in words else str(i), str(i)) for i in range(1, 8)]


def method_kind(cond: str) -> str:
    """参加者に見せる方法の種類（survey_v7）。P と N は同じ「選ぶ方法」。"""
    return "文字で書く方法" if cond == "T" else "選ぶ方法"


def method_labels(order: str) -> dict[str, str]:
    """方法の番号に種類を添えた見出し {"方法1": "方法1（選ぶ方法）", ...}。保存する値は番号のまま。"""
    return {f"方法{n}": f"方法{n}（{method_kind(c)}）" for n, c in enumerate(order, 1)}

DEFAULT_KEYWORDS = "楽しい曲,悲しい曲"
BLOCK_LABELS = ["X", "Y", "Z"]
DONE_MSG = "保存しました。次の画面に進みます。そのままお待ちください。"
END_MSG = "## 以上で終わりです\nご協力ありがとうございました。実験者に声をかけてください。"

CSS = """
.gradio-container { max-width: 1060px !important; margin: 0 auto !important;
    font-family: "Hiragino Sans", "Noto Sans JP", "Yu Gothic", "Meiryo", sans-serif !important; }
footer { display: none !important; }
.recording-note { border: 2px solid #b91c1c !important; background: #fef2f2 !important;
    border-radius: 8px; padding: 10px 14px !important; }
.recording-note p { color: #b91c1c !important; font-size: 17px; font-weight: 700; margin: 0 !important; }
/* 1〜7：7つを同じ幅で横に並べ、1・4・7 の下に言葉を出す */
.likert .wrap { gap: 6px !important; display: flex !important; flex-wrap: nowrap !important; }
.likert label { flex: 1 1 0 !important; min-width: 0 !important; justify-content: center !important;
    flex-direction: column !important; text-align: center !important; padding: 6px 2px !important; }
.likert label span { white-space: pre-line !important; font-size: 15px; line-height: 1.3; }
.likert label input { margin: 0 0 4px 0 !important; }
.q-head p { font-weight: 600; margin: 14px 0 0 0 !important; }
/* 順位：行が 1位・2位・3位、列が選ぶもの（3×3）。行の名前は左に置く */
.rank-grid { gap: 4px !important; max-width: 640px; }
fieldset.rank-row { display: flex !important; align-items: center !important; gap: 12px !important; }
fieldset.rank-row > span[data-testid="block-info"] { flex: 0 0 52px !important; margin: 0 !important;
    font-weight: 600; font-size: 16px; text-align: center; }
fieldset.rank-row > .wrap:not(.hide) { flex: 1 1 auto !important; display: flex !important;
    flex-wrap: nowrap !important; gap: 6px !important; }
fieldset.rank-row > .wrap:not(.hide) label { flex: 1 1 0 !important; justify-content: center !important; font-size: 16px; }
.status-line { font-weight: 600; }
.staff { border: 1px dashed #b0b0b0 !important; }
/* 音は再生ボタンと波形だけ（速度を変えて聴かれると比べる条件がそろわない） */
.control-wrapper, .rewind, .skip { display: none !important; }
.controls { justify-content: center !important; }
"""


# ---------------------------------------------------------------- 実験の段取り

class Plan:
    """方法の順番とお題から、段階の並びを作る。"""

    def __init__(self, order: str, keywords: list[str]):
        self.order, self.keywords = order, keywords
        self.trials = []   # (k, お題番号 b, お題, 方法番号 n, 条件)
        for b, kw in enumerate(keywords, 1):
            for i, cond in enumerate(order, 1):
                self.trials.append((len(self.trials) + 1, b, kw, i, cond))
        self.stages = ["pre"]
        for b in range(1, len(keywords) + 1):
            self.stages += [f"trial{t[0]}" for t in self.trials if t[1] == b] + [f"block{b}"]
        self.stages.append("overall")

    def trial(self, k: int):
        return self.trials[k - 1]

    def label(self, stage: str) -> str:
        if stage == "pre":
            return "事前アンケート"
        if stage == "overall":
            return "全体"
        if stage.startswith("trial"):
            k, b, kw, n, _ = self.trial(int(stage[5:]))
            return f"試行{k}（{kw}・方法{n}）"
        b = int(stage[5:])
        return f"聴き比べ（{self.keywords[b - 1]}）"


def find_session(pid_dir: Path, cond: str, kw: str) -> Path | None:
    """その方法・お題で、いちばん新しいセッション。"""
    d = pid_dir / cond
    if not d.exists():
        return None
    hits = []
    for s in sorted(d.glob("session_*")):
        if not (s / "interaction_log.json").exists():
            continue
        try:
            meta = json.load(open(s / "session_meta.json", encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("task_keyword") == kw:
            hits.append(s)
    return hits[-1] if hits else None


def block_assignment(pid_dir: Path, plan: Plan, b: int) -> tuple[dict, list[str]]:
    """お題 b の3方法の最終音を、方法を伏せて X・Y・Z に割り当てる。

    割り当ては参加者とお題で決まる乱数で決め、survey/block<b>_assignment.json に残す（2回目以降は読むだけ）。
    戻り値：({X: {condition, audio, session}, ...}, 足りないものの説明)
    """
    kw = plan.keywords[b - 1]
    path = pid_dir / "survey" / f"block{b}_assignment.json"
    found, missing = {}, []
    for cond in plan.order:
        s = find_session(pid_dir, cond, kw)
        r = summarize_session(s) if s else None
        if not r or not r.get("final_audio"):
            missing.append(f"{cond}（{'最終音が未確定' if s else 'セッションなし'}）")
            continue
        found[cond] = {"condition": cond, "audio": r["final_audio"], "session": str(s)}
    if missing:
        return {}, missing
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if all(saved.get(x, {}).get("audio") == found[saved[x]["condition"]]["audio"] for x in BLOCK_LABELS):
            return saved, []
    seed = int(hashlib.sha256(f"{pid_dir.name}|{kw}".encode()).hexdigest(), 16) % (2 ** 32)
    conds = list(plan.order)
    random.Random(seed).shuffle(conds)
    out = {x: found[c] for x, c in zip(BLOCK_LABELS, conds)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**out, "keyword": kw, "created": datetime.now().isoformat()},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    return out, []


def overall_finals(pid_dir: Path, plan: Plan) -> list[tuple[str, int, str, str | None]]:
    """全体のアンケートに並べる最終音。お題の順、その中は方法1〜の順。

    戻り値：[(お題, 方法番号, 条件, 最終音のパス or None), ...]
    """
    rows = []
    for kw in plan.keywords:
        for n, cond in enumerate(plan.order, 1):
            s = find_session(pid_dir, cond, kw)
            r = summarize_session(s) if s else None
            rows.append((kw, n, cond, r.get("final_audio") if r else None))
    return rows


def first_final(sdir: Path) -> tuple[dict | None, str, bool]:
    """試行ごとの 2 ページ目に並べる最初の音と最終音（survey_v9。伏せずに名前を付けて並べる）。

    確かめること（最初の音の記録があるか・上書きされていないか・最終音が最初の音そのものか）は
    assign_pair と同じものを使う（A＝最初の音として呼ぶ）。
    戻り値：({"first": パス, "final": パス} or None, 2 ページ目を出さない理由, 最終音＝最初の音か)
    """
    pair, reason, ok = assign_pair(sdir, first_is_a=True)
    if pair is None:
        return None, reason, ok
    return {"first": pair["A"], "final": pair["B"]}, "", False


def select_positions(order: str) -> tuple[int, int]:
    """選ぶ方法（P・N）の方法の番号（小さい順）。全体の S3a の {a}・{b} に入る（survey_v9）。"""
    a, b = [n for n, c in enumerate(order, 1) if c in "PN"]
    return a, b


# ---------------------------------------------------------------- 質問の部品

def fill(text: str, kw: str | None = None, n: int | None = None) -> str:
    return text.replace("{お題}", kw or "（お題）").replace("{n}", str(n) if n else "")


class Section:
    """YAML の1節から作った部品の並び。"""

    def __init__(self, spec: dict, option_labels: dict[str, str] | None = None):
        self.spec = spec
        self.option_labels = option_labels or {}   # 順位の選択肢の見出し（値は変えない。survey_v7）
        self.items = spec["items"]
        self.comps: list[tuple[dict, list]] = []
        self.heads: list[tuple[dict, gr.Markdown]] = []   # 順位の質問の見出し（お題を差し込む）

    def build(self):
        for it in self.items:
            t = it["type"]
            if t == "likert":
                c = [gr.Radio(likert_choices(it["low"], it["high"]), label=fill(it["text"]),
                              elem_classes=["likert"])]
            elif t == "choice":
                c = [gr.Radio(it["options"], label=fill(it["text"]))]
            elif t == "text":
                c = [gr.Textbox(label=fill(it["text"]), lines=3)]
            elif t == "number":
                # 文字の欄にする（2026-11-27）。gr.Number は空でも「0」を出してしまう
                c = [gr.Textbox(label=fill(it["text"]), value="", lines=1, max_lines=1,
                                placeholder=it.get("placeholder", ""), elem_classes=["number-box"])]
            elif t == "rank":
                # 順位ごとの行（survey_v3）：「1位はどれ？」→「2位は？」の順に選ぶ。3×3 に並ぶ。
                # 保存の形は前と同じ {項目: "n位"}（collect で直す）
                opts = it.get("options", ["方法1", "方法2", "方法3"])
                self.heads.append((it, gr.Markdown(fill(it["text"]), elem_classes=["q-head"])))
                with gr.Column(elem_classes=["rank-grid"]):
                    choices = [(self.option_labels.get(o, o), o) for o in opts]
                c = [gr.Radio(choices, label=f"{i}位", elem_classes=["rank-row"])
                         for i in range(1, len(opts) + 1)]
            else:
                raise ValueError(f"未知の type: {t}")
            self.comps.append((it, c))

    def flat(self) -> list:
        return [x for _, c in self.comps for x in c]

    def head_comps(self) -> list:
        return [md for _, md in self.heads]

    def relabel(self, kw: str | None, n: int | None) -> list:
        """お題を差し込んだ label に更新し、値を空に戻す。出力の並びは flat() + head_comps()。"""
        out = []
        for it, c in self.comps:
            if it["type"] == "rank":
                out += [gr.update(value=None) for _ in c]
            else:
                out.append(gr.update(label=fill(it["text"], kw, n), value=None))
        return out + [fill(it["text"], kw, n) for it, _ in self.heads]

    def collect(self, values: list) -> tuple[dict, list[str]]:
        ans, missing, i = {}, [], 0
        for it, c in self.comps:
            v = values[i:i + len(c)]
            i += len(c)
            if it["type"] == "rank":
                # v は順位の順（1位に選んだ項目, 2位に選んだ項目, …）。保存は {項目: "n位"}
                opts = it.get("options", ["方法1", "方法2", "方法3"])
                by_item = {o: None for o in opts}
                for r, o in enumerate(v, start=1):
                    if o in by_item and by_item[o] is None:
                        by_item[o] = f"{r}位"
                ans[it["id"]] = by_item
                if any(o is None for o in v) or len(set(v)) != len(v):
                    missing.append(it["id"] + "（同じものを2つの順位に選んでいるか、未入力の順位があります）")
                continue
            val = v[0].strip() if isinstance(v[0], str) else v[0]
            if it["type"] == "likert" and val:
                val = int(val)
            if it["type"] == "number" and val not in (None, ""):
                lo, hi = it.get("min"), it.get("max")
                # 文字の欄で受ける（全角の数字・「歳」も許す）。数字でなければ通さない
                s = unicodedata.normalize("NFKC", str(val)).strip().rstrip("歳才").strip()
                if not re.fullmatch(r"\d+", s):
                    missing.append(f"{it['id']}（{lo}〜{hi} の数字で）")
                    ans[it["id"]] = val
                    continue
                val = int(s)
                if (lo is not None and val < lo) or (hi is not None and val > hi):
                    missing.append(f"{it['id']}（{lo}〜{hi} の数字で）")
            ans[it["id"]] = val
            if it.get("required", True) and val in (None, ""):
                missing.append(it["id"])
        return ans, missing


# ---------------------------------------------------------------- 実験者用の欄

def trial_note(k, n, cond, kw, sdir, r, pair, reason) -> str:
    L = [f"**試行{k}：方法{n} ＝ {cond}・{kw}**　" + (f"`{sdir}`" if sdir else "セッションがまだありません")]
    if r:
        pr = f"{r['played_ratio'] * 100:.0f}%" if r.get("played_ratio") is not None else "—"
        L.append(f"- 探した時間 {r['search_min']} 分／提示 {r['n_presented']} 個／聴いた割合 {pr}")
        if cond in ("P", "N"):
            L.append(f"- 右へ進むまでの引き直し {r['n_init_before_right']} 回／やり直し {r['n_restart']} 回"
                     f"（確認で取りやめ {r['n_restart_cancel']} 回）／世代を進めた {r['n_evolve']} 回")
            L.append(f"- 最終音の出どころ {r['final_class']}（{CLASS_LABEL.get(r['final_class'], '')}）"
                     f"／最初の出発点の系統のまま：{r['final_from_first_line']}")
        else:
            L.append(f"- 書き直した回数 {r['n_text_rounds']} 回")
        if r.get("warnings"):
            L.append(f"- ⚠ {r['warnings']}")
    if pair:
        L.append("- 2 ページ目：最初の音と最終音を並べる")
    elif reason:
        L.append(f"- 2 ページ目なし：{reason}")
    return "\n".join(L)


# ---------------------------------------------------------------- 画面

def build(pid_dir: Path, plan: Plan, items: dict, only: str | None = None) -> gr.Blocks:
    pid = pid_dir.name
    survey_dir = pid_dir / "survey"
    stages = [only] if only else plan.stages
    head_note = f"参加者 `{pid}`　順番 `{plan.order}`　お題 {'・'.join(plan.keywords)}"

    def save(stage: str, ctx: dict, answers: dict):
        survey_dir.mkdir(parents=True, exist_ok=True)
        rec = {"participant_id": pid, "stage": stage, "order": plan.order, "keywords": plan.keywords,
               "survey_version": SURVEY_VERSION,
               "saved_at": datetime.now().isoformat(), **(ctx or {}), "answers": answers}
        (survey_dir / f"{stage}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        with open(survey_dir / "survey_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # 1段階だけ出しているとき（試行スクリプトから）は、保存したらボタンを止める。
        # 試行スクリプトが保存に気づいて次の画面へ切り替える。二度押しで上書きしないように
        return DONE_MSG, gr.update(interactive=only is None)

    def fail(msg: str):
        return msg, gr.update()

    def check(sec_vals: list[tuple[Section, list]]) -> tuple[dict, str | None]:
        ans, miss = {}, []
        for sec, vals in sec_vals:
            a, m = sec.collect(vals)
            ans.update(a)
            miss += m
        return ans, ("未回答の質問があります：" + "、".join(miss)) if miss else None

    with gr.Blocks(title="アンケート", css=CSS, theme=gr.themes.Soft(), head=FOLLOW_HEAD,
                   js=EXCLUSIVE_AUDIO_JS) as demo:
        # 実験者用の欄（条件名・聴き比べの割り当てが出る）。参加者に出す1段階だけの画面（only）では
        # 欄ごと出さず、中身も空にする（閉じてあっても押せば開き、条件が見えてしまうため。2026-11-25）
        with gr.Accordion("実験者用（参加者には見せない）", open=False, elem_classes=["staff"],
                          visible=only is None):
            stage_sel = gr.Radio([(plan.label(s), s) for s in stages], value=stages[0], label="表示する段階",
                                 visible=only is None)
            staff_md = gr.Markdown(head_note if only is None else "")

        cols: dict[str, gr.Column] = {}
        refresh = []   # 段階を表示するときに中身を作り直す関数と、その出力

        # 事前・全体（中身は固定）
        for key, stage in (("pre", "pre"), ("overall", "overall")):
            if stage not in stages:
                continue
            with gr.Column(visible=stage == stages[0]) as cols[stage]:
                if items[key].get("recording_note"):
                    # 録画の確認（survey_v5）。事前アンケートだけに、目立つ枠で出す。最後の必須の質問 recording_checked と対
                    gr.Markdown(f"● {items[key]['recording_note']}", elem_classes=["recording-note"])
                if key == "pre" and items[key].get("volume_check") and VOLUME_CHECK_WAV.exists():
                    # 音量合わせ（survey_v3）：本番でいちばん大きく聞こえうる音（scripts/make_volume_check.py）
                    gr.Markdown(f"## {items[key]['title']}\n{items[key]['volume_check']}")
                    gr.Audio(value=str(VOLUME_CHECK_WAV), label="音量合わせの音", type="filepath",
                             interactive=False, show_download_button=False, elem_classes=["volume-check"])
                    gr.Markdown(items[key]["intro"])
                else:
                    gr.Markdown(f"## {items[key]['title']}\n{items[key]['intro']}")
                if key == "overall":
                    # 各方法の最終音（survey_v6。11-30 の決定を PILOT02 の後に実装）。S1・S2 は方法の番号で
                    # 答えるので、音も方法の番号で並べる（条件名は出さない）
                    gr.Markdown(items[key].get("finals_note", ""))
                    finals_auds = []
                    for b, kw in enumerate(plan.keywords, 1):
                        gr.Markdown(f"**「{kw}」で最終的に選んだ音**")
                        with gr.Row():
                            finals_auds += [gr.Audio(label=method_labels(plan.order)[f"方法{n}"], type="filepath",
                                                     interactive=False, show_download_button=False)
                                            for n in range(1, len(plan.order) + 1)]

                    def show_finals(auds=finals_auds):
                        rows = overall_finals(pid_dir, plan)
                        missing = [f"{kw}・方法{n}（{cond}）" for kw, n, cond, p in rows if not p]
                        note = head_note + ("　最終音がそろっていません：" + "、".join(missing) if missing else "")
                        return [note] + [str(resolve(p)) if p else None for _, _, _, p in rows]
                    refresh.append((stage, show_finals, [staff_md] + finals_auds))
                spec = items[key]
                if key == "overall":
                    # S3a の {a}・{b}：選ぶ方法 2 つの方法の番号（survey_v9）
                    a_, b_ = select_positions(plan.order)
                    spec = {**spec, "items": [{**it, "text": it["text"].replace("{a}", str(a_)).replace("{b}", str(b_))}
                                              for it in spec["items"]]}
                sec = Section(spec, method_labels(plan.order) if key == "overall" else None)
                sec.build()
                btn = gr.Button("回答を保存する", variant="primary")
                status = gr.Markdown(elem_classes=["status-line"])

            def fn(*vals, sec=sec, stage=stage):
                ans, err = check([(sec, list(vals))])
                return fail(err) if err else save(stage, {}, ans)
            btn.click(fn, sec.flat(), [status, btn])

        # 各試行の後
        for stage in [s for s in stages if s.startswith("trial")]:
            k, b, kw, n, cond = plan.trial(int(stage[5:]))
            # survey_v9（2026-12-15）：1 ページ目で最終音だけを聴いて Q1〜Q_free に答え、2 ページ目で最初の音と
            # 最終音を名前を付けて並べ、最初の音の近さと好みに答える。Q1 を比べる前に答えるため、2 ページ目へ
            # 進んだら 1 ページ目は隠す（戻らない）。2 ページ目がないとき（最終音＝最初の音など）は、
            # 1 ページ目のボタンが「次へ」ではなく「回答を保存する」になる
            with gr.Column(visible=stage == stages[0]) as cols[stage]:
                head = gr.Markdown()
                with gr.Group() as cond_box:
                    final_aud = gr.Audio(label="最終的に選んだ音", type="filepath", interactive=False,
                                         show_download_button=False)
                    sec = Section(items["condition"])
                    sec.build()
                    next_btn = gr.Button("次へ", variant="primary", visible=False)
                    btn = gr.Button("回答を保存する", variant="primary")
                    status = gr.Markdown(elem_classes=["status-line"])
                with gr.Group(visible=False) as first_box:
                    gr.Markdown(f"### {items['first']['title']}\n{items['first']['intro']}")
                    with gr.Row():
                        aud_first = gr.Audio(label="最初の音", type="filepath", interactive=False,
                                             show_download_button=False)
                        aud_final2 = gr.Audio(label="最終的に選んだ音", type="filepath", interactive=False,
                                              show_download_button=False)
                    fs = Section(items["first"])
                    fs.build()
                    btn2 = gr.Button("回答を保存する", variant="primary")
                    status2 = gr.Markdown(elem_classes=["status-line"])
                ctx = gr.State({})

            def show(k=k, b=b, kw=kw, n=n, cond=cond, sec=sec, fs=fs):
                sdir = find_session(pid_dir, cond, kw)
                r = summarize_session(sdir) if sdir else None
                pair, reason, same = first_final(sdir) if sdir else (None, "", False)
                c = {"trial": k, "block": b, "position": n, "condition": cond, "task_keyword": kw,
                     "session": str(sdir) if sdir else None, "first_pair": pair,
                     "first_skipped_reason": reason or None, "final_is_first": same}
                head = (f"## {fill(items['condition']['title'], kw, n)}\n{items['condition']['intro']}  \n"
                        f"お題：**{kw}**")
                final = str(resolve(r["final_audio"])) if r and r.get("final_audio") else None
                has2 = pair is not None
                return ([trial_note(k, n, cond, kw, sdir, r, pair, reason), head, gr.update(visible=True), final,
                         gr.update(visible=has2), gr.update(visible=not has2), "",
                         gr.update(visible=False), str(resolve(pair["first"])) if pair else None,
                         str(resolve(pair["final"])) if pair else None, "", c]
                        + sec.relabel(kw, n) + fs.relabel(kw, n))
            refresh.append((stage, show, [staff_md, head, cond_box, final_aud, next_btn, btn, status,
                                          first_box, aud_first, aud_final2, status2, ctx]
                            + sec.flat() + sec.head_comps() + fs.flat() + fs.head_comps()))

            def go_next(*vals, sec=sec):
                """1 ページ目 → 2 ページ目。1 ページ目の答えがそろってから進む。"""
                _ans, err = check([(sec, list(vals))])
                if err:
                    return err, gr.update(), gr.update()
                return "", gr.update(visible=False), gr.update(visible=True)
            next_btn.click(go_next, sec.flat(), [status, cond_box, first_box])

            def fn(c, *vals, sec=sec, stage=stage):
                """2 ページ目がないときの保存（1 ページ目だけ）。"""
                if not c:
                    return fail("（実験者へ）段階を選び直してください")
                ans, err = check([(sec, list(vals))])
                return fail(err) if err else save(stage, c, ans)
            btn.click(fn, [ctx] + sec.flat(), [status, btn])

            def fn2(c, *vals, sec=sec, fs=fs, stage=stage):
                """2 ページ目の保存（1 ページ目の答えと合わせて 1 つのファイルにする）。"""
                if not c:
                    return fail("（実験者へ）段階を選び直してください")
                nc = len(sec.flat())
                ans, err = check([(sec, list(vals[:nc])), (fs, list(vals[nc:]))])
                return fail(err) if err else save(stage, c, ans)
            btn2.click(fn2, [ctx] + sec.flat() + fs.flat(), [status2, btn2])

        # お題ごとの3つの音の聴き比べ
        for stage in [s for s in stages if s.startswith("block")]:
            b = int(stage[5:])
            kw = plan.keywords[b - 1]
            with gr.Column(visible=stage == stages[0]) as cols[stage]:
                head = gr.Markdown()
                with gr.Row():
                    auds = [gr.Audio(label=x, type="filepath", interactive=False, show_download_button=False)
                            for x in BLOCK_LABELS]
                sec = Section(items["block"])
                sec.build()
                btn = gr.Button("回答を保存する", variant="primary")
                status = gr.Markdown(elem_classes=["status-line"])
                ctx = gr.State({})
                warned = gr.State(False)

            def show(b=b, kw=kw, sec=sec):
                asg, missing = block_assignment(pid_dir, plan, b)
                head = f"## {fill(items['block']['title'], kw)}\n{fill(items['block']['intro'], kw)}"
                if missing:
                    note = f"**聴き比べ（{kw}）**：そろっていません — " + "、".join(missing)
                    return [note, head + "\n\n（準備中です。実験者に声をかけてください）"] + [None] * 3 \
                        + ["", {}, False] + sec.relabel(kw, None)
                note = (f"**聴き比べ（{kw}）**　" + "／".join(f"{x}＝{asg[x]['condition']}" for x in BLOCK_LABELS)
                        + "（参加者には伏せる）")
                c = {"block": b, "task_keyword": kw,
                     "assignment": {x: asg[x]["condition"] for x in BLOCK_LABELS},
                     "audio": {x: asg[x]["audio"] for x in BLOCK_LABELS}}
                return ([note, head] + [str(resolve(asg[x]["audio"])) for x in BLOCK_LABELS] + ["", c, False]
                        + sec.relabel(kw, None))
            refresh.append((stage, show, [staff_md, head] + auds + [status, ctx, warned]
                            + sec.flat() + sec.head_comps()))

            def fn(c, was_warned, *vals, sec=sec, stage=stage):
                if not c:
                    return (*fail("（実験者へ）3つの音がそろっていません"), was_warned)
                ans, err = check([(sec, list(vals))])
                if err:
                    return (*fail(err), was_warned)
                return (*save(stage, c, ans), was_warned)
            btn.click(fn, [ctx, warned] + sec.flat(), [status, btn, warned])

        # ---- 段階の切り替え ----
        col_list = [cols[s] for s in stages]
        all_outs = list(col_list) + [staff_md]
        slots = {}
        for stage, f, outs in refresh:
            slots[stage] = (f, outs, len(all_outs))
            all_outs += [o for o in outs if o is not staff_md]

        def on_stage(stage):
            ups = [gr.update(visible=(s == stage)) for s in stages]
            note = head_note
            rest = [gr.update()] * (len(all_outs) - len(stages) - 1)
            if stage in slots:
                f, outs, start = slots[stage]
                vals = f()
                note = vals[0]
                body = vals[1:]
                rest[start - len(stages) - 1:start - len(stages) - 1 + len(body)] = body
            if only:
                note = ""          # 参加者の画面には条件名・割り当てを送らない
            return ups + [note] + rest

        stage_sel.change(on_stage, stage_sel, all_outs)
        demo.load(on_stage, stage_sel, all_outs)
    return demo


def main() -> int:
    ap = argparse.ArgumentParser(description="ユーザスタディのアンケート画面")
    ap.add_argument("--pid_dir", type=Path, required=True, help="参加者フォルダ（P/N/T のセッションが入る）")
    ap.add_argument("--order", required=True, help="方法の順番（例 PNT）。方法1〜3に対応し、どのお題でも同じ")
    ap.add_argument("--keywords", default=DEFAULT_KEYWORDS, help="お題（実施順、カンマ区切り。1つでもよい）")
    ap.add_argument("--stage", help="この段階だけを出す（pre, trial1.., block1.., overall, done）")
    ap.add_argument("--items", type=Path, default=Path(__file__).resolve().parent / "survey_items.yaml")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--defer_launch", action="store_true",
                    help="読み込みだけ済ませ、標準入力に 1 行（合図）が来てから画面を作って開く。"
                         "run_self_trial.py が前の段階の間に用意しておくのに使う（2026-12-18）。"
                         "画面は合図の後に作るので、直前の試行の結果も読める")
    a = ap.parse_args()
    if a.defer_launch:
        print("READY：読み込みを終えました。合図を待っています", flush=True)
        if not sys.stdin.readline():
            print("合図が来ないまま標準入力が閉じたので、終わります", flush=True)
            return 0
        print("GO：画面を作って開けます", flush=True)
    order = a.order.upper()
    if sorted(order) != ["N", "P", "T"]:
        ap.error("--order は P・N・T の並べ替えにしてください")
    keywords = [k.strip() for k in a.keywords.split(",") if k.strip()]
    plan = Plan(order, keywords)
    if a.stage == "done":
        with gr.Blocks(title="アンケート", css=CSS, theme=gr.themes.Soft(), head=FOLLOW_HEAD,
                   js=EXCLUSIVE_AUDIO_JS) as demo:
            gr.Markdown(END_MSG)
        demo.launch(server_port=a.port, server_name="0.0.0.0", show_api=False)
        return 0
    if a.stage and a.stage not in plan.stages:
        ap.error(f"--stage は {', '.join(plan.stages)} のどれか")
    items = yaml.safe_load(open(a.items, encoding="utf-8"))
    demo = build(a.pid_dir.resolve(), plan, items, only=a.stage)
    demo.launch(server_port=a.port, server_name="0.0.0.0", show_api=False,
                allowed_paths=[str(ROOT / "output"), str(a.pid_dir.resolve())])
    return 0


if __name__ == "__main__":
    sys.exit(main())
