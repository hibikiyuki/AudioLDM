#!/usr/bin/env python3
"""アンケート画面（study_survey.py）と試行スクリプト（run_self_trial.py）の段取りのテスト。

GPU もブラウザも使わない。自己試行のログがあればそれを写して、2つのお題×3方法のセッションを作って確かめる。
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import run_self_trial as rst  # noqa: E402
import study_survey as ss  # noqa: E402

KW = ["元気の出る曲", "しっとりする曲"]
fails = 0


def ok(cond: bool, msg: str) -> None:
    global fails
    print(("  ✅ " if cond else "  ❌ ") + msg)
    fails += not cond


print("[1] 段階の並び")
plan = ss.Plan("NTP", KW)
ok(plan.stages == ["pre", "trial1", "trial2", "trial3", "block1", "trial4", "trial5", "trial6", "block2", "overall"],
   f"2つのお題：{plan.stages}")
ok(plan.trial(4) == (4, 2, KW[1], 1, "N"), "試行4 はお題2・方法1・N（方法の順番はお題が変わっても同じ）")
one = ss.Plan("PNT", KW[:1])
ok(one.stages == ["pre", "trial1", "trial2", "trial3", "block1", "overall"], "お題1つ：3試行＋聴き比べ1回")
rp = rst.make_plan("NTP", KW, None)
ok([(k, kw, lab, c) for k, _, kw, lab, c in rp] == [(t[0], t[2], f"方法{t[3]}", t[4]) for t in plan.trials],
   "試行スクリプトとアンケート画面で、試行番号・お題・方法名・条件が一致")
ok([p[4] for p in rst.make_plan("PNT", KW, "T")] == ["T", "T"], "--only T はお題ごとに1回ずつ")

print("[2] お題ごとのセッションと、3つの音の割り当て")
src = ROOT / "output" / "iec_self_trial" / "SELF_20261117_0136"
if not all((src / c).exists() for c in "PNT"):
    print("  （自己試行のログがないので飛ばす）")
else:
    with tempfile.TemporaryDirectory() as td:
        pid = Path(td) / "DEMO"
        for c in "PNT":
            s = sorted((src / c).glob("session_*"))[-1]
            for i, kw in enumerate(KW):
                d = pid / c / f"{s.name}{i}"
                shutil.copytree(s, d)
                m = json.load(open(d / "session_meta.json", encoding="utf-8"))
                m["task_keyword"] = kw
                json.dump(m, open(d / "session_meta.json", "w", encoding="utf-8"), ensure_ascii=False)
        p2 = ss.Plan("PNT", KW)
        s1, s2 = ss.find_session(pid, "P", KW[0]), ss.find_session(pid, "P", KW[1])
        ok(s1 is not None and s2 is not None and s1 != s2, "同じ方法でも、お題ごとに別のセッションを引く")
        ok(ss.find_session(pid, "P", "癒やされる曲") is None, "やっていないお題は None")
        asg, missing = ss.block_assignment(pid, p2, 1)
        ok(not missing and sorted(asg[x]["condition"] for x in ss.BLOCK_LABELS) == ["N", "P", "T"],
           f"X・Y・Z に P・N・T が1つずつ：{ {x: asg[x]['condition'] for x in ss.BLOCK_LABELS} }")
        again, _ = ss.block_assignment(pid, p2, 1)
        ok({x: again[x]["condition"] for x in ss.BLOCK_LABELS} == {x: asg[x]["condition"] for x in ss.BLOCK_LABELS},
           "2回目も同じ割り当て（保存したものを読む）")
        ok((pid / "survey" / "block1_assignment.json").exists(), "割り当てを survey/ に保存")
        shutil.rmtree(ss.find_session(pid, "T", KW[1]))
        _, missing2 = ss.block_assignment(pid, p2, 2)
        ok(any(m.startswith("T") for m in missing2), f"足りない方法があれば並べない：{missing2}")

print("[3] 質問の設定ファイル")
import yaml  # noqa: E402
items = yaml.safe_load(open(ROOT / "scripts" / "survey_items.yaml", encoding="utf-8"))
ok(all(k in items for k in ("pre", "condition", "ab", "block", "overall")), "5つの節がそろっている")
ids = [it["id"] for sec in items.values() for it in sec["items"]]
ok(len(ids) == len(set(ids)), "質問の id が重複していない")
words = ("進化", "提案", "選択非反映", "テキスト手打ち", "IEC", "c*", "N ", "P ")
txt = json.dumps(items, ensure_ascii=False)
ok(not any(w in txt for w in words), "参加者に見せる文に、条件名・専門用語が出ない")
age = next(it for it in items["pre"]["items"] if it["id"] == "age")
ok(age["type"] == "number", "年齢は数字で聞く")
ok("個人が特定できない" in items["pre"]["intro"], "事前アンケートの冒頭に、データの扱いの前置きがある")
pre = {it["id"]: it for it in items["pre"]["items"]}
ok("prompt_ai" in pre, "文章で AI に指示する経験を聞く（T の得手不得手の説明に使う）")
ok("今も続けている" in pre["instrument"]["options"], "楽器・歌は、今も続けているかを分ける")
ok(len(pre["listen_freq"]["options"]) == 4, "聴く頻度は、毎日聴く人を時間で分ける")
rec = items["pre"]["items"][-1]
ok(rec["id"] == "recording_checked" and rec["options"] == ["確かめた"] and rec.get("required", True),
   "事前アンケートの最後は録画の確認（必須、選択肢は「確かめた」だけ。survey_v5）")
import gradio as gr  # noqa: E402
with gr.Blocks():
    _sec_rec = ss.Section({"items": [rec]})
    _sec_rec.build()
ok(_sec_rec.collect([None])[1] == ["recording_checked"], "録画の確認を選ばないと保存できない")
ok(_sec_rec.collect(["確かめた"])[0] == {"recording_checked": "確かめた"}, "選べば保存に入る")

print("[4] 数字の質問")
import gradio as gr  # noqa: E402
with gr.Blocks():
    sec = ss.Section({"items": [age]})
    sec.build()
ok(sec.collect([25])[0] == {"age": 25} and not sec.collect([25])[1], "25 は通る")
ok(sec.collect([None])[1] == ["age"], "空欄は未回答")
ok(sec.collect([5])[1] and "15〜99" in sec.collect([5])[1][0], "範囲の外は通さない")
ok(sec.collect(["２３歳"])[0] == {"age": 23} and not sec.collect(["２３歳"])[1], "全角の数字・「歳」も通す")
ok(sec.collect(["にじゅう"])[1], "数字でなければ通さない")
ok(sec.collect([""])[1] == ["age"], "空の文字は未回答")
ok(isinstance(sec.comps[0][1][0], gr.Textbox) and sec.comps[0][1][0].value == "",
   "年齢の欄は最初から空（gr.Number は空でも 0 を出すので使わない）")

print("[5] 1〜7 の選択肢・向き・食い違いの確認（survey_v2）")
ch = ss.likert_choices("まったく近くない", "とても近い")
ok([v for _, v in ch] == [str(i) for i in range(1, 8)], "値は 1〜7 のまま（集計は変わらない）")
ok("まったく近くない" in ch[0][0] and ss.LIKERT_MID in ch[3][0] and "とても近い" in ch[6][0],
   "1・4・7 の下に言葉を出す")
q = {it["id"]: it for it in items["condition"]["items"]}
ok("Q5" not in q and "Q5_ease" in q and "楽" in q["Q5_ease"]["high"],
   "負担の質問は「楽だったか」に向きをそろえ、旧 Q5 と id を分ける")
ok(all(it["type"] != "likert" or "負担" not in it["high"] for sec in items.values() for it in sec["items"]),
   "7 が悪い側になる質問がない")
ok(ss.rank_score_conflicts({"X": 1, "Y": 2, "Z": 3}, {"X": 3, "Y": 5, "Z": 2}) == [("X", "Y")],
   "順位は上なのに評価が低い組を見つける")
ok(not ss.rank_score_conflicts({"X": 1, "Y": 2, "Z": 3}, {"X": 5, "Y": 5, "Z": 2}),
   "評価が同じなら食い違いとしない")
with gr.Blocks():
    sec5 = ss.Section({"items": [q["Q1"]]})
    sec5.build()
ok(sec5.collect(["6"])[0] == {"Q1": 6}, "選んだ値は数字で保存される")

print("[5b] 順位は順位ごとの行で選ぶ（survey_v3、3×3）")
brank = {it["id"]: it for it in items["block"]["items"]}["B_rank"]
with gr.Blocks():
    secr = ss.Section({"items": [brank]})
    secr.build()
radios = secr.comps[0][1]
ok([r.label for r in radios] == ["1位", "2位", "3位"] and all(r.choices == [("X", "X"), ("Y", "Y"), ("Z", "Z")]
                                                            for r in radios),
   "行が 1位・2位・3位、各行で X・Y・Z から選ぶ")
ans, miss = secr.collect(["Y", "X", "Z"])
ok(ans == {"B_rank": {"X": "2位", "Y": "1位", "Z": "3位"}} and not miss,
   "保存の形は v2 と同じ {項目: n位}（1位に Y → Y が 1位）")
ok(secr.collect(["Y", "Y", "Z"])[1], "同じものを2つの順位に選ぶと通さない")
ok(secr.collect(["Y", None, "Z"])[1], "未入力の順位があると通さない")
ok(ss.SURVEY_VERSION == "survey_v5", "版を上げた")
ok("録画" in items["pre"].get("recording_note", "")
   and not any(items[k].get("recording_note") for k in items if k != "pre"),
   "録画の確認の枠は事前アンケートだけに出す（survey_v5）")
ok("currentTime = 0" in ss.EXCLUSIVE_AUDIO_JS, "アンケートでも1つずつ鳴らし、止めた音は頭から")
import numpy as np  # noqa: E402
import soundfile as _sf  # noqa: E402
_vc, _sr = _sf.read(ss.VOLUME_CHECK_WAV)
ok(bool(items["pre"].get("volume_check")) and ss.VOLUME_CHECK_WAV.exists(),
   "事前アンケートの最初に音量合わせの音を出す")
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("present_level", ss.ROOT / "audioldm" / "present_level.py")
_lv = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_lv)
ok(abs(_lv.a_weight_db(_vc, _sr) - _lv.PRESENT_A_CAP_DB) < 0.05 and _lv.rms_db(_vc) <= _lv.PRESENT_RMS_CAP_DBFS
   and 20 * np.log10(np.abs(_vc).max()) < -1.0,
   "音量合わせの音は、本番の上限（A 特性 −16）ちょうどで、RMS も上限の内、割れていない")

print("[6] 参加者の画面に実験者用の欄を出さない")
with tempfile.TemporaryDirectory() as td:
    pid = Path(td) / "DEMO"
    pid.mkdir()
    demo_one = ss.build(pid, ss.Plan("PNT", KW), items, only="pre")
    demo_all = ss.build(pid, ss.Plan("PNT", KW), items, only=None)
    acc = lambda d: [b for b in d.blocks.values() if isinstance(b, gr.Accordion)]  # noqa: E731
    ok(all(a.visible is False for a in acc(demo_one)), "1段階だけの画面（参加者用）では隠す")
    ok(any(a.visible is not False for a in acc(demo_all)), "段階を切り替える画面（実験者用）では出す")
    staff = [b for b in demo_one.blocks.values() if isinstance(b, gr.Markdown) and b.value and "順番" in b.value]
    ok(not staff, "参加者用の画面には、順番などの中身も送らない")
    md = lambda d: [b.value for b in d.blocks.values() if isinstance(b, gr.Markdown) and b.value]  # noqa: E731
    ok(md(demo_one)[0].startswith("● ") and "録画" in md(demo_one)[0],
       "事前アンケートの画面では、録画の確認がいちばん上に出る（survey_v5）")
    demo_t1 = ss.build(pid, ss.Plan("PNT", KW), items, only="trial1")
    ok(not any("録画" in v for v in md(demo_t1)), "試行の後のアンケートには録画の確認を出さない")

print()
print("✅ 全て成功" if not fails else f"❌ {fails} 件失敗")
sys.exit(1 if fails else 0)
