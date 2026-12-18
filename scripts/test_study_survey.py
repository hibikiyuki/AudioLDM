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

KW = ["楽しい曲", "悲しい曲"]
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
        ok(ss.find_session(pid, "P", "かっこいい曲") is None, "やっていないお題は None")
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
ok(all(k in items for k in ("pre", "condition", "first", "block", "overall")) and "ab" not in items,
   "5つの節がそろっている（A・B の節は 2 ページ目の first に替えた。survey_v9）")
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
ok(pre["listen_freq"]["options"] == ["ほとんど聴かない", "30分未満", "30分〜1時間", "1〜2時間", "2時間以上"]
   and "1日" in pre["listen_freq"]["text"], "聴く量は 1 日あたりの時間で聞く（頻度と時間を混ぜない。survey_v8）")
ok(pre["music_ai"]["options"] == ["使ったことがない", "1〜2回", "3〜9回", "10回以上"],
   "音楽生成 AI は回数で区切り、境目が重ならない（survey_v8）")
ok(pre["prompt_ai"]["options"] == ["使ったことがない", "月に数回以下", "週に数回", "ほぼ毎日"],
   "文章・画像の AI は頻度で区切る（「よく使う」に集まらない。survey_v8）")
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

print("[5] 1〜7 の選択肢・向き（survey_v2）。二択と順位は削った（survey_v7）")
ch = ss.likert_choices("まったく近くない", "とても近い")
ok([v for _, v in ch] == [str(i) for i in range(1, 8)], "値は 1〜7 のまま（集計は変わらない）")
ok("まったく近くない" in ch[0][0] and ss.LIKERT_MID in ch[3][0] and "とても近い" in ch[6][0],
   "1・4・7 の下に言葉を出す")
q = {it["id"]: it for it in items["condition"]["items"]}
ok("Q5" not in q and "Q5_ease" in q and "楽" in q["Q5_ease"]["high"],
   "負担の質問は「楽だったか」に向きをそろえ、旧 Q5 と id を分ける")
ok(all(it["type"] != "likert" or "負担" not in it["high"] for sec in items.values() for it in sec["items"]),
   "7 が悪い側になる質問がない")
ok([it["id"] for it in items["condition"]["items"]] == ["Q1", "Q2", "Q3", "Q6", "Q7", "Q5_ease", "Q4", "Q_free"],
   "1 ページ目は Q1・Q2・Q3・Q6・Q7・Q5・Q4・自由記述の順（survey_v9）")
ok(q["Q6"]["type"] == q["Q7"]["type"] == "likert" and "細かな違い" in q["Q6"]["text"]
   and "イメージ" in q["Q7"]["text"], "Q6（細かな違い）・Q7（イメージがはっきりしたか）を足した")
ok(not q["Q_free"].get("required", True), "自由記述は任意のまま")
fi = {it["id"]: it for it in items["first"]["items"]}
ok(list(fi) == ["R_first", "R_first_pref"] and all(it["type"] == "likert" for it in fi.values()),
   "2 ページ目は最初の音の近さ R_first と好み R_first_pref（ゼミ (11) で好みを足した）")
ok(fi["R_first"]["low"] == q["Q1"]["low"] and fi["R_first"]["high"] == q["Q1"]["high"]
   and fi["R_first_pref"]["low"] == q["Q2"]["low"] and fi["R_first_pref"]["high"] == q["Q2"]["high"],
   "最初の音の近さ・好みは Q1・Q2 と同じ尺度（伸び＝Q1 − R_first、Q2 − R_first_pref）")
ok(fi["R_first"]["text"].startswith("最初の音は") and fi["R_first_pref"]["text"].startswith("最初の音は"),
   "2 ページ目は最初の音だけを問う（最終音は 1 ページ目で答えた）")
ok([it["id"] for it in items["block"]["items"]] == ["B_X", "B_Y", "B_Z"],
   "3 つの音の聴き比べは 7 件法の B_X・B_Y・B_Z だけ（順位の B_rank は削った）")
ok(not hasattr(ss, "rank_score_conflicts") and not hasattr(ss, "CONFLICT_AB_MSG"),
   "食い違いの確認の文はなくなった")
with gr.Blocks():
    sec5 = ss.Section({"items": [q["Q1"]]})
    sec5.build()
ok(sec5.collect(["6"])[0] == {"Q1": 6}, "選んだ値は数字で保存される")

print("[5b] 順位は順位ごとの行で選ぶ（survey_v3、3×3）。方法の番号に種類を添える（survey_v7）")
s1 = {it["id"]: it for it in items["overall"]["items"]}["S1"]
ok(ss.method_labels("NTP") == {"方法1": "方法1（選ぶ方法）", "方法2": "方法2（文字で書く方法）",
                               "方法3": "方法3（選ぶ方法）"},
   "P と N はどちらも「選ぶ方法」、T は「文字で書く方法」")
with gr.Blocks():
    secr = ss.Section({"items": [s1]}, ss.method_labels("NTP"))
    secr.build()
radios = secr.comps[0][1]
ok([r.label for r in radios] == ["1位", "2位", "3位"]
   and all(r.choices == [("方法1（選ぶ方法）", "方法1"), ("方法2（文字で書く方法）", "方法2"),
                         ("方法3（選ぶ方法）", "方法3")] for r in radios),
   "行が 1位・2位・3位、各行で方法を選ぶ。見出しに種類を添え、値は番号のまま")
ans, miss = secr.collect(["方法2", "方法1", "方法3"])
ok(ans == {"S1": {"方法1": "2位", "方法2": "1位", "方法3": "3位"}} and not miss,
   "保存の形は v2 と同じ {項目: n位}（1位に方法2 → 方法2 が 1位）")
ok(secr.collect(["方法2", "方法2", "方法3"])[1], "同じものを2つの順位に選ぶと通さない")
ok(secr.collect(["方法2", None, "方法3"])[1], "未入力の順位があると通さない")
ok(ss.SURVEY_VERSION == "survey_v10", "版を上げた")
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

print("[5c] 全体の S3a（survey_v9。S3b は survey_v10 で削った）")
ov = {it["id"]: it for it in items["overall"]["items"]}
ok(list(ov) == ["S1", "S2", "S3a"], "全体は S1・S2・S3a の順（S3b の自由記述はない）")
ok(ov["S3a"]["type"] == "choice" and ov["S3a"]["options"] == ["感じた", "感じなかった", "わからない"]
   and ov["S3a"].get("required", True), "S3a は選択肢 3 つ・必須")
ok(not any(it["type"] == "text" for it in items["overall"]["items"]), "全体に自由記述はない（survey_v10）")
ok("反映" not in json.dumps(items["overall"], ensure_ascii=False), "全体の文に「反映」を使わない")
ok(ss.select_positions("NTP") == (1, 3) and ss.select_positions("TPN") == (2, 3)
   and ss.select_positions("PNT") == (1, 2), "選ぶ方法の番号は P・N の位置（小さい順）")
with tempfile.TemporaryDirectory() as td:
    pid = Path(td) / "DEMO"
    pid.mkdir()
    d_ov = ss.build(pid, ss.Plan("NTP", KW), items, only="overall")
    labels = [b.label for b in d_ov.blocks.values() if isinstance(b, (gr.Radio, gr.Textbox)) and b.label]
    ok(any(l.startswith("方法1と方法3は、どちらも選ぶ方法でした") for l in labels),
       "順番 NTP なら S3a は「方法1と方法3は…」")
    ok(not any("{a}" in l or "{b}" in l for l in labels), "{a}・{b} が残らない")

print("[5d] 試行ごとの 2 ページ（survey_v9）")
with tempfile.TemporaryDirectory() as td:
    pid = Path(td) / "DEMO"
    pid.mkdir()
    d_t = ss.build(pid, ss.Plan("PNT", KW), items, only="trial1")
    auds = [b.label for b in d_t.blocks.values() if isinstance(b, gr.Audio)]
    ok(auds == ["最終的に選んだ音", "最初の音", "最終的に選んだ音"],
       "1 ページ目は最終音だけ、2 ページ目は最初の音と最終音を名前付きで並べる（A・B はない）")
    btns = [b.value for b in d_t.blocks.values() if isinstance(b, gr.Button)]
    ok(btns == ["次へ", "回答を保存する", "回答を保存する"], "1 ページ目に「次へ」と保存、2 ページ目に保存")
    groups = [b for b in d_t.blocks.values() if isinstance(b, gr.Group)]
    ok(len(groups) == 2 and groups[1].visible is False, "2 ページ目は最初は隠れている")
_orig_ap = ss.assign_pair
try:
    ss.assign_pair = lambda sdir, first_is_a=None: ({"A": "first.wav", "B": "final.wav", "first_is": "A"}, "", True)
    ok(ss.first_final(Path("x")) == ({"first": "first.wav", "final": "final.wav"}, "", False),
       "最初の音と最終音がそろえば 2 ページ目に並べる")
    ss.assign_pair = lambda sdir, first_is_a=None: (None, "最終音は最初に選んだ音そのものです", True)
    ok(ss.first_final(Path("x"))[0] is None and ss.first_final(Path("x"))[2] is True,
       "最終音＝最初の音なら 2 ページ目を出さず、そのことを残す")
    ss.assign_pair = lambda sdir, first_is_a=None: (None, "最終音が確定されていません", False)
    ok(ss.first_final(Path("x"))[2] is False, "記録がないときは「最終音＝最初の音」としない")
finally:
    ss.assign_pair = _orig_ap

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

print("[7] 全体のアンケートに各方法の最終音を並べる（survey_v6）")
with tempfile.TemporaryDirectory() as td:
    pid = Path(td) / "DEMO"
    pid.mkdir()
    plan_ntp = ss.Plan("NTP", KW)
    demo_ov = ss.build(pid, plan_ntp, items, only="overall")
    auds = [b for b in demo_ov.blocks.values() if isinstance(b, gr.Audio)]
    ok([a.label for a in auds] == ["方法1（選ぶ方法）", "方法2（文字で書く方法）", "方法3（選ぶ方法）"] * len(KW),
       "お題ごとに、方法1〜3 の番号と種類で音を出す（survey_v7。条件名は出さない）")
    ok(not any(c in (a.label or "") for a in auds for c in "PNT"), "音のラベルに条件名がない")
    ranks = [b for b in demo_ov.blocks.values() if isinstance(b, gr.Radio) and b.label in ("1位", "2位", "3位")]
    ok(ranks and all(("方法2（文字で書く方法）", "方法2") in r.choices for r in ranks),
       "全体の順位の選択肢にも種類を添える")
    ok(bool(items["overall"].get("finals_note")), "最終音の前に一文を出す")
    _orig = (ss.find_session, ss.summarize_session)
    ss.find_session = lambda d, cond, kw: (Path(f"/s/{cond}/{kw}") if not (cond == "T" and kw == KW[1]) else None)
    ss.summarize_session = lambda s: {"final_audio": f"{s}/final.wav"}
    try:
        rows = ss.overall_finals(pid, plan_ntp)
    finally:
        ss.find_session, ss.summarize_session = _orig
    ok([(kw, n, c) for kw, n, c, _ in rows] == [(kw, n, c) for kw in KW for n, c in enumerate("NTP", 1)],
       "並びはお題の順、その中は方法1〜3（順番 NTP なら 方法1＝N）")
    ok(rows[0][3] == f"/s/N/{KW[0]}/final.wav" and rows[4][3] is None,
       "セッションのない方法は空にする（落ちない）")
    ok(all(p is None for *_, p in ss.overall_finals(pid, plan_ntp)), "セッションがまだ無くても落ちない")

print()
print("✅ 全て成功" if not fails else f"❌ {fails} 件失敗")
sys.exit(1 if fails else 0)
