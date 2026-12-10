"""実験用画面（audioldm/study_ui.py）の検証（モデル不要）。

確かめること:
  [1] 参加者が設定を変えられる部品・実験に関係ない部品が画面にない
      （スライダー・折りたたみ・プルダウン・seed 欄・長尺生成・ダウンロードボタンなど）
  [2] 画面の文言に専門用語・手法名が出ない
  [3] P と N で、同じ操作をしたときの表示（状況欄・残した音の一覧）が完全に同じ
  [4] P と N の違いはログにだけ残る（持ち帰りで c* を変えたか、第2段階の設定）
  [5] 左右の切り替え：左を出し直すと右は片づく。左へ戻っても右は残り、右を続けられる（study_v15）
  [6] T：生成・残す・決める がログに残る
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from audioldm.study_ui import (BACK_LABEL, GEN_LABEL, LEFT_TITLE, MSG, NEXT_LABEL, RIGHT_TITLE,  # noqa: E402
                               START_LABEL, STUDY_EVOLVE, UI_VERSION, create_study_interface)
from test_exp5_interaction_log import make_interface  # noqa: E402
from test_iec_final_and_autosave import StubSystem  # noqa: E402

FORBIDDEN = ["x_T", "CLAP", "IEC", "embedding", "世代", "ガチャ", "AudioLDM", "MusicLDM",
             "c*", "進化", "seed", "プロンプト", "個体", "注入", "エリート", "GA", "α"]
# study_v15 で替えた名前と、画面で使わないと決めた言葉（「乱数」はシードや右の乱数とも読める、「ノイズ」は雑音と
# 聞こえる、「出発点」は「初期値」と同じく「はじまり」を指す。反映・学習・もとに は P と N の違いを示唆する）
WORDING_OLD = ["左に戻る", "この音で右へ", "出発点", "選んで次へ", "乱数", "ノイズ", "シード", "反映", "学習", "もとに"]
NOT_ALLOWED_TYPES = (gr.Slider, gr.Accordion, gr.Dropdown, gr.Number, gr.Checkbox,
                     gr.CheckboxGroup, gr.File, gr.JSON, gr.Dataframe)


def make(tmp: str, cond: str):
    itf = make_interface(tmp)
    itf.iec_system = StubSystem()
    feedback = cond != "N"
    itf.selection_feedback = feedback
    itf.anchor_follow = 0.6 if feedback else 0.0
    itf.session_meta = {"condition": cond, "selection_feedback": feedback,
                        "participant_id": "TEST", "population_size": 6}
    mode = "text_baseline" if cond == "T" else "two_axis"
    demo, ctrl = create_study_interface(mode, population_size=6, method_label="方法A",
                                        task_keyword="元気", interface=itf)
    return demo, ctrl, itf


def texts_of(demo: gr.Blocks) -> list:
    out = [demo.title or ""]
    for b in demo.blocks.values():
        for attr in ("label", "value", "placeholder", "info"):
            v = getattr(b, attr, None)
            if isinstance(v, str):
                out.append(v)
    return out


def main() -> int:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        print(f"  {'✅' if cond else '❌'} {label}{(' / ' + detail) if detail else ''}")
        ok = ok and cond

    print("[1][2] 画面の部品と文言")
    for cond in ("P", "N", "T"):
        demo, ctrl, _ = make(tempfile.mkdtemp(), cond)
        blocks = list(demo.blocks.values())
        bad = sorted({type(b).__name__ for b in blocks if isinstance(b, NOT_ALLOWED_TYPES)})
        check(f"{cond}: 設定を変える部品がない", not bad, str(bad))
        # visible=False の欄（「決めた」をブラウザに伝える印）は参加者に見えないので数えない
        textboxes = [b for b in blocks if isinstance(b, gr.Textbox) and b.visible is not False]
        check(f"{cond}: 入力欄は T の「欲しい音」だけ",
              len(textboxes) == (1 if cond == "T" else 0), str([t.label for t in textboxes]))
        radios = [b for b in blocks if isinstance(b, gr.Radio)]
        check(f"{cond}: 選択肢の部品は「残した音」だけ", len(radios) == 1, str([r.label for r in radios]))
        audios = [b for b in blocks if isinstance(b, gr.Audio)]
        check(f"{cond}: 音声のダウンロード・共有ボタンを出さない",
              all(a.show_download_button is False and a.show_share_button is False for a in audios))
        buttons = [b.value for b in blocks if isinstance(b, gr.Button)]
        check(f"{cond}: 長尺生成・区間・戻る世代などのボタンがない",
              not any(w in v for v in buttons for w in ("長尺", "区間", "1世代", "保存")), str(set(buttons)))
        hits = sorted({w for t in texts_of(demo) for w in FORBIDDEN if w in t})
        check(f"{cond}: 画面の文言に専門用語・手法名がない", not hits, str(hits))
        cells = [b for b in blocks if isinstance(b, gr.Audio) and b.show_label is False]
        expect = 12 if cond != "T" else 6
        check(f"{cond}: 候補の枠は {expect} 個（左6・右6／T 6）", len(cells) == expect, str(len(cells)))
    hits = sorted({w for m in MSG.values() for w in FORBIDDEN if w in m})
    check("状況欄の文に専門用語がない", not hits, str(hits))

    print("\n[2b] 見出しとボタンの言葉（study_v15：c を「条件」、x_T を「初期値」と呼ぶ）")
    import re  # noqa: E402
    for cond in ("P", "N"):
        demo, _, _ = make(tempfile.mkdtemp(), cond)
        blocks = list(demo.blocks.values())
        md = [b.value for b in blocks if isinstance(b, gr.Markdown)]
        buttons = [b.value for b in blocks if isinstance(b, gr.Button)]
        check(f"{cond}: 見出しは「{LEFT_TITLE}」と「{RIGHT_TITLE}」",
              f"### {LEFT_TITLE}" in md and f"### {RIGHT_TITLE}" in md, str([m for m in md if m.startswith("### ")]))
        check(f"{cond}: ボタンは「{GEN_LABEL}」「{START_LABEL}」「{NEXT_LABEL}」「{BACK_LABEL}」",
              all(n in buttons for n in (GEN_LABEL, START_LABEL, NEXT_LABEL, BACK_LABEL)), str(buttons))
        old = sorted({w for t in texts_of(demo) for w in WORDING_OLD if w in t})
        check(f"{cond}: 画面に前の名前・使わない言葉がない", not old, str(old))
    old = sorted({w for m in MSG.values() for w in WORDING_OLD if w in m})
    check("状況欄の文に前の名前・使わない言葉がない", not old, str(old))
    quoted = sorted({q for m in MSG.values() for q in re.findall(r"「([^」]+)」", m)})
    named = {GEN_LABEL, START_LABEL.rstrip(" →"), NEXT_LABEL, BACK_LABEL, "これに決める", "生成", "★ 残す", "残した音"}
    check("状況欄が「」で引く名前は、画面にあるボタン・一覧の名前だけ", set(quoted) <= named,
          str(sorted(set(quoted) - named)))

    print("\n[3] P と N で表示が同じ")
    runs = {}
    for cond in ("P", "N"):
        tmp = tempfile.mkdtemp()
        _, c, itf = make(tmp, cond)
        st = []
        # 右で選んだ音が、既に残した音と同じか（同じ音は一覧に重ねない）。右の最初の6個は
        # 並べ替えるので、左で選んだ音が選んだ枠に入ることがある。P と N で入る枠が違うので数えておく
        dup = 0

        def n_dup(idxs):
            keys = [h["key"] for h in itf.selection_history]
            return sum(itf._sound_key(itf.current_results[j][0]) in keys for j in idxs)
        def pick_right(sel, idxs):
            """右の枠を順に押す（選ぶ・取り消し）。選んだ時点で一覧に入るので、入る前に重複を数える。
            取り消した枠の重複は数え直す（重複なら一覧は増えも減りもしない）"""
            nonlocal dup
            counted = {}
            for j in idxs:
                if j not in sel:
                    counted[j] = n_dup([j])
                    dup += counted[j]
                else:
                    dup -= counted.pop(j, 0)
                sel, m = c.toggle_right(j, sel)
                st.append(m)
            return sel
        st.append(c.next_right([0]))            # 右がまだない
        st.append(c.generate_left())
        st.append(c.start_right(None))          # 左で選んでいない
        st.append(c.pick_left(4))
        st.append(c.pick_left(2))               # 選び直し（4 は一覧から外れる）
        st.append(c.start_right(2))
        st.append(c.next_right([]))             # 右で選んでいない
        sel = pick_right([], [1, 3, 5, 5])      # 5 は選んで取り消す
        st.append(c.next_right(sel))
        st.append(c.back_left([4]))             # 1回進めただけで戻ろうとした（下限 2）
        sel = pick_right([], [1, 3])
        st.append(c.next_right(sel))
        st.append(c.back_left([0, 1]))          # 2つ選んで戻ろうとした
        sel = pick_right([], [4])               # 持ち帰る音（P のエリートは前の回の音そのもの）
        right_before_back = list(c.right_paths)
        at = {"back": len(st)}
        st.append(c.back_left(sel))             # 初期値を引き直す（左に戻る。study_v15：右は残る）
        # 左の何回目か（テスト用の生成器はファイル名を候補群ごとに変えないので、回数で比べる）
        right_after_back, left_after_back = list(c.right_paths), itf._gacha_round
        at["redraw"] = len(st)
        st.append(c.back_left(sel))             # 左で選ばずに、もう一度戻る（左の出し直し）
        left_after_redraw = itf._gacha_round
        at["pick_while_left"] = len(st)
        sel = pick_right(sel, [0])              # 左に戻った後も右を選べる
        at["resume"] = len(st)
        st.append(c.next_right(sel))            # 左で選ばずに右を続ける
        at["stale_left"] = len(st)
        st.append(c.pick_left(5))               # 右を続けた後は、残っている左の候補からは進めない
        st.append(c.start_right(5))
        sel = pick_right([], [2])
        st.append(c.back_left(sel))             # 続けた回数は数え直していないので、すぐ戻れる
        st.append(c.pick_left(5))
        st.append(c.start_right(5))             # 左で選んで右へ（右が入れ替わる）
        sel = pick_right([], [2])
        st.append(c.next_right(sel))
        st.append(c.generate_left())            # 出し直し
        st.append(c.pick_left(1))
        st.append(c.start_right(1))
        st.append(c.decide(None, text_mode=False))
        choices = c.history_choices()
        st.append(c.decide(choices[-1], text_mode=False))
        runs[cond] = dict(status=st, history=choices, tmp=tmp, itf=itf, dup=dup, at=at,
                          right_before_back=right_before_back, right_after_back=right_after_back,
                          left_after_back=left_after_back, left_after_redraw=left_after_redraw)
    p, n = runs["P"], runs["N"]
    diff = [(i, a, b) for i, (a, b) in enumerate(zip(p["status"], n["status"])) if a != b]
    check("状況欄の文が全操作で同じ", not diff and len(p["status"]) == len(n["status"]), str(diff[:2]))
    # 一覧は同じ音を重ねない。選んだ・持ち帰った音が既に残した音と同じだった分だけ、件数が変わる。
    # これは出てくる音（エリート・並べ替えの結果）の違いで、画面の違いではない
    strip = lambda hs: [h.split(" ", 1)[1] for h in hs]  # noqa: E731
    extra = len(n["history"]) - len(p["history"])
    expect_extra = int(p["dup"]) - int(n["dup"])
    check("残した音の一覧は、同じ音を重ねない分を除いて同じ",
          extra == expect_extra
          and len(set(strip(p["history"])) ^ set(strip(n["history"]))) <= p["dup"] + n["dup"],
          f"P 重複={p['dup']} N 重複={n['dup']} / {p['history']} / {n['history']}")
    check("一覧の表示名に専門用語がない",
          not any(w in h for h in p["history"] for w in FORBIDDEN), str(p["history"][:3]))
    print("     状況欄の文（P と N 共通）:")
    for s in p["status"]:
        print("       ・" + s)
    print("     残した音:", " / ".join(p["history"]))

    print("\n[3b] 右の最初の6個は並べ替える（左で選んだ音が必ず1番目に来ないように）")
    for cond in ("P", "N"):
        _, c, itf = make(tempfile.mkdtemp(), cond)
        pos = []
        for _ in range(8):
            c.generate_left()
            c.start_right(0)
            inits = [g.metadata.get("initialization") for g, _ in itf.current_results]
            pos.append(inits.index("base_kept") if inits.count("base_kept") == 1 else None)
        check(f"{cond}: 左で選んだ音は右に1つだけ、位置は毎回同じではない",
              None not in pos and len(set(pos)) > 1, str(pos))
        check(f"{cond}: 並べ替えたことをセッションに残す",
              itf.session_meta.get("shuffle_initial") is True and itf.session_meta.get("ui") == UI_VERSION)

    print("\n[4] 違いはログにだけ残る")
    logs = {k: json.load(open(os.path.join(v["tmp"], "interaction_log.json"), encoding="utf-8"))
            for k, v in runs.items()}
    rp = [e for e in logs["P"] if e["action"] == "return_to_gacha"]
    rn = [e for e in logs["N"] if e["action"] == "return_to_gacha"]
    check("P：持ち帰りで c* を置き換える", rp and rp[0].get("anchor_kept") is False)
    check("N：持ち帰っても c* はそのまま",
          rn and rn[0].get("anchor_kept") is True and rn[0].get("c_star_changed") is False)
    ep = [e for e in logs["P"] if e["action"] == "evolve"]
    en = [e for e in logs["N"] if e["action"] == "evolve"]
    check("P：第2段階は固定の設定（エリート1・注入2・p_mut 0.7・μ 0.15〜0.35）",
          all(e["elite_count"] == STUDY_EVOLVE["elite"] and e["random_sample_count"] == STUDY_EVOLVE["inject"]
              and e["p_mut"] == STUDY_EVOLVE["p_mut"] and e["mutation_mu_min"] == STUDY_EVOLVE["mu_min"]
              and e["mutation_mu_max"] == STUDY_EVOLVE["mu_max"] for e in ep), str(len(ep)))
    check("N：選択非反映（エリート0・全枠を注入）",
          all(e["elite_count"] == 0 and e["selection_feedback"] is False for e in en))
    inits = [e for e in logs["P"] if e["action"] == "initialization"]
    check("左の候補はいつもプールから（開始方法を選ばせない）",
          inits and all(e["per_candidate_c"] is True and e["n_candidates"] == 6 for e in inits))
    meta = json.load(open(os.path.join(p["tmp"], "session_meta.json"), encoding="utf-8"))
    check("session_meta に画面の版・左の候補数・第2段階の設定",
          meta.get("ui") == UI_VERSION and meta.get("n_candidates_left") == 6
          and meta.get("study_evolve") == STUDY_EVOLVE, str({k: meta.get(k) for k in ("ui", "n_candidates_left")}))
    fin = [e for e in logs["P"] if e["action"] == "iec_final"]
    check("決めた音が iec_final に残る", len(fin) == 1 and fin[0].get("final_audio_path"))

    print("\n[5] 左右の切り替え（study_v15：左に戻っても右は残る）")
    at = p["at"]
    check("左へ戻っても右の候補は残る", p["right_after_back"] == p["right_before_back"] != [])
    check("戻ったら、左に新しい候補を出したと言う", p["status"][at["back"]] == MSG["back_shown"].format(n=6),
          p["status"][at["back"]])
    check("左で選ばずにもう一度戻ると、左を出し直す",
          p["status"][at["redraw"]] == MSG["back_shown"].format(n=6)
          and p["left_after_redraw"] != p["left_after_back"])
    check("左に戻った後も右を選べる", p["status"][at["pick_while_left"]].startswith("右の "),
          p["status"][at["pick_while_left"]])
    check("左で選ばずに右を続けられる", p["status"][at["resume"]].startswith(MSG["right_shown"].format(n=6)),
          p["status"][at["resume"]])
    check("右を続けた後は、残っている左の候補からは進めない",
          p["status"][at["stale_left"]] == MSG["left_not_now"] == p["status"][at["stale_left"] + 1],
          p["status"][at["stale_left"]])
    # 位置は上の操作の順（0 から数える）。12 = 1 回進めただけの「← 初期値を引き直す」、16 = 2 つ選んで戻ろうとした
    check("1回進めただけでは左に戻れない", p["status"][12] == MSG["back_too_early"].format(k=1), p["status"][12])
    check("2つ選んで左に戻ろうとしたら、1つだけと言う", p["status"][16] == MSG["right_need_one"], p["status"][16])
    for cond in ("P", "N"):
        lg = logs[cond]
        rets = [e for e in lg if e["action"] == "return_to_gacha"]
        check(f"{cond}: ログ：出し直しの印（redraw）と、右を続けた記録（resume_right）",
              [e.get("redraw") for e in rets] == [False, True, False]
              and sum(e["action"] == "resume_right" for e in lg) == 1,
              str([e.get("redraw") for e in rets]))

    print("\n[5b] 左で選ばずに右を続けると、戻る前の右の状態から次を作る（study_v15、P・N）")
    import torch  # noqa: E402
    for cond in ("P", "N"):
        _, c, itf = make(tempfile.mkdtemp(), cond)
        sysm = itf.iec_system
        c.generate_left(); c.pick_left(0); c.start_right(0); c.next_right([1]); c.next_right([2])
        x_t = sysm._conditioning_x_T.clone()
        before = {k: getattr(sysm, k, None) for k in ("_anchor_replaced", "_anchor_returns", "_anchor_evolved")}
        c_star = sysm._conditioning_c_base.clone()
        c.back_left([3])
        gacha_cleared = sysm._conditioning_x_T is None    # ガチャは共有の x_T を消す（控えが要る理由）
        c.back_left([3])                                  # 左の出し直し
        returns_once = sysm._anchor_returns == (before["_anchor_returns"] or 0) + 1
        c_star_kept = torch.equal(sysm._conditioning_c_base, c_star)
        c.next_right([3])
        kids = [g for g, _ in itf.current_results]
        check(f"{cond}: ガチャは共有の x_T を消すが、右を続けると戻る前の x_T に戻る",
              gacha_cleared and torch.equal(sysm._conditioning_x_T, x_t)
              and all(g.x_T is not None and torch.equal(g.x_T, x_t) for g in kids))
        check(f"{cond}: 出し直しても持ち帰りは 1 回と数える（戻る前の右の状態から戻り直す）", returns_once)
        check(f"{cond}: 戻っている間、c* は動かない", c_star_kept)
        check(f"{cond}: 右を続けたら、持ち帰りの記録は戻る前のまま（左で選んでいない）",
              getattr(sysm, "_anchor_replaced", None) == before["_anchor_replaced"]
              and getattr(sysm, "_anchor_evolved", None) == before["_anchor_evolved"],
              str((before, getattr(sysm, "_anchor_replaced", None))))
        check(f"{cond}: 右を続けた後は右にいて、続けた回数は数え直さない（2 → 3）",
              c.phase == "right" and c.run_steps == 3, str((c.phase, c.run_steps)))
        c.back_left([0]); c.pick_left(2); c.start_right(2)
        check(f"{cond}: 左で選んで右へ進むと、控えは捨てる（次に戻るときは新しく控える）",
              getattr(itf, "_stage2_snapshot", None) is None and c.run_steps == 0)

    print("\n[6] T")
    tmp = tempfile.mkdtemp()
    _, c, itf = make(tmp, "T")
    st = [c.generate_text("  "), c.generate_text("やさしいピアノ"), c.star(2),
          c.decide(c.history_choices()[0], text_mode=True)]
    check("空欄では生成しない", st[0] == MSG["text_need_prompt"])
    check("生成して6個出る", len(c.text_paths) == 6, st[1])
    check("残した音に書いた言葉が出る", "やさしいピアノ" in c.history_choices()[0], c.history_choices()[0])
    log = json.load(open(os.path.join(tmp, "interaction_log.json"), encoding="utf-8"))
    check("text_baseline_generate と text_baseline_final がログに残る",
          any(e["action"] == "text_baseline_generate" for e in log)
          and any(e["action"] == "text_baseline_final" for e in log))

    print("\n[6b] T の最初の音（study_v14：最初の生成の6個から無作為に1つ。参加者には求めない）")
    import random as _random
    picked = set()
    for seed in range(12):
        tmp = tempfile.mkdtemp()
        demo, c, itf = make(tmp, "T")
        c._rng = _random.Random(seed)
        s1 = c.generate_text("やさしいピアノ")
        first_paths = list(c.text_paths)
        s2 = c.generate_text("明るいギター")          # すぐに生成し直せる
        log = json.load(open(os.path.join(tmp, "interaction_log.json"), encoding="utf-8"))
        fp = [e for e in log if e["action"] == "text_first_pick"]
        if seed == 0:
            check("最初の生成の後、★ を頼まない", s1 == MSG["text_shown"].format(n=6), s1)
            check("★ を付けなくても生成し直せる", s2 == MSG["text_shown"].format(n=6) and c.text_paths != first_paths, s2)
            check("最初の音がログに残る（1つだけ、1回目の生成の音、無作為と記す）",
                  len(fp) == 1 and fp[0]["round"] == 1 and fp[0]["how"] == "random"
                  and fp[0]["audio_path"] == first_paths[fp[0]["index"]], str(fp))
            check("最初の音は「残した音」に入れない", c.history_choices() == [], str(c.history_choices()))
            from summarize_study_logs import first_pick as _fp  # noqa: E402
            check("集計で T の最初の音が引ける", _fp(log)[0] == first_paths[fp[0]["index"]])
        picked.add(fp[0]["index"])
    check("最初の音の位置は毎回同じではない（無作為）", len(picked) > 2, str(sorted(picked)))
    for msg_key in ("text_first_need", "text_first_done", "text_shown_first", "star_dup"):
        check(f"最初の 1 つを頼む文はもう使わない（{msg_key}）", msg_key not in MSG)
    ph = [b.placeholder for b in demo.blocks.values() if isinstance(b, gr.Textbox) and b.visible is not False]
    check("入力欄に例文を出さない", ph == ["ここに書いてください"], str(ph))

    print("\n[6c] 最低時間（最初の操作から決められるまで）")
    for cond in ("P", "T"):
        _, c, itf = make(tempfile.mkdtemp(), cond)
        c.min_search_seconds = 180
        if cond == "T":
            c.generate_text("やさしいピアノ")
            c.star(0)
        else:
            c.generate_left()
            c.pick_left(0)
            c.start_right(0); c.next_right([0]); c.next_right([0])   # 右の下限を満たしておく
        ch = next(h for h in c.history_choices() if "左" in h or "生成" in h)
        early = c.decide(ch, text_mode=cond == "T")
        check(f"{cond}: 3分たつ前は決められない", early.startswith("まだ決められません") and not c.decided, early)
        c.started_at = c.started_at - __import__("datetime").timedelta(seconds=181)
        late = c.decide(ch, text_mode=cond == "T")
        check(f"{cond}: 3分たてば決められる", c.decided and "決めました" in late, late)
        log = json.load(open(os.path.join(itf.session_dir, "interaction_log.json"), encoding="utf-8"))
        check(f"{cond}: 早すぎた「決める」をログに残す", any(e["action"] == "decide_too_early" for e in log))
    _, c, _ = make(tempfile.mkdtemp(), "N")
    check("最低時間の既定は 0（決めるのを止めない）", c.remaining_seconds() == 0)

    print("\n[6d] 上限の知らせ（画面の下の帯。打ち切りはしない）")
    import datetime as _dt
    demo0, c0, _ = make(tempfile.mkdtemp(), "P")
    check("上限も最低時間も決めなければ、帯も時計（2 秒ごとの確認）も置かない",
          not any(isinstance(b, gr.Timer) for b in demo0.blocks.values()) and not c0.time_up())
    itf = make_interface(tempfile.mkdtemp())
    itf.iec_system = StubSystem()
    itf.session_meta = {"condition": "P", "participant_id": "TEST", "population_size": 6}
    demo, c = create_study_interface("two_axis", population_size=6, method_label="方法A", task_keyword="元気",
                                     interface=itf, limit_seconds=300)
    banners = [b for b in demo.blocks.values() if isinstance(b, gr.Markdown) and "time-up" in (b.elem_classes or [])]
    check("上限を決めたら、帯（はじめは隠す）と時計を置く",
          len(banners) == 1 and banners[0].visible is False
          and any(isinstance(b, gr.Timer) for b in demo.blocks.values()))
    check("操作する前は出さない", not c.time_up())
    c.generate_left()
    check("上限の前は出さない", not c.time_up())
    c.started_at -= _dt.timedelta(seconds=301)
    check("上限を過ぎたら出す", c.time_up() and c.time_up())
    log = json.load(open(os.path.join(itf.session_dir, "interaction_log.json"), encoding="utf-8"))
    check("出したことをログに1回だけ残す", sum(e["action"] == "time_up_shown" for e in log) == 1)
    c.pick_left(0)
    c.start_right(0); c.next_right([0]); c.next_right([0])
    c.decide(c.history_choices()[-1], text_mode=False)
    check("決めたら消す", c.decided and not c.time_up())
    check("帯の文は教示と同じ言い方", MSG["time_up"].startswith("時間になりました"))

    print("\n[7] 再生の記録")
    tmp = tempfile.mkdtemp()
    demo, c, itf = make(tmp, "P")
    fns = list(demo.fns.values()) if isinstance(demo.fns, dict) else list(demo.fns)
    wired = [(t[1], f.queue) for f in fns for t in f.targets if t[1] in ("play", "pause", "stop")]
    # 左6・右6・試聴1 = 13 個の音 × 3 種類
    check("左右と試聴の全ての音に 再生・一時停止・最後まで の記録がつながる", len(wired) == 13 * 3,
          str(len(wired)))
    check("記録は生成の列に並ばない（queue=False）", all(q is False for _, q in wired))
    c.log_play("left", 0)                      # まだ何も出ていない：記録しない
    c.generate_left()
    c.log_play("left", 2); c.log_play("left", 2, "pause"); c.log_play("left", 2)
    c.log_play("left", 2, "stop")
    c.start_right(2)
    c.log_play("right", 4)
    c.log_play("history", event="play", choice=c.history_choices()[0])
    log = json.load(open(os.path.join(tmp, "interaction_log.json"), encoding="utf-8"))
    pl = [e for e in log if e["action"] == "play"]
    check("出ていない音の再生は記録しない", len(pl) == 6, str(len(pl)))
    check("左の再生にファイルと何回目の左かが残る",
          pl[0]["side"] == "left" and pl[0]["audio_path"] == c.left_paths[2]
          and pl[0]["gacha_round"] == 1 and pl[0]["index"] == 2)
    check("右の再生に何回目の右かが残る",
          pl[4]["side"] == "right" and pl[4]["audio_path"] == c.right_paths[4]
          and pl[4]["generation"] is not None)
    check("試聴の再生に残した音の番号が残る",
          pl[5]["side"] == "history" and pl[5]["history_no"] is not None and pl[5]["audio_path"])
    check("条件・参加者がつく", all(e.get("condition") == "P" for e in pl))
    meta = json.load(open(os.path.join(tmp, "session_meta.json"), encoding="utf-8"))
    check("session_meta に play_logged", meta.get("play_logged") is True)

    print("\n[8] 集計：操作の流れと再生")
    from summarize_study_logs import summarize_session  # noqa: E402

    def scripted(restart_and_decide_late: bool) -> dict:
        t = tempfile.mkdtemp()
        _, c, _ = make(t, "P")
        for _ in range(3):
            c.generate_left()                  # 右へ進むまでに3回
        c.log_play("left", 0); c.log_play("left", 1); c.log_play("left", 1); c.log_play("left", 1, "stop")
        c.start_right(1)
        c.next_right([0, 2])
        c.next_right([0])
        c.back_left([3])                       # 戻っても系統は切れない
        c.start_right(0)
        if restart_and_decide_late:
            c.generate_left()                  # やり直し
            c.start_right(5)
            c.next_right([1])
            c.toggle_right(3, [])
            choice = c.history_choices()[0]    # 最後に選んだ音（やり直した後の系統）
        else:
            choice = next(h for h in c.history_choices() if "右 1回目" in h)
        c.decide(choice, text_mode=False)
        return summarize_session(Path(t))

    r1 = scripted(False)
    check("右へ進むまでの「候補を出す」= 3", r1["n_init_before_right"] == 3, str(r1["n_init_before_right"]))
    check("やり直し = 0・最初の系統のまま", r1["n_restart"] == 0 and r1["final_lineage_init"] == 3
          and r1["final_from_first_line"] is True,
          str((r1["n_restart"], r1["final_lineage_init"], r1["final_from_first_line"])))
    check("再生：3回・2個・最後まで1回", (r1["n_play"], r1["n_played_unique"], r1["n_play_complete"])
          == (3, 2, 1), str((r1["n_play"], r1["n_played_unique"], r1["n_play_complete"])))
    check("聴いた割合 = 2 / 提示数", r1["played_ratio"] == round(2 / r1["n_presented"], 3),
          f"{r1['played_ratio']} / 提示 {r1['n_presented']}")
    r2 = scripted(True)
    check("やり直し = 1・最終音は4回目の系統・最初の系統ではない",
          (r2["n_restart"], r2["final_lineage_init"], r2["final_from_first_line"]) == (1, 4, False),
          str((r2["n_restart"], r2["final_lineage_init"], r2["final_from_first_line"])))

    print("\n[9] やり直しの確認（右へ進んだ後の「候補を出す」）")
    tmp = tempfile.mkdtemp()
    demo, c, itf = make(tmp, "P")
    labels = {b.value for b in demo.blocks.values() if isinstance(b, gr.Button)}
    from audioldm.study_ui import CONFIRM_NO, CONFIRM_TEXT, CONFIRM_YES  # noqa: E402
    check("確認のボタンが、消すほう・続けるほうを名前で言う",
          {CONFIRM_YES, CONFIRM_NO} <= labels and "消して" in CONFIRM_YES and "続ける" in CONFIRM_NO)
    groups = [b for b in demo.blocks.values()
              if isinstance(b, gr.Group) and "confirm-box" in (b.elem_classes or [])]
    check("確認は最初は隠れている", len(groups) == 1 and groups[0].visible is False)
    seq = [c.needs_restart_confirm()]
    c.generate_left(); seq.append(c.needs_restart_confirm())       # 左の出し直しは確認しない
    c.start_right(0); seq.append(c.needs_restart_confirm())
    c.next_right([1]); c.next_right([1]); c.back_left([2])
    seq.append(c.needs_restart_confirm())  # 戻っても続き
    c.log_restart_confirm("shown"); c.log_restart_confirm("no")
    c.generate_left(); seq.append(c.needs_restart_confirm())
    check("確認するのは右へ進んだ後だけ（左に戻っても続き・やり直すと解除）",
          seq == [False, False, True, True, False], str(seq))
    log = json.load(open(os.path.join(tmp, "interaction_log.json"), encoding="utf-8"))
    check("確認の結果がログに残る",
          [e["answer"] for e in log if e["action"] == "restart_confirm"] == ["shown", "no"])
    from summarize_study_logs import summarize_session as _sum  # noqa: E402
    check("集計：やめた回数", _sum(Path(tmp))["n_restart_cancel"] == 1)
    check("確認の文に専門用語がない",
          not any(w in m for m in (MSG["restart_ask"], MSG["restart_cancel"], MSG["left_picked"],
                                   CONFIRM_TEXT, CONFIRM_YES, CONFIRM_NO)
                  for w in FORBIDDEN))

    print("\n[9] 操作の不親切を直した部分（study_v8、P・N・T 共通）")
    from audioldm.study_ui import (HEARD_MARK, LEFT_PICK, PLAY_HEAD, RIGHT_PICK, RIGHT_PICKED,  # noqa: E402
                                   STUDY_CSS, cell_no_text)
    for cond in ("P", "N", "T"):
        demo, _, _ = make(tempfile.mkdtemp(), cond)
        blocks = list(demo.blocks.values())
        check(f"{cond}: 再生の操作（枠で再生・数字キー・鳴っている枠の印）を読み込む",
              "studyPlayBound" in (demo.head or "") and "keydown" in (demo.head or ""))
        prev = [b for b in blocks if isinstance(b, gr.Audio) and "history-audio" in (b.elem_classes or [])]
        check(f"{cond}: 残した音は押すとその場で鳴る", len(prev) == 1 and prev[0].autoplay is True)
        radios = [b for b in blocks if isinstance(b, gr.Radio)]
        check(f"{cond}: 一覧に「押すと鳴ります」と書く", "押すと鳴ります" in (radios[0].label or ""))
        intro = [b for b in blocks if isinstance(b, gr.Markdown) and "study-intro" in (b.elem_classes or [])]
        check(f"{cond}: 画面に長い説明文を出さない（教示で読む）", not intro)
        nos = [b.value for b in blocks if isinstance(b, gr.Markdown) and "cell-no" in (b.elem_classes or [])]
        check(f"{cond}: 枠の番号は最初は数字だけ", nos and all(v.strip().isdigit() for v in nos), str(nos[:3]))
        if cond != "T":
            labels = {b.value for b in blocks if isinstance(b, gr.Button)}
            check(f"{cond}: 左と右で「選ぶ」の言葉を分ける", {LEFT_PICK, RIGHT_PICK} <= labels)
            panels = {c for b in blocks for c in (getattr(b, "elem_classes", None) or [])}
            check(f"{cond}: 左右の枠に、薄くするための印", {"panel-left", "panel-right"} <= panels)
    for sel in (".cell .control-wrapper", ".cell .rewind", ".cell .skip", ".history-audio .control-wrapper"):
        check(f"音量・速度・送りを隠す：{sel}", sel in STUDY_CSS)
    check("右の「選んだ」に取り消し方を書く", "取り消し" in RIGHT_PICKED)
    check("聴いた印", cell_no_text(0, True) == f"1　{HEARD_MARK}" and cell_no_text(2) == "3")
    check("数字キーは文字の入力中は使わない（T の入力欄）", "TEXTAREA" in PLAY_HEAD and "INPUT" in PLAY_HEAD)
    hits = sorted({w for m in (MSG["left_picked"], MSG["right_picked"], MSG["right_picked_none"], RIGHT_PICKED,
                               LEFT_PICK, HEARD_MARK) for w in FORBIDDEN if w in m})
    check("新しい文に専門用語がない", not hits, str(hits))

    print("\n[10] T の言葉のヒント（study_v9、T だけ）")
    from audioldm.study_ui import HINTS_FREE_NOTE, HINTS_TITLE, hint_label, insert_hint, load_text_hints  # noqa: E402
    hints = load_text_hints()
    cats = {c["id"]: c for c in hints["categories"]}
    check("5つの分類（ジャンル・楽器・テンポ・雰囲気・音の感じ）",
          list(cats) == ["genre", "instrument", "tempo", "mood", "sound"], str(list(cats)))
    # 2026-12-03：12 位と同じ数の語はすべて出す（並び順で決めない）
    def _top_ok(k, c):
        if k == "tempo":
            return len(c["items"]) == 4
        n = hints["top_k"]
        extra = c["items"][n:]
        return len(c["items"]) >= n and all(it["count"] == c["items"][n - 1]["count"] for it in extra)
    check("各分類は上位12語（12 位と同数の語は含める。テンポは4語）",
          all(_top_ok(k, c) for k, c in cats.items()))
    check("雰囲気の語も出す（2026-11-25 決定）", len(cats["mood"]["items"]) > 0)
    allitems = [it for c in hints["categories"] for it in c["items"]]
    check("各語に日本語・英語・数がある", all(it["ja"] and it["en"] and it["count"] > 0 for it in allitems))
    check("訳語にお題の語を使わない",
          not any(w in it["ja"] for it in allitems for w in ("元気", "しっとり", "癒やし", "癒し")))
    check("押すと日本語が入る（空欄）", insert_hint("", "ジャズ") == "ジャズ")
    check("押すと「、」でつなぐ", insert_hint("ジャズ", "ピアノ") == "ジャズ、ピアノ")
    check("区切りの後ならそのまま足す", insert_hint("夜に聴く。", "シンプル") == "夜に聴く。シンプル")
    check("プールを作る条件そのものの語（歌なし・instrumental）は出さない（study_v10）",
          not any(it["ja"] == "歌なし" or it["en"] == "instrumental" for it in allitems))
    check("ボタンは1行目が日本語・2行目が英語", hint_label(allitems[0]).split("\n") == [allitems[0]["ja"], allitems[0]["en"]])
    tmp_t = tempfile.mkdtemp()
    demo, c, itf = make(tmp_t, "T")
    blocks = list(demo.blocks.values())
    hb = [b for b in blocks if isinstance(b, gr.Button) and "hint-btn" in (b.elem_classes or [])]
    check("T の画面に全部の語のボタンがある", len(hb) == len(allitems), f"{len(hb)} / {len(allitems)}")
    cols = [b for b in blocks if "hints-col" in (getattr(b, "elem_classes", None) or [])]
    check("ヒントは最初から見えている（たたまない）", len(cols) == 1 and cols[0].visible is not False)
    check("ヒントの見出し", any(isinstance(b, gr.Markdown) and b.value == HINTS_TITLE for b in blocks))
    md_vals = [b.value for b in blocks if isinstance(b, gr.Markdown) and b.value]
    check("書き方は自由と出す（study_v13）", HINTS_FREE_NOTE in md_vals)
    check("文の形の書き方の例は出さない（study_v13）",
          not any("書き方の例" in v or hints["template"] in v for v in md_vals))
    check("どの一覧を出したかを記録する", itf.session_meta.get("text_hints") == hints["version"])
    c.log_hint("mood", cats["mood"]["items"][0], "ジャズ", "ジャズ、" + cats["mood"]["items"][0]["ja"])
    hl = [e for e in itf.interaction_log if e.get("action") == "hint_click"]
    check("押した語をログに残す", len(hl) == 1 and hl[0]["category"] == "mood" and hl[0]["prompt_before"] == "ジャズ",
          str(hl[:1]))
    from summarize_study_logs import summarize_session as _sum2  # noqa: E402
    srow = _sum2(Path(tmp_t))
    check("集計：ヒントを押した回数", srow.get("n_hint_click") == 1 and srow.get("n_hint_words") == 1,
          f"{srow.get('n_hint_click')} / {srow.get('n_hint_words')}")
    for cond in ("P", "N"):
        demo, _, itf2 = make(tempfile.mkdtemp(), cond)
        hb2 = [b for b in demo.blocks.values() if isinstance(b, gr.Button) and "hint-btn" in (b.elem_classes or [])]
        check(f"{cond} の画面にはヒントを出さない", not hb2 and "text_hints" not in itf2.session_meta)

    print("\n[11] 再生は頭から・音量の上限（study_v10、P・N・T 共通）")
    from types import SimpleNamespace
    import numpy as np
    import soundfile as sf
    from audioldm.exclusive_audio import EXCLUSIVE_AUDIO_JS
    from audioldm.iec_pipeline import AudioLDM_IEC
    from audioldm.present_level import (PRESENT_A_CAP_DB, PRESENT_A_FLOOR_DB, PRESENT_PEAK_MAX_DBFS,
                                        PRESENT_RMS_CAP_DBFS, a_weight_db, cap_level, fit_level, peak_db, rms_db)
    check("止めた音の再生位置を頭に戻す", "currentTime = 0" in EXCLUSIVE_AUDIO_JS)
    check("実験画面は共通の再生 JS を使う", "currentTime = 0" in __import__("audioldm.study_ui", fromlist=["x"]).EXCLUSIVE_AUDIO_JS)
    t = np.arange(16000 * 10) / 16000
    tone = lambda amp, f: (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)  # noqa: E731
    check("A 特性：1 kHz の正弦波は RMS と同じ", abs(a_weight_db(tone(0.3, 1000)) - rms_db(tone(0.3, 1000))) < 0.05)
    check("A 特性：低い音は小さく数える", a_weight_db(tone(0.3, 100)) < rms_db(tone(0.3, 100)) - 15)
    low_loud = tone(0.6, 220)        # RMS −7.4 → RMS の上限で下がる
    bright = tone(0.3, 2000)         # RMS −13.5（RMS の上限の内）だが、A 特性 約 −12.3 → A 特性の上限で下がる
    quiet = tone(0.1, 220)           # どちらの上限の内で、下限（A 特性 −40）より大きい
    faint = tone(0.01, 220)          # A 特性 約 −54：下限まで上げる
    spiky = np.zeros_like(faint); spiky[::40000] = 0.5  # A 特性は約 −52 と小さいが、ピークは −6 dBFS：上げ幅はピークの限度で止まる
    y, g = cap_level(low_loud)
    check("RMS が上限を超える音は、RMS の上限まで下げる", abs(rms_db(y) - PRESENT_RMS_CAP_DBFS) < 0.01 and g < 0,
          f"{rms_db(y):.2f} dBFS, {g:.2f}")
    y, g = cap_level(bright)
    check("RMS の内でも、聞こえの大きさが上限を超える音は A 特性の上限まで下げる",
          abs(a_weight_db(y) - PRESENT_A_CAP_DB) < 0.01 and rms_db(y) < PRESENT_RMS_CAP_DBFS and g < 0,
          f"A {a_weight_db(y):.2f}, RMS {rms_db(y):.2f}")
    y2, g2 = cap_level(quiet)
    check("上限より小さい音は変えない（上げない）", g2 == 0.0 and np.array_equal(y2, quiet))
    print("  下限（study_v12）")
    y3, g3 = fit_level(quiet)
    check("上限と下限の間の音は変えない", g3 == 0.0 and np.array_equal(y3, quiet))
    y4, g4 = fit_level(faint)
    check("下限より小さい音は、A 特性の下限まで上げる", abs(a_weight_db(y4) - PRESENT_A_FLOOR_DB) < 0.05 and g4 > 0,
          f"A {a_weight_db(faint):.1f} → {a_weight_db(y4):.2f}, +{g4:.1f}")
    y5, g5 = fit_level(spiky)
    check("上げるときは、ピークが限度を超えない（下限に届かなくても止める）",
          abs(peak_db(y5) - PRESENT_PEAK_MAX_DBFS) < 0.01 and 0 < g5 and a_weight_db(y5) < PRESENT_A_FLOOR_DB,
          f"A {a_weight_db(spiky):.1f} → {a_weight_db(y5):.1f}, peak {peak_db(y5):.2f}, +{g5:.1f}")
    y6, g6 = fit_level(low_loud)
    check("上限は前と同じ（下げる）", abs(rms_db(y6) - PRESENT_RMS_CAP_DBFS) < 0.01 and g6 < 0)
    y7, g7 = fit_level(np.zeros(16000, dtype=np.float32))
    check("無音はそのまま", g7 == 0.0)
    tmp_a = tempfile.mkdtemp()
    stub = SimpleNamespace(population=SimpleNamespace(generation_number=0), present_seconds=5.12,
                           present_rms_cap_dbfs=PRESENT_RMS_CAP_DBFS, present_a_cap_db=PRESENT_A_CAP_DB,
                           present_a_floor_db=PRESENT_A_FLOOR_DB, present_gain_db={}, presentation_source={})
    paths = AudioLDM_IEC.save_generation_audio(
        stub, [(None, low_loud[None, :]), (None, bright[None, :]), (None, quiet[None, :]), (None, faint[None, :])],
        tmp_a, "t")
    p_low, p_bright, p_quiet, p_faint = [sf.read(p)[0] for p in paths]
    full_low = sf.read(os.path.join(tmp_a, "t_gen000_ind00.wav"))[0]
    check("提示用：低く大きい音は RMS の上限まで", abs(rms_db(p_low) - PRESENT_RMS_CAP_DBFS) < 0.05, f"{rms_db(p_low):.2f}")
    check("提示用：明るく大きく聞こえる音は A 特性の上限まで", abs(a_weight_db(p_bright) - PRESENT_A_CAP_DB) < 0.05,
          f"{a_weight_db(p_bright):.2f}")
    check("提示用の小さい音はそのまま", abs(rms_db(p_quiet) - rms_db(quiet)) < 0.05)
    check("分析用の全長の音は下げない", abs(rms_db(full_low) - rms_db(low_loud)) < 0.05, f"{rms_db(full_low):.2f}")
    check("提示用：小さすぎる音は下限まで上げる", abs(a_weight_db(p_faint) - PRESENT_A_FLOOR_DB) < 0.1,
          f"{a_weight_db(p_faint):.2f}")
    full_faint = sf.read(os.path.join(tmp_a, "t_gen000_ind03.wav"))[0]
    check("分析用の全長の音は上げない", abs(rms_db(full_faint) - rms_db(faint)) < 0.05)
    check("音量を変えた音を記録する（下げたら負、上げたら正）",
          sorted(stub.present_gain_db) == sorted(paths[:2] + paths[3:])
          and stub.present_gain_db[paths[0]] < 0 and stub.present_gain_db[paths[3]] > 0)
    # テスト用の画面は IECInterface.__init__ を通らないので、セッション情報を作る処理の中身で確かめる
    import inspect
    from audioldm.iec_gradio import IECInterface
    src_init = inspect.getsource(IECInterface.__init__)
    check("上限と下限をセッションに記録する", '"present_rms_cap_dbfs"' in src_init and '"present_a_cap_db"' in src_init
          and '"present_a_floor_db"' in src_init)

    print("\n[12] 右で続けて進める回数の下限（study_v11、P・N）と試行の番号（P・N・T）")
    from audioldm.study_ui import MIN_RIGHT_STEPS, TRIAL_NOTE  # noqa: E402
    check("下限の既定は 2", MIN_RIGHT_STEPS == 2)
    runs12 = {}
    for cond in ("P", "N"):
        tmp = tempfile.mkdtemp()
        _, c, itf = make(tmp, cond)
        st, back = [], []
        c.generate_left(); back.append(c.can_back_left())
        st.append(c.start_right(0)); back.append(c.can_back_left())
        c.toggle_right(0, [])
        st.append(c.decide(c.history_choices()[0], text_mode=False))     # 一度も届いていない
        st.append(c.back_left([1]))
        st.append(c.next_right([1])); back.append(c.can_back_left())
        st.append(c.next_right([2])); back.append(c.can_back_left())
        st.append(c.back_left([3])); back.append(c.can_back_left())     # 戻っても数え直さない（study_v15）
        st.append(c.start_right(1)); back.append(c.can_back_left())     # 右へ進むたびに数え直す
        st.append(c.back_left([0]))
        st.append(c.generate_left())                                     # やり直しは止めない
        c.start_right(2)
        st.append(c.decide(c.history_choices()[-1], text_mode=False))   # 一度届いていれば決められる
        runs12[cond] = dict(st=st, back=back, decided=c.decided, tmp=tmp, itf=itf)
        check(f"{cond}: 戻れるのは右で2回進めた後だけ（右へ進むたびに数え直す。戻っても数え直さない）",
              back == [False, False, False, True, True, False], str(back))
        check(f"{cond}: 右に出すたびに、あと何回かを添える",
              st[0].endswith(MSG["right_steps_left_first"].format(k=2))
              and st[3].endswith(MSG["right_steps_left_first"].format(k=1))
              and st[4] == MSG["right_shown"].format(n=6) + MSG["right_steps_done_first"]
              and st[6].endswith(MSG["right_steps_left"].format(k=2)), str([st[0], st[3], st[4], st[6]]))
        # 届いたその回だけ添える（12-09）。3 回目以降は言わない。2 つ目の区間で届いたときは「← 初期値を引き直す」だけ
        _, c2, _ = make(tempfile.mkdtemp(), cond)
        c2.generate_left(); c2.start_right(0)
        m = [c2.next_right([0]), c2.next_right([0]), c2.next_right([0])]
        c2.back_left([0]); c2.start_right(0)
        m += [c2.next_right([0]), c2.next_right([0])]
        check(f"{cond}: 使えるようになったその回だけ知らせる",
              m[1].endswith(MSG["right_steps_done_first"]) and m[2] == MSG["right_shown"].format(n=6)
              and m[4].endswith(MSG["right_steps_done"]) and not m[4].endswith(MSG["right_steps_done_first"]),
              str(m))
        check(f"{cond}: 届く前は決められない", st[1] == MSG["decide_before_steps"].format(m=2), st[1])
        check(f"{cond}: 届く前の「← 初期値を引き直す」は断る", st[2] == MSG["back_too_early"].format(k=2)
              and st[7] == MSG["back_too_early"].format(k=2), str([st[2], st[7]]))
        check(f"{cond}: 左の「候補を出す」（やり直し）は止めない", st[8] == MSG["left_shown"].format(n=6), st[8])
        check(f"{cond}: 一度届いていれば、今の区間が届いていなくても決められる",
              runs12[cond]["decided"] and "決めました" in st[9], st[9])
        log = json.load(open(os.path.join(tmp, "interaction_log.json"), encoding="utf-8"))
        check(f"{cond}: 断った操作をログに残す",
              sum(e["action"] == "back_left_too_early" for e in log) == 2
              and sum(e["action"] == "decide_before_steps" for e in log) == 1)
        meta = json.load(open(os.path.join(tmp, "session_meta.json"), encoding="utf-8"))
        check(f"{cond}: 下限をセッションに残す", meta.get("min_right_steps") == 2 and meta.get("ui") == UI_VERSION)
        from summarize_study_logs import summarize_session as _sum3  # noqa: E402
        r = _sum3(Path(tmp))
        check(f"{cond}: 集計：区間ごとの回数 2+0+0・最大 2・断った回数",
              (r["right_run_evolves"], r["max_run_evolve"], r["n_back_too_early"], r["n_decide_before_steps"])
              == ("2+0+0", 2, 2, 1),
              str((r["right_run_evolves"], r["max_run_evolve"], r["n_back_too_early"], r["n_decide_before_steps"])))
    check("P と N で状況欄の文が同じ", runs12["P"]["st"] == runs12["N"]["st"])
    hits = sorted({w for k in ("right_steps_left", "right_steps_left_first", "back_too_early", "decide_before_steps",
                               "right_steps_done", "right_steps_done_first")
                   for w in FORBIDDEN if w in MSG[k]} | {w for w in FORBIDDEN if w in TRIAL_NOTE})
    check("新しい文に専門用語がない", not hits, str(hits))
    _, cT, _ = make(tempfile.mkdtemp(), "T")
    cT.generate_text("やさしいピアノ"); cT.star(0)
    check("T は下限と関係なく決められる", "決めました" in cT.decide(cT.history_choices()[0], text_mode=True))
    for cond in ("P", "N", "T"):
        itf = make_interface(tempfile.mkdtemp())
        itf.iec_system = StubSystem()
        itf.session_meta = {"condition": cond, "participant_id": "TEST", "population_size": 6}
        mode = "text_baseline" if cond == "T" else "two_axis"
        demo, _ = create_study_interface(mode, population_size=6, method_label="方法2", task_keyword="元気",
                                         interface=itf, trial_label="試行 2/6")
        md = [b.value for b in demo.blocks.values() if isinstance(b, gr.Markdown)]
        check(f"{cond}: 見出しに試行の番号と方法名、その下に独立の一文",
              any(v.startswith("### 試行 2/6　方法2") for v in md) and TRIAL_NOTE in md, str(md[:2]))
        hits = sorted({w for t in texts_of(demo) for w in FORBIDDEN if w in t})
        check(f"{cond}: 文言に専門用語がない", not hits, str(hits))
    demo0, _, _ = make(tempfile.mkdtemp(), "P")
    check("試行の番号を渡さなければ（練習）一文を出さない",
          not any(isinstance(b, gr.Markdown) and b.value == TRIAL_NOTE for b in demo0.blocks.values()))
    backs = [b for b in demo0.blocks.values() if isinstance(b, gr.Button) and b.value == BACK_LABEL]
    check(f"「{BACK_LABEL}」は最初はグレー（押すと理由が出る。study_v14 から押せなくはしない）",
          len(backs) == 1 and backs[0].interactive is not False and "btn-off" in (backs[0].elem_classes or []))

    print("\n[13] 選んだ時点で「残した音」に入り、取り消すと外れる（study_v14、P・N）。T の ★ も同じ扱い")
    from audioldm.study_ui import STAR, STARRED, _list_outputs  # noqa: E402
    check("版は study_v15", UI_VERSION == "study_v15")
    runs13 = {}
    for cond in ("P", "N"):
        tmp = tempfile.mkdtemp()
        demo13, c13, itf13 = make(tmp, cond)
        labels13 = [b.value for b in demo13.blocks.values() if isinstance(b, gr.Button)]
        check(f"{cond}: 「★ 残す」のボタンがない", not any("残す" in v for v in labels13), str(set(labels13)))
        c13.generate_left()
        m1 = c13.pick_left(2)
        h1 = c13.history_choices()
        upd = _list_outputs(c13)
        check(f"{cond}: 左で選んだ時点で一覧に入り、選ばれた状態になる（試聴の欄は空に）",
              len(h1) == 1 and "左 1回目の3" in h1[0] and upd[0].get("value") == h1[0]
              and upd[1].get("value", "x") is None, f"{h1} / {upd}")
        c13.pick_left(4)
        h2 = c13.history_choices()
        check(f"{cond}: 左で選び直すと、前の音は一覧から外れる",
              len(h2) == 1 and "左 1回目の5" in h2[0] and c13.list_value() == h2[0], str(h2))
        c13.start_right(4)
        check(f"{cond}: 右へ進んだ音はそのまま残る（「この音で探す」で重ねて入らない）",
              len(c13.history_choices()) == 1, str(c13.history_choices()))
        keys = [h["key"] for h in itf13.selection_history]
        fresh = [j for j in range(6) if itf13._sound_key(itf13.current_results[j][0]) not in keys]
        a, b = fresh[0], fresh[1]
        sel, _ = c13.toggle_right(a, [])
        sel, _ = c13.toggle_right(b, sel)
        n_after_pick = len(c13.history_choices())
        focus, top = c13.list_value(), c13.history_choices()[0]
        sel, _ = c13.toggle_right(b, sel)          # 取り消し
        n_after_unpick = len(c13.history_choices())
        check(f"{cond}: 右で選ぶと一覧に入り、最後に選んだ音が選ばれた状態になる",
              n_after_pick == 3 and focus == top and f"右 1回目の{b + 1}" in top, f"{n_after_pick} / {focus}")
        check(f"{cond}: 右で取り消すと一覧から外れ、選ばれた状態も外れる",
              n_after_unpick == 2 and c13.list_value() is None, f"{n_after_unpick} / {c13.list_value()}")
        c13.next_right(sel)
        sel2, _ = c13.toggle_right(0, [])
        c13.toggle_right(0, sel2)
        check(f"{cond}: 次の候補を出した後は、前に選んだ音は外れない",
              any(f"右 1回目の{a + 1}" in h for h in c13.history_choices()), str(c13.history_choices()))
        log = json.load(open(os.path.join(tmp, "interaction_log.json"), encoding="utf-8"))
        rem = [e for e in log if e["action"] == "history_remove"]
        nos = [e["history_no"] for e in log if e["action"] == "history_add"]
        check(f"{cond}: 外したことをログに残す（左の選び直し・右の取り消し）",
              [e["cause"] for e in rem][:2] == ["repick", "unpick"], str([e["cause"] for e in rem]))
        check(f"{cond}: 履歴の番号は外しても重ならない（通し番号）", nos == list(range(1, len(nos) + 1)), str(nos))
        from summarize_study_logs import first_pick as _fp2, summarize_session as _sum13  # noqa: E402
        check(f"{cond}: 集計の最初の音は、選び直した後の音（外れた音は飛ばす）",
              _fp2(log) == (c13.left_paths[4], "ガチャ1回目 候補4"), str(_fp2(log)))
        r13 = _sum13(Path(tmp))
        check(f"{cond}: 集計の件数は、入れた数から外した数を引く",
              r13["n_history"] == len(c13.history_choices()) and r13["n_history_removed"] == len(rem),
              f"{r13['n_history']} / {len(c13.history_choices())} / {r13['n_history_removed']}")
        c13.toggle_right(1, [])
        c13.next_right([1])
        c13.decide(c13.history_choices()[0], text_mode=False)
        import subprocess  # noqa: E402
        chk = subprocess.run([sys.executable, str(Path(__file__).parent / "check_session_log.py"), tmp],
                             capture_output=True, text=True)
        # テスト用の生成器は音のファイルを書かないので、ファイルが「ない」という指摘は数えない
        ng = [ln for ln in chk.stdout.splitlines() if "❌" in ln and "問題" not in ln
              and "見つかりません" not in ln and "ありません" not in ln]
        check(f"{cond}: 点検スクリプトが、外した音のあるログを通す（番号・件数・確定した音）",
              not ng and "取り消しで外した音" in chk.stdout and "確定した音は履歴にある" in chk.stdout, str(ng))
        runs13[cond] = c13
    _, c13t, itf13t = make(tempfile.mkdtemp(), "T")
    c13t.generate_text("やさしいピアノ")
    m_on = c13t.star(3)
    focus_t = c13t.list_value()
    m_off = c13t.star(3)
    check("T: ★ で一覧に入り、選ばれた状態になる",
          m_on.startswith("★ ") and focus_t is not None and "生成 1回目の4" in focus_t, f"{m_on} / {focus_t}")
    check("T: もう一度押すと一覧から外れる", m_off.endswith("から外しました。") and c13t.history_choices() == []
          and c13t.list_value() is None, m_off)
    c13t.star(1); c13t.star(5)
    check("T: ★ の付いた枠が分かる（ボタンの表示に使う）", c13t.starred() == [1, 5], str(c13t.starred()))
    c13t.generate_text("明るいギター")
    check("T: 生成し直すと ★ の印は消え、残した音は一覧に残る",
          c13t.starred() == [] and len(c13t.history_choices()) == 2, str(c13t.history_choices()))
    check("T: ★ のボタンの言葉（取り消し方を書く）", STAR == "★ 残す" and "取り消し" in STARRED)
    for cond in ("P", "T"):
        itf = make_interface(tempfile.mkdtemp())
        itf.iec_system = StubSystem()
        itf.session_meta = {"condition": cond, "participant_id": "TEST", "population_size": 6}
        demo, _ = create_study_interface("text_baseline" if cond == "T" else "two_axis", population_size=6,
                                         method_label="方法1", task_keyword="元気", interface=itf)
        radio = next(b for b in demo.blocks.values() if isinstance(b, gr.Radio))
        trig = [t for d in demo.config["dependencies"] for t in d["targets"] if t[0] == radio._id]
        check(f"{cond}: 一覧の試聴は、参加者が押したとき（input）だけ。プログラムからの変更（change）では鳴らさない",
              ("input" in [t[1] for t in trig]) and ("change" not in [t[1] for t in trig]), str(trig))

    print("\n[14] 状況欄の赤・グレーのボタン・経過時間・波形の位置から再生（study_v14、P・N・T 共通）")
    from audioldm.study_ui import (BTN_OFF, PLAY_HEAD, STUDY_CSS, Err, _status, clock_html)  # noqa: E402
    _, ce, _ = make(tempfile.mkdtemp(), "P")
    errs = [ce.next_right([0]), ce.start_right(None), ce.pick_left(0)]
    ce.generate_left()
    errs += [ce.start_right(None), ce.toggle_right(0, [])[1]]
    ce.pick_left(0); ce.start_right(0)
    errs += [ce.next_right([]), ce.back_left([1]), ce.decide(None, text_mode=False),
             ce.decide(ce.history_choices()[0], text_mode=False), ce.pick_left(1)]
    check("断る文はすべて赤く出す印（Err）付き", all(isinstance(m, Err) for m in errs),
          str([(type(m).__name__, m[:14]) for m in errs]))
    oks = [ce.toggle_right(1, [])[1]]
    ce.next_right([1])
    oks.append(ce.next_right([1]))
    check("ふつうの文は印なし", not any(isinstance(m, Err) for m in oks), str(oks))
    check("pick_left は右にいる間、左からやり直す方法を言う", errs[-1] == MSG["left_not_now"], errs[-1])
    u_err, u_err2, u_ok = _status(errs[0]), _status(errs[0]), _status(oks[0])
    check("状況欄：赤のときは status-error、続けて出すと光り方を入れ替える",
          "status-error" in u_err["elem_classes"] and "status-error" in u_err2["elem_classes"]
          and set(u_err["elem_classes"]) != set(u_err2["elem_classes"]), f"{u_err['elem_classes']} / {u_err2['elem_classes']}")
    check("状況欄：ふつうの文に戻ると赤を外す", u_ok["elem_classes"] == ["status-line"], str(u_ok["elem_classes"]))
    check("赤とグレーの見た目を CSS に書く", ".status-error" in STUDY_CSS and "button.btn-off" in STUDY_CSS)
    _, cb, _ = make(tempfile.mkdtemp(), "N")
    r0 = (cb.start_ready(), cb.next_ready([]), cb.back_ready([]), cb.decide_ready(False))
    cb.generate_left()
    r1 = cb.start_ready()
    cb.pick_left(3)
    r2 = cb.start_ready()
    cb.start_right(3)
    r3 = (cb.start_ready(), cb.next_ready([]), cb.next_ready([2]), cb.back_ready([2]))
    cb.next_right([2]); cb.next_right([2])
    r4 = (cb.back_ready([2]), cb.back_ready([1, 2]), cb.back_ready([]))
    cb.list_choice = None
    r5 = cb.decide_ready(False)
    cb.list_choice = cb.history_choices()[0]
    r6 = cb.decide_ready(False)
    check("使えるか：最初は全部グレー", r0 == (False, False, False, False), str(r0))
    check("使えるか：「この音で探す」は左で選んでから", (r1, r2) == (False, True), str((r1, r2)))
    check("使えるか：右では「次の候補を出す」は選んでから、「← 初期値を引き直す」は2回進めるまでグレー",
          r3 == (False, False, True, False), str(r3))
    check("使えるか：「← 初期値を引き直す」は 1 つだけ選んでいるとき（2 つ以上・0 はグレー）", r4 == (True, False, False), str(r4))
    check("使えるか：「これに決める」は一覧で選んでから", (r5, r6) == (False, True), str((r5, r6)))
    cb.min_search_seconds = 600
    check("使えるか：最低時間の前の「これに決める」はグレー", not cb.decide_ready(False))
    for cond in ("P", "N", "T"):
        demo, c14, _ = make(tempfile.mkdtemp(), cond)
        bl = list(demo.blocks.values())
        btn = {b.value: b for b in bl if isinstance(b, gr.Button)}
        names = ["これに決める"] + (["生成"] if cond == "T" else [START_LABEL, NEXT_LABEL, BACK_LABEL])
        check(f"{cond}: 最初に使えないボタンはグレーで始まる（押せなくはしない）",
              all(BTN_OFF in (btn[n].elem_classes or []) and btn[n].interactive is not False for n in names),
              str({n: btn[n].elem_classes for n in names}))
        clocks = [b for b in bl if isinstance(b, gr.HTML) and "study-clock" in (b.value or "")]
        check(f"{cond}: 見出しの横に経過時間（始める前は 0:00）",
              len(clocks) == 1 and "経過時間 0:00" in clocks[0].value and 'data-elapsed=""' in clocks[0].value,
              str([b.value for b in clocks]))
        if cond == "T":
            gen = btn["生成"]
            box = next(b for b in bl if isinstance(b, gr.Textbox) and b.visible is not False)
            trig = [(t[1], d["outputs"]) for d in demo.config["dependencies"] for t in d["targets"] if t[0] == box._id]
            check("T: 入力欄が変わるたびに「生成」のグレーを描き直す",
                  any(ev == "change" and gen._id in outs for ev, outs in trig), str(trig))
    import datetime as _dt2
    _, ck, _ = make(tempfile.mkdtemp(), "P")
    ck.limit_seconds = 300
    ck.generate_left()
    ck.started_at -= _dt2.timedelta(seconds=125)
    h = clock_html(ck)
    check("経過時間：最初の操作からの秒と上限を渡す（数え上げはブラウザ）",
          'data-elapsed="125' in h and 'data-limit="300"' in h and "経過時間 2:05" in h, h)
    check("経過時間：ブラウザで受け取った時刻から数える（時計のずれに左右されない）",
          "performance.now()" in PLAY_HEAD and "dataset.elapsed" in PLAY_HEAD)
    check("波形を押せるようにする（v8〜v13 の pointer-events: none をやめる）",
          ".cell .waveform-container { pointer-events: none; }" not in STUDY_CSS)
    check("波形を押したら、止まっていれば再生を押す（鳴っていればそのまま位置だけ動く）",
          "closest('.waveform-container')" in PLAY_HEAD and "!isPlaying(b)" in PLAY_HEAD)

    print("\n" + "=" * 56)
    print("✅ 全て成功" if ok else "❌ 失敗あり")
    print("=" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
