"""選んだ音の履歴（＝最終候補）の検証（モデル不要）。

- 左で出発点を選ぶ／右で親に選ぶ／ガチャへ持ち帰る と、その音が自動で履歴に入る
- 同じ音（エリートの選び直し、出発点＝ガチャで選んだ音）は重複させない
- 「★ 残す」で選ばなかった音も足せる
- 履歴から1つを確定すると、出自・履歴の件数とともにディスクに残る
- 両 UI が組み上がり、選択イベントの後に履歴の表示が更新される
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

import audioldm.iec_gradio as ig  # noqa: E402
from audioldm.iec_demo_gradio import (  # noqa: E402
    build_history_area, create_demo_interface, create_text_baseline_interface)
from test_exp5_interaction_log import make_interface  # noqa: E402
from test_iec_final_and_autosave import StubSystem  # noqa: E402


def fns_by_name(demo, name):
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    return [f.fn for f in fns if getattr(f.fn, "__name__", "") == name]


def main() -> int:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        print(f"  {'✅' if cond else '❌'} {label}{(' / ' + detail) if detail else ''}")
        ok = ok and cond

    nop = lambda *a, **k: None  # noqa: E731
    tmp = tempfile.mkdtemp()
    itf = make_interface(tmp)
    itf.iec_system = StubSystem()
    log_path = os.path.join(tmp, "interaction_log.json")
    kw = dict(p_mut=0.7, mutation_mu_min=0.15, mutation_mu_max=0.35,
              random_sample_count=2, x_T_mode="shared", progress=nop)

    def hist():
        return itf.selection_history

    print("[1] 左で出発点を選ぶと履歴に入る")
    itf.run_seed_selection("", 4, "", per_candidate_c=True, progress=nop)
    check("ガチャを回しただけでは入らない", len(hist()) == 0)
    itf.select_seed_winner("候補 2", 0.4, progress=nop)
    check("出発点（ガチャ候補2）が入った",
          len(hist()) == 1 and hist()[0]["source"] == "gacha"
          and hist()[0]["reason"] == "selected", hist()[0]["label"])

    print("\n[2] 右で親に選ぶと入る。出発点と同じ音は重複させない")
    itf.evolve_generation([0, 3], 0.0, 0.0, 1, **kw)
    labels = [h["label"] for h in hist()]
    check("個体0（＝出発点と同じ音）は足さず、個体3だけ足す",
          len(hist()) == 2 and labels[1] == "第0世代 個体3", str(labels))
    check("個体3は reason=selected", hist()[1]["reason"] == "selected")

    print("\n[3] エリートを選び直しても重複しない")
    from audioldm.iec import genotype_provenance
    elite_i = next(i for i, (g, _) in enumerate(itf.current_results)
                   if genotype_provenance(g)["elite"])
    other_i = next(i for i, (g, _) in enumerate(itf.current_results)
                   if genotype_provenance(g)["origin"] == "evolved")
    itf.evolve_generation([elite_i, other_i], 0.0, 0.0, 1, **kw)
    check("エリートは足さず、新しい個体だけ足す",
          len(hist()) == 3 and hist()[2]["label"] == f"第1世代 個体{other_i}",
          str([h["label"] for h in hist()]))

    print("\n[4] ガチャへ持ち帰った個体が入る")
    back_i = next(i for i, (g, _) in enumerate(itf.current_results)
                  if genotype_provenance(g)["origin"] == "inject")
    itf.return_to_gacha([back_i], 4, progress=nop)
    check("reason=returned で入る",
          len(hist()) == 4 and hist()[3]["reason"] == "returned", hist()[3]["label"])

    print("\n[5] ★ 残す（選ばなかった音）と表示")
    with gr.Blocks() as demo:
        outputs, make_star, refresh = build_history_area(itf, itf.finalize_iec, intro="")
    star = make_star(lambda: itf.make_gacha_final_pick(1))
    res = star()
    check("★で足せる", len(hist()) == 5 and hist()[4]["reason"] == "star", res[-1])
    res = star()
    check("同じ音の★は足さない", len(hist()) == 5 and "既に" in res[-1], res[-1])
    res = make_star(lambda: itf.make_gacha_final_pick(99))()
    check("範囲外は足さない", len(hist()) == 5, res[-1])
    choices = itf.history_choices()
    check("表示は新しい順", choices[0].startswith("#5") and choices[-1].startswith("#1"),
          choices[0])
    check("ラベルから引ける", itf.history_item(choices[2])["no"] == 3)
    check("不正なラベルは None", itf.history_item("x") is None and itf.history_item(None) is None)
    upd, _ = refresh()
    check("refresh が選択肢を返す", upd.get("choices") == choices)

    print("\n[6] 履歴から確定")
    decide = fns_by_name(demo, "decide")[0]
    on_pick = fns_by_name(demo, "on_pick")[0]
    check("選択肢を選ぶと試聴に読み込む", on_pick(choices[1]).get("value") == hist()[3]["path"])
    msg = decide(None)
    check("未選択なら警告", "選んでください" in msg.get("value", ""))
    decide(choices[1])   # #4（ガチャへ持ち帰った個体）
    disk = json.load(open(log_path, encoding="utf-8"))
    adds = [e for e in disk if e["action"] == "history_add"]
    check("ディスク上に history_add が5件", len(adds) == 5,
          str([e["reason"] for e in adds]))
    fin = [e for e in disk if e["action"] == "iec_final"][-1]
    check("確定したのは #4・出自と履歴の件数つき",
          fin["label"] == hist()[3]["label"] and fin["history_size"] == 5
          and fin["provenance"]["origin"] == "inject", fin["label"])

    print("\n[7] 手打ち条件: ★だけで入り、生成時のプロンプトを持つ")
    itf.text_baseline_audio_paths = [os.path.join(tmp, f"text001_ind{i:02d}_present.wav")
                                     for i in range(3)]
    itf._text_baseline_round = 1
    itf._text_baseline_last_prompt = {"ja": "暖かいピアノ", "en": "warm piano"}
    n = len(hist())
    with gr.Blocks() as demo2:
        _, make_star2, _ = build_history_area(itf, itf.finalize_text_baseline, intro="")
    make_star2(lambda: itf.make_text_final_pick(1))()
    check("★で入る・プロンプトつき", len(hist()) == n + 1
          and hist()[-1]["prompt"] == "暖かいピアノ")
    check("表示にプロンプトが出る", "「暖かいピアノ」" in itf.history_choices()[0])

    print("\n[8] 両 UI が組み上がる")
    ig.AudioLDM_IEC = lambda **kw: StubSystem()
    out = os.path.join(tmp, "ui")
    d1 = create_demo_interface(translate_backend="none", output_dir=out)
    d2 = create_text_baseline_interface(translate_backend="none", output_dir=out)
    check("提案条件: ★（右6＋左10）", len(fns_by_name(d1, "_star")) == 16,
          f"{len(fns_by_name(d1, '_star'))}")
    check("提案条件: 選択イベント3つの後に履歴を更新", len(fns_by_name(d1, "refresh")) == 3)
    check("手打ち条件: ★6", len(fns_by_name(d2, "_star")) == 6)

    print("\n" + "=" * 56)
    print("✅ 全て成功" if ok else "❌ 失敗あり")
    print("=" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
