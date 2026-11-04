"""選択非反映条件（--no_feedback）の検証（モデル不要）。

- 第2段階の次世代が毎世代、c* のまわりの注入だけになる（エリート・外挿・変異なし）
- 何を選んでも c* は動かない（anchor_follow を指定していても追随しない）
- x_T は提案条件と同じく共有のまま（第1段階で選んだ質感は保たれる）
- 選んだ音は履歴に入る
- session_meta.json と進化ログに selection_feedback=False が残り、点検スクリプトが通る
- 既定（提案条件）は従来どおり
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from audioldm.iec import genotype_provenance  # noqa: E402
from test_exp5_interaction_log import make_interface  # noqa: E402
from test_iec_final_and_autosave import StubSystem  # noqa: E402


def unit(v):
    return F.normalize(v.flatten().float(), dim=0)


def setup(tmp: str, feedback: bool):
    itf = make_interface(tmp)
    itf.iec_system = StubSystem()
    itf.anchor_follow = 0.6
    itf.selection_feedback = feedback
    itf.session_meta = {"selection_feedback": feedback, "cond_crossover": "extrapolate",
                        "population_size": 6}
    c0 = itf.iec_system._encode_text_single("start point")
    itf.current_results = itf.iec_system.initialize_population_conditioning(
        prompt="start point", slerp_alpha=0.4, x_T_seed=1, base_embedding=c0, x_T_mode="shared")
    itf.current_audio_paths = itf.iec_system.save_generation_audio(itf.current_results, tmp, "g0")
    return itf, c0


def evolve(itf, sel):
    itf.evolve_generation(sel, 0.0, 0.0, 1, p_mut=0.7, mutation_mu_min=0.15,
                          mutation_mu_max=0.35, random_sample_count=2, x_T_mode="shared",
                          progress=lambda *a, **k: None)


def main() -> int:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        print(f"  {'✅' if cond else '❌'} {label}{(' / ' + detail) if detail else ''}")
        ok = ok and cond

    print("[1] 選択非反映: 次世代は毎世代すべて注入")
    tmp = tempfile.mkdtemp()
    itf, c0 = setup(tmp, feedback=False)
    x_T0 = itf.iec_system._conditioning_x_T
    for sel in ([1, 3], [0], [2, 4, 5]):
        evolve(itf, sel)
        gen = itf.iec_system.population.current_generation
        origins = [genotype_provenance(g)["origin"] for g in gen]
        check(f"選択 {sel} → 6個すべて注入", origins == ["inject"] * 6, str(origins))
    check("エリートなし", not any(g.metadata.get("elite") for g in gen))

    print("\n[2] c* は動かない・x_T は共有のまま")
    c_base = itf.iec_system._conditioning_c_base
    check("c* は出発点のまま（anchor_follow=0.6 を指定していても）",
          float(torch.dot(unit(c_base), unit(c0))) > 0.9999)
    check("注入の中心は出発点", all(
        float(torch.dot(unit(g.embedding), unit(c0))) > 0.5 for g in gen))
    check("x_T は第1段階のもの", all(g.x_T is x_T0 for g in gen))
    check("追随の回数 0", getattr(itf.iec_system, "_anchor_follows", 0) == 0)

    print("\n[3] 選んだ音は履歴に入る・ログに残る")
    check("履歴 6 件（2 + 1 + 3）", len(itf.selection_history) == 6, str(len(itf.selection_history)))
    log = json.load(open(os.path.join(tmp, "interaction_log.json"), encoding="utf-8"))
    evs = [e for e in log if e["action"] == "evolve"]
    check("evolve ログに selection_feedback=False", all(e.get("selection_feedback") is False for e in evs))
    check("交叉は none", all(e.get("cond_crossover") == "none" for e in evs),
          str([e.get("cond_crossover") for e in evs]))
    check("記録上もエリート 0・注入 6", all(e["elite_count"] == 0 and e["random_sample_count"] == 6
                                       for e in evs))

    print("\n[4] 点検スクリプトが通る")
    # スタブは音声を書き出さないので、履歴の音声ファイルだけ空で置く
    for e in log:
        if e["action"] == "history_add" and e.get("audio_path"):
            Path(e["audio_path"]).touch()
    json.dump(itf.session_meta, open(os.path.join(tmp, "session_meta.json"), "w"))
    json.dump([], open(os.path.join(tmp, "iec_history.json"), "w"))
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "check_session_log.py"), tmp],
                       capture_output=True, text=True)
    check("選択非反映: 交叉なし・c* 固定", "選択非反映: 交叉なし・c* 固定" in r.stdout)
    check("NG なし（最終音声の未確定は警告のみ）", "❌" not in r.stdout, r.stdout[-300:] if "❌" in r.stdout else "")

    print("\n[5] 既定（提案条件）は従来どおり")
    tmp2 = tempfile.mkdtemp()
    itf2, c0 = setup(tmp2, feedback=True)
    evolve(itf2, [1, 3])
    gen = itf2.iec_system.population.current_generation
    origins = [genotype_provenance(g)["origin"] for g in gen]
    # エリート1（出自は元のまま）＋外挿3＋注入2
    check("外挿の子 3・エリート 1 が並ぶ", origins.count("evolved") == 3
          and sum(bool(g.metadata.get("elite")) for g in gen) == 1, str(origins))
    check("c* が選択の方へ動く",
          float(torch.dot(unit(itf2.iec_system._conditioning_c_base), unit(c0))) < 0.9999)
    ev = [e for e in json.load(open(os.path.join(tmp2, "interaction_log.json"), encoding="utf-8"))
          if e["action"] == "evolve"][-1]
    check("ログは selection_feedback=True・外挿", ev.get("selection_feedback") is True
          and ev.get("cond_crossover") == "extrapolate")

    print("\n" + "=" * 56)
    print("✅ 全て成功" if ok else "❌ 失敗あり")
    print("=" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
