"""c* の追随（anchor_follow）の検証（モデル不要）。

- anchor_follow=0 では c* が動かない（従来どおり）
- anchor_follow>0 では、c* が選択個体の球面重心へちょうどその割合だけ寄る
- 寄せた後の c* が、注入の中心と外挿の下限の基準になる
- 追随後の注入は選択の履歴を受け継ぐ（carries_selection）
- 新しく始め直すと追随の回数がリセットされる
- 進化ログに錨の移動量（anchor_cos_to_start）が残る
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from audioldm.iec import genotype_provenance  # noqa: E402
from test_exp5_interaction_log import make_interface  # noqa: E402
from test_iec_final_and_autosave import StubSystem  # noqa: E402
from test_initialization_keep_base import StubIEC  # noqa: E402


def unit(v):
    return F.normalize(v.flatten().float(), dim=0)


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(float(torch.dot(unit(a), unit(b))), -1, 1))))


def main() -> int:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        print(f"  {'✅' if cond else '❌'} {label}{(' / ' + detail) if detail else ''}")
        ok = ok and cond

    def setup():
        iec = StubIEC()
        c_star = iec._encode_text_single("start point")
        iec.initialize_population_conditioning(
            prompt="start point", slerp_alpha=0.4, x_T_seed=1,
            base_embedding=c_star, x_T_mode="shared")
        return iec, c_star

    kw = dict(p_mut=0.0, elite_count=1, random_sample_count=2, x_T_mode="shared",
              crossover_type="extrapolate")

    print("[1] anchor_follow=0 では c* は動かない")
    iec, c_star = setup()
    _, conv = iec.evolve_population_conditioning([1, 3], anchor_follow=0.0, **kw)
    check("c* は出発点のまま", angle(iec._conditioning_c_base, c_star) < 1e-3)
    check("anchor_cos_to_start = 1.0", abs(conv["anchor_cos_to_start"] - 1.0) < 1e-5)
    inj = [g for g in iec.population.current_generation
           if genotype_provenance(g)["origin"] == "inject"]
    check("注入は選択の履歴なし", all(not genotype_provenance(g)["carries_selection"] for g in inj))

    print("\n[2] anchor_follow=0.5 で、選択の重心へちょうど半分寄る")
    iec, c_star = setup()
    sel = [iec.population.current_generation[i] for i in (1, 3)]
    centroid = F.normalize(sum(unit(g.embedding) for g in sel), dim=0)
    theta = angle(c_star, centroid)
    _, conv = iec.evolve_population_conditioning([1, 3], anchor_follow=0.5, **kw)
    moved = iec._conditioning_c_base
    check("c* から θ/2 動いた", abs(angle(moved, c_star) - theta / 2) < 0.05,
          f"θ={theta:.2f}° / 移動 {angle(moved, c_star):.2f}°")
    check("重心まで残り θ/2", abs(angle(moved, centroid) - theta / 2) < 0.05)
    check("c* は単位ノルム", abs(float(moved.norm()) - 1) < 1e-5)
    check("anchor_cos_to_start が移動を表す",
          abs(conv["anchor_cos_to_start"] - float(np.cos(np.radians(theta / 2)))) < 1e-4,
          f"{conv['anchor_cos_to_start']:.4f}")

    print("\n[3] 寄せた後の c* が注入と下限の基準になる")
    gen = iec.population.current_generation
    inj = [g for g in gen if genotype_provenance(g)["origin"] == "inject"]
    d_new = np.mean([angle(g.embedding, moved) for g in inj])
    d_old = np.mean([angle(g.embedding, c_star) for g in inj])
    check("注入は新しい c* の近くにある", d_new < d_old, f"新 {d_new:.1f}° / 旧 {d_old:.1f}°")
    ext = [g for g in gen if g.metadata.get("operation") == "crossover_conditioning_extrapolate"]
    check("外挿の anchor_cos は新しい c* に対する値",
          all(abs(g.metadata["anchor_cos"] - float(torch.dot(unit(g.embedding), unit(moved)))) < 1e-4
              for g in ext))
    check("追随後の注入は選択の履歴あり・追随1回",
          all(genotype_provenance(g)["carries_selection"]
              and genotype_provenance(g)["anchor_follows"] == 1 for g in inj))

    print("\n[4] 世代を重ねると錨が出発点から離れていく")
    cos_hist = [conv["anchor_cos_to_start"]]
    for _ in range(3):
        _, conv = iec.evolve_population_conditioning([1, 2], anchor_follow=0.5, **kw)
        cos_hist.append(conv["anchor_cos_to_start"])
    check("追随回数 4", iec._anchor_follows == 4)
    check("anchor_cos_to_start が 1 未満で推移", all(c < 1.0 for c in cos_hist),
          str([round(c, 3) for c in cos_hist]))

    print("\n[5] 新しく始め直すとリセット")
    iec.initialize_population_seed_selection(n_candidates=3, per_candidate_c=True)
    check("追随回数 0・錨の履歴なし",
          iec._anchor_follows == 0 and iec._anchor_evolved is False)

    print("\n[6] UI 経由: 設定とログ")
    tmp = tempfile.mkdtemp()
    itf = make_interface(tmp)
    itf.iec_system = StubSystem()
    itf.anchor_follow = 0.3
    c0 = itf.iec_system._encode_text_single("start point")
    itf.current_results = itf.iec_system.initialize_population_conditioning(
        prompt="start point", slerp_alpha=0.4, x_T_seed=1, base_embedding=c0, x_T_mode="shared")
    itf.current_audio_paths = itf.iec_system.save_generation_audio(itf.current_results, tmp, "g0")
    itf.evolve_generation([1, 4], 0.0, 0.0, 1, p_mut=0.7, mutation_mu_min=0.15,
                          mutation_mu_max=0.35, random_sample_count=2, x_T_mode="shared",
                          progress=lambda *a, **k: None)
    ev = [e for e in json.load(open(os.path.join(tmp, "interaction_log.json"), encoding="utf-8"))
          if e["action"] == "evolve"][-1]
    check("evolve ログに anchor_cos_to_start（< 1）",
          isinstance(ev.get("anchor_cos_to_start"), float) and ev["anchor_cos_to_start"] < 1.0,
          f"{ev.get('anchor_cos_to_start')}")

    print("\n" + "=" * 56)
    print("✅ 全て成功" if ok else "❌ 失敗あり")
    print("=" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
