"""同じ出発点の間は、一度注入した説明文を引き直さないことの検証（モデル不要）。

2026-11-16 に見つかった問題の回帰テスト:
- N は c*・x_T・α が固定なので、注入が前の世代と同じ説明文を引くと、前に聴いたのと
  まったく同じ音がもう一度出ていた（実験のプールで 6個×5世代なら 82% のセッション）
  → 同じ出発点の間は注入済みの説明文を除いて引く（P・N 共通）
- 記録は新しい出発点（初期化の引き直し）で消え、ガチャへの持ち帰りでは消えない
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from audioldm.iec import genotype_provenance  # noqa: E402
from test_return_anchor import NOOP, start  # noqa: E402

INJECT_ORIGINS = ("init_inject", "inject")


def injected(itf) -> list:
    """この世代で新しく注入された説明文。P のエリート（前の世代で選んだ注入の音を
    そのまま残したもの）は新しい注入ではないので数えない。"""
    return [g.source_prompt for g in itf.iec_system.population.current_generation
            if genotype_provenance(g)["origin"] in INJECT_ORIGINS
            and not genotype_provenance(g).get("elite")]


def evolve(itf, sel):
    itf.evolve_generation(sel, 0.0, 0.0, 1, p_mut=0.7, mutation_mu_min=0.15,
                          mutation_mu_max=0.35, random_sample_count=2, x_T_mode="shared",
                          progress=NOOP)


def main() -> int:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        print(f"  {'✅' if cond else '❌'} {label}{(' / ' + detail) if detail else ''}")
        ok = ok and cond

    for trial in range(5):
        print(f"\n[N 試行 {trial + 1}] 5世代 → 持ち帰り → 1世代（代用プール 50 件に収まる 46 件）")
        itf = start(tempfile.mkdtemp(), feedback=False)
        seen = list(injected(itf))
        for sel in ([0, 1], [2], [3, 4], [5], [1]):
            evolve(itf, sel)
            seen += injected(itf)
        itf.return_to_gacha([2], 6, progress=NOOP)
        itf.select_seed_winner("候補 0", 0.4, progress=NOOP)
        seen += injected(itf)
        for sel in ([4],):
            evolve(itf, sel)
            seen += injected(itf)
        check("同じ説明文を2度注入しない（持ち帰りをはさんでも）", len(seen) == len(set(seen)),
              f"{len(seen)} 件中 {len(set(seen))} 種類")
        sounds = [itf._sound_key(g) for g in itf.iec_system.population.current_generation]
        check("最後の世代に同じ音がない", len(sounds) == len(set(sounds)))

    print("\n[P] 2世代（エリート以外の注入で重複しない）")
    itf = start(tempfile.mkdtemp(), feedback=True, follow=0.6)
    seen = list(injected(itf))
    for sel in ([0, 1], [2], [3]):
        evolve(itf, sel)
        seen += injected(itf)
    check("P でも同じ説明文を2度注入しない", len(seen) == len(set(seen)), str(len(seen)))

    # 2026-11-24：同じ世代で、変異と注入（または変異どうし）が同じ説明文を引いていた
    print("\n[P] 1世代の中で、変異・注入の説明文が重ならない（代用プール 50 件、20世代）")
    itf = start(tempfile.mkdtemp(), feedback=True, follow=0.6)
    dup_gens, n_mut = 0, 0
    for g in range(20):
        itf.evolve_generation([g % 6], 0.0, 0.0, 1, p_mut=0.7, mutation_mu_min=0.4,
                              mutation_mu_max=0.5, random_sample_count=2, x_T_mode="shared",
                              progress=NOOP)
        drawn = []
        for ind in itf.iec_system.population.current_generation:
            md = ind.metadata
            if md.get("elite"):
                continue
            if md.get("pool_prompt"):
                drawn.append(md["pool_prompt"]); n_mut += 1
            elif md.get("operation") == "random_sample":
                drawn.append(md["rand_prompt"])
        dup_gens += len(drawn) != len(set(drawn))
    check("どの世代でも、変異・注入で引いた説明文がすべて違う", dup_gens == 0 and n_mut > 0,
          f"重なった世代 {dup_gens}/20、変異 {n_mut} 体")

    print("\n[引き直し] 新しい出発点で記録が消える")
    sysm = itf.iec_system
    before = len(sysm._injected_prompts)
    itf.run_seed_selection("", 6, per_candidate_c=True, progress=NOOP)
    check("初期化の引き直しで記録が空になる", sysm._injected_prompts == [], f"{before} → 0")
    itf.select_seed_winner("候補 1", 0.4, progress=NOOP)
    check("新しい出発点の注入が記録される", len(sysm._injected_prompts) == len(injected(itf)) > 0)

    print("\n[使い切り] 説明文が尽きても、必ず必要な数を返す")
    sysm._injected_prompts = list(sysm._effective_pool(None))
    picked = sysm._sample_inject_prompts(3, ref_embedding=sysm._conditioning_c_base)
    check("3件返る", len(picked) == 3, str(picked))

    print("\n" + "=" * 56)
    print("✅ 全て成功" if ok else "❌ 失敗あり")
    print("=" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
