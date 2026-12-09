#!/usr/bin/env python3
"""第2段階の類似度の上昇のうち、選択に起因する部分（修論 6.2 節、2026-12-09）。

2026-09-30 の比較（scripts/exp_search_params.py の比較C：上位を選ぶ／無作為に選ぶ）は、AudioLDM の時期の設定
（AudioLDM の CLAP 空間、要素語のプール、追随なし）で行ったものだった。これを今の設定で測り直す。

設定（第5章の表と同じ。scripts/sim_step_size.py の BASE に μ 0.4〜0.5 を当てたもの）
  - 説明文プール 1,714 文（MusicLDM の CLAP 埋め込み）、説明文の類似度の上限 0.7（下限なし）
  - エリート 1、外挿 3（α 1.1〜1.5、うち 2 体に変異 μ 0.4〜0.5）、注入 2（ρ 0.4）、追随 0.6、外挿の下限 0.45
  - 音のモデル a(c, x_T) = slerp(c, w_x, γ)。γ は sim_step_size.py と同じく x_T の引き直しの距離に合わせる
代理利用者（sim_step_size.py と同じ）
  - 目標 t = slerp(お題の文, その人の好みの説明文, β)、β ∈ {0, 0.35}、お題 3 種 × 200 人
  - 初期化：プールから 6 個（x_T は共通の 1 つ）。「近さ＋判断のぶれ」が最大の音を出発点にする
比べるもの（初期化と第2段階の最初の世代は 3 つで共通＝同じ乱数）
  - 上位：第2段階で「近さ＋ぶれ」の上位 2 個を選ぶ
  - 無作為：第2段階で無作為に 2 個を選ぶ（それ以外の処理は上位と同じ）
  - N：選択を次の生成に反映しない（基準点のまわりへの注入 6 個のみ）
測るもの（ぶれを含まない類似度）。最初の世代（第0世代）と第7世代（48 音）で比べる
  - 聴いた中の最大：その世代までに第2段階で提示された音のうち、目標に最も近い音（利用者が最終選択音にできる音）
  - 世代の最大：その世代の 6 個のうち、目標に最も近い音（09-30 の比較C の max_fitness と同じ量）

第2段階の作り方は scripts/sim_step_size.py の run() の P・N の分岐と同じにしてある（あちらを変えたら、こちらも合わせる）。

使い方: python scripts/sim_selection_contribution.py [--persons 200] [--gens 8]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import sim_step_size as S  # noqa: E402

K = S.N
CFG = {**S.BASE, "mu": (0.4, 0.5)}   # 第5章の設定
FLOOR = 0.45


def stage2(world: "S.World", rng, t, noise, mode: str, gens: int) -> list:
    """1 人分。mode: "top"（上位を選ぶ）/ "random"（無作為に選ぶ）/ "N"（選択を反映しない）。
    戻り値：(聴いた中の最大, 世代の最大) の 2 つの列（g = 0..gens-1）。"""
    E = world.E

    def listen(pop, w):
        true = np.stack([world.sound(c, w) for c in pop]) @ t
        return true, true + rng.normal(0, noise, len(pop))

    def dirs(b, k):
        return [E[i] for i in rng.choice(b, k)] if k > 0 else []

    # 初期化（3 つで共通）
    w = E[rng.integers(len(E))]
    cand = [E[i] for i in rng.choice(len(E), K, replace=False)]
    _, seen = listen(cand, w)
    c_start = cand[int(np.argmax(seen))]
    anchor = c_start.copy()
    b = world.band(anchor)
    pop = [c_start.copy()] + [S.slerp(anchor, d, CFG["inj"]) for d in dirs(b, K - 1)]

    best, trace, gen_max = -2.0, [], []
    for g in range(gens):
        true, seen = listen(pop, w)
        best = max(best, float(true.max()))
        trace.append(best)
        gen_max.append(float(true.max()))
        if g == gens - 1:
            break
        if mode == "random":
            sel = [int(i) for i in rng.choice(K, 2, replace=False)]
        else:
            sel = list(np.argsort(-seen)[:2])
        uns = [i for i in range(K) if i not in sel]
        if mode == "N":
            pop = [S.slerp(anchor, d, CFG["inj"]) for d in dirs(b, K)]
            continue
        v = sum(pop[i] for i in sel)
        anchor = S.slerp(anchor, v / np.linalg.norm(v), CFG["follow"])
        b = world.band(anchor)
        nxt = [pop[sel[0]].copy()]
        fl = [True, True, False]
        rng.shuffle(fl)
        n_inj = K - 1 - len(fl)
        mut_d = dirs(b, sum(fl))
        inj_d = dirs(b, n_inj)
        for f in fl:
            a, bb = pop[rng.choice(uns)], pop[rng.choice(sel)]
            al = rng.uniform(*CFG["ext"])
            ch = S.slerp(a, bb, al)
            if ch @ anchor < FLOOR and bb @ anchor >= FLOOR:
                while al > 1.01 and ch @ anchor < FLOOR:
                    al = 1 + (al - 1) / 2
                    ch = S.slerp(a, bb, al)
            if f:
                ch = S.slerp(ch, mut_d.pop(), rng.uniform(*CFG["mu"]))
            nxt.append(ch)
        for d in inj_d:
            nxt.append(S.slerp(anchor, d, CFG["inj"]))
        pop = nxt
    return trace, gen_max


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--persons", type=int, default=200)
    ap.add_argument("--gens", type=int, default=8, help="第2段階の世代数（第0世代を含む。8 で 48 音）")
    ap.add_argument("--betas", default="0.0,0.35")
    args = ap.parse_args()

    E, T = S.load()
    gamma = S.calibrate_gamma(E)
    world = S.World(E, gamma)
    print(f"プール：{S.POOL}（{len(E)} 文）、説明文の類似度の範囲 {S.BAND}、γ = {gamma:.3f}")
    print(f"設定：{CFG}、外挿の下限 {FLOOR}")
    betas = [float(x) for x in args.betas.split(",")]

    def noise_for(t):
        return np.mean([np.std(E[np.random.default_rng(s).choice(len(E), 6, replace=False)] @ t)
                        for s in range(100)])

    res = {m: [] for m in ("top", "random", "N")}
    gmx = {m: [] for m in ("top", "random", "N")}
    keys = []
    for kw, t0 in T.items():
        for beta in betas:
            rng0 = np.random.default_rng(1000)
            targets = [S.slerp(t0, E[rng0.integers(len(E))], beta) for _ in range(args.persons)]
            for p, tp in enumerate(targets):
                nz = noise_for(tp)
                for m in res:
                    tr, gm = stage2(world, np.random.default_rng(p), tp, nz, m, args.gens)
                    res[m].append(tr)
                    gmx[m].append(gm)
                keys.append((kw, beta))
    R = {m: np.array(v) for m, v in res.items()}
    n = len(keys)
    g_last = args.gens - 1
    assert np.allclose(R["top"][:, 0], R["random"][:, 0]) and np.allclose(R["top"][:, 0], R["N"][:, 0])

    print(f"\n試行 {n}（お題 {len(T)} × β {len(betas)} × {args.persons} 人）、第2段階 {args.gens} 世代（{args.gens * K} 音）\n")
    print(f"| 選び方 | 第0世代 | 第{g_last}世代 | 上昇（平均 ± 標準偏差） |")
    print("|---|---:|---:|---:|")
    name = {"top": "類似度の上位を選ぶ", "random": "無作為に選ぶ", "N": "選択を反映しない（N）"}
    imp = {}
    for m in ("top", "random", "N"):
        imp[m] = R[m][:, g_last] - R[m][:, 0]
        print(f"| {name[m]} | {R[m][:, 0].mean():.3f} | {R[m][:, g_last].mean():.3f} "
              f"| {imp[m].mean():+.3f} ± {imp[m].std(ddof=1):.3f} |")

    for other in ("random", "N"):
        d = imp["top"] - imp[other]
        stat = wilcoxon(d)
        print(f"\n上位 − {name[other]}：対応のある差 平均 {d.mean():+.3f}・中央値 {np.median(d):+.3f}、"
              f"上位が上回った {np.sum(d > 0)}/{n}・同じ {np.sum(d == 0)}・下回った {np.sum(d < 0)}、"
              f"Wilcoxon p = {stat.pvalue:.2e}")
        print(f"  {name[other]}の上昇 ÷ 上位の上昇 = {imp[other].mean() / imp['top'].mean():.0%}")

    print("\nお題ごと（上昇の平均：上位 / 無作為 / N）")
    for kw in T:
        idx = [i for i, k in enumerate(keys) if k[0] == kw]
        print(f"  {kw}: {imp['top'][idx].mean():+.3f} / {imp['random'][idx].mean():+.3f} / {imp['N'][idx].mean():+.3f}")
    G = {m: np.array(v) for m, v in gmx.items()}
    print(f"\n世代の最大（その世代の 6 個のうち最も近い音。09-30 の比較C と同じ量）")
    print(f"| 選び方 | 第0世代 | 第{g_last}世代 | 上昇（平均 ± 標準偏差） |")
    print("|---|---:|---:|---:|")
    gimp = {}
    for m in ("top", "random", "N"):
        gimp[m] = G[m][:, g_last] - G[m][:, 0]
        print(f"| {name[m]} | {G[m][:, 0].mean():.3f} | {G[m][:, g_last].mean():.3f} "
              f"| {gimp[m].mean():+.3f} ± {gimp[m].std(ddof=1):.3f} |")
    for other in ("random", "N"):
        d = gimp["top"] - gimp[other]
        print(f"  上位 − {name[other]}：平均 {d.mean():+.3f}・中央値 {np.median(d):+.3f}、上位が上回った {np.sum(d > 0)}/{n}、"
              f"Wilcoxon p = {wilcoxon(d).pvalue:.2e}、{name[other]}の上昇 ÷ 上位の上昇 = {gimp[other].mean() / gimp['top'].mean():.0%}")

    print("\n世代ごとの平均（上位 / 無作為 / N）")
    for g in range(args.gens):
        print(f"  第{g}世代: {R['top'][:, g].mean():.3f} / {R['random'][:, g].mean():.3f} / {R['N'][:, g].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
