#!/usr/bin/env python3
"""右（第2段階）の1歩を大きくすると、P と N の差は広がるか（代理利用者シミュレーション、2026-11-23）。

背景（scripts/diagnose_audio_motion.py）：自己試行で、右の1歩は x_T を引き直しただけの違いの
半分ほどしか音を動かさなかった。人は右で良くならないと左へ戻って引き直し、最終音は引き直しから出た。
前のシミュレーション（local/sim_leftK_20261116/）は、(1) 左の引き直しをしない、(2) x_T の効きを入れない
ので、この状況を再現していなかった。

モデル
  - 説明文プール E（MusicCaps 1,555 本の CLAP 埋め込み）、目標 t = slerp(お題の文, その人の好みの説明文, β)
  - 音 a(c, x) = slerp(c, w_x, γ)。w_x は x_T ごとの無作為な方向（プールから1本）。
    γ は「同じ c で x_T だけ違う2つの音」の距離が、診断で測った x_T の引き直し分（c の距離に直して 0.17）
    になるように決める。γ=0 なら前のシミュレーションと同じ（x_T の効きなし）
  - 代理利用者は、6 個のうち「t との近さ＋判断のぶれ」の上位2つを選ぶ（前と同じ）
  - 引き直し：右で、見た目の一番が良くならない回が patience 回続いたら左へ戻る。
    1回目は x_T の引き直し（選んだ音の c のまま、x_T だけ違う6個）、2回目は候補の出し直し（プールから6個）、以後交互。
    P と N で同じ規則。N の持ち帰りでは c* を動かさない（実装と同じ）
  - 試聴数をそろえる（既定 48 音）。最終音は聴いた中で一番近い音

右の作り方
  P：エリート1＋外挿3（うち確率0.7で変異）＋注入2、追随 0.6、歯止め（c* との cos ≥ 0.45）
  N：c* のまわりの注入6（エリート・外挿・変異・追随なし）
  注入の α は P と N で同じ値を使う（注入は共通の仕組みなので）

出力：設定ごとに、右の1歩の大きさ（c の距離）、P・N の最終の近さ、差、P が勝つ割合、
      最終音が「選んで絞り込んだ後の右」から出た割合
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/tmp/huggingface_cache")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POOL = ROOT / "scripts/outputs/semantic_pool/semantic_pool_captions_embeddings_musicldm.pt"
TARGETS = {"元気": "cheerful, happy, upbeat, energetic and uplifting music",
           "しっとり": "calm, gentle, tender and emotional music",
           "癒やされる": "relaxing, soothing, peaceful and calming music"}
BAND = (0.2, 0.7)    # 注入・変異の帯（docs/caption_pool_procedure.md 付録 A.8、2026-12-14。12-05〜13 は (-1.0, 0.7)、それまでは (0.39, 0.63)）
N = 6
XT_CDIST = 0.17      # 診断：x_T の引き直しの音の違い 0.165 ≒ c の距離 0.15〜0.20


def load():
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, ClapModel

    d = torch.load(POOL, map_location="cpu", weights_only=False)
    E = F.normalize(d["embeddings"].reshape(len(d["terms"]), -1).float(), dim=-1).numpy()
    snap = sorted(Path(os.environ["HF_HOME"]).glob("hub/models--ucsd-reach--musicldm/snapshots/*"))[-1]
    model = ClapModel.from_pretrained(snap / "text_encoder").eval()
    tok = AutoTokenizer.from_pretrained(snap / "tokenizer")
    T = {}
    for k, v in TARGETS.items():
        with torch.no_grad():
            e = model.get_text_features(**tok([v], padding=True, truncation=True, return_tensors="pt"))
        T[k] = F.normalize(e, dim=-1)[0].numpy()
    return E, T


def slerp(a, b, t):
    dot = float(np.clip(a @ b, -1, 1))
    if abs(dot) > 0.99995:
        v = (1 - t) * a + t * b
    else:
        th = np.arccos(dot)
        s = np.sin(th)
        v = np.sin((1 - t) * th) / s * a + np.sin(t * th) / s * b
    return v / np.linalg.norm(v)


class World:
    def __init__(self, E, gamma):
        self.E, self.gamma = E, gamma

    def band(self, c):
        s = self.E @ c
        b = np.where((s >= BAND[0]) & (s <= BAND[1]))[0]
        return b if len(b) >= 6 else np.argsort(np.minimum(abs(s - BAND[0]), abs(s - BAND[1])))[:50]

    def sound(self, c, w):
        return c if self.gamma <= 0 else slerp(c, w, self.gamma)


def calibrate_gamma(E, target=XT_CDIST, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(E), size=(400, 3))

    def gap(g):
        w = World(E, g)
        return np.mean([1 - w.sound(E[i], E[j]) @ w.sound(E[i], E[k]) for i, j, k in idx])
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < target else (lo, mid)
    return (lo + hi) / 2


def run(world: World, rng, t, noise, cfg, cond, policy, budget, patience=2, log_steps=None):
    """1人分の探索。戻り値：(最終の近さ, 最終音の出どころ)。"""
    E = world.E
    best = {"v": -2.0, "src": None}
    heard = [0]

    def listen(items):
        """items: [(c, w, src)]。見た目の近さ（ぶれ込み）を返す。"""
        A = np.stack([world.sound(c, w) for c, w, _ in items])
        tr = A @ t
        heard[0] += len(items)
        for v, (_, _, src) in zip(tr, items):
            if v > best["v"]:
                best["v"], best["src"] = float(v), src
        return tr + rng.normal(0, noise, len(items))

    def new_w():
        return E[rng.integers(len(E))]

    def dirs(b, k, diverse):
        """帯 b から説明文を k 本。diverse なら、なるべく互いに違う方向（貪欲に最遠点を足す）。"""
        if k <= 0:
            return []
        if not diverse:
            return [E[i] for i in rng.choice(b, k)]
        pool = rng.choice(b, min(len(b), 40), replace=False)
        chosen = [int(pool[0])]
        while len(chosen) < k:
            sims = E[pool] @ E[chosen].T            # (候補, 選んだ)
            chosen.append(int(pool[int(np.argmin(sims.max(axis=1)))]))
        return [E[i] for i in chosen]

    def injs(anchor, b, k):
        return [slerp(anchor, d, cfg["inj"]) for d in dirs(b, k, cfg.get("div_inj", False))]

    # 初期化
    w = new_w()
    cand = [E[i] for i in rng.choice(len(E), N, replace=False)]
    sc = listen([(c, w, "左・初期化") for c in cand])
    c_start = cand[int(np.argmax(sc))]
    anchor0 = c_start.copy()          # N はこの c* を動かさない（候補の出し直しで替わる）
    n_regacha = 0

    while heard[0] + N <= budget:
        # 右の系統を始める
        anchor = c_start.copy() if cond == "P" else anchor0.copy()
        b = world.band(anchor)
        pop = [c_start.copy()] + injs(anchor, b, N - 1)
        src = ["右・出発点"] + ["右・最初の注入"] * (N - 1)
        sc = listen([(c, w, s) for c, s in zip(pop, src)])
        line_best, stall = float(np.max(sc)), 0
        # 引き直さない（none）ときは、良くならなくても試聴数を使い切るまで右を続ける（前のシミュレーションと同じ）
        while heard[0] + N <= budget and (policy == "none" or stall < patience):
            sel = list(np.argsort(-sc)[:2])
            uns = [i for i in range(N) if i not in sel]
            if cond == "P":
                v = sum(pop[i] for i in sel)
                anchor = slerp(anchor, v / np.linalg.norm(v), cfg.get("follow", 0.6))
                b = world.band(anchor)
                nxt, ops = [pop[sel[0]].copy()], ["elite"]
                fl = [True, True, False]
                rng.shuffle(fl)
                n_inj = N - 1 - len(fl)
                if cfg.get("div_mut", False) and cfg.get("div_inj", False):
                    ds = dirs(b, sum(fl) + n_inj, True)       # 変異と注入をまとめてばらけさせる
                    mut_d, inj_d = ds[:sum(fl)], ds[sum(fl):]
                else:
                    mut_d = dirs(b, sum(fl), cfg.get("div_mut", False))
                    inj_d = dirs(b, n_inj, cfg.get("div_inj", False))
                for f in fl:
                    a, bb = pop[rng.choice(uns)], pop[rng.choice(sel)]
                    al = rng.uniform(*cfg["ext"])
                    ch = slerp(a, bb, al)
                    if ch @ anchor < 0.45 and bb @ anchor >= 0.45:
                        while al > 1.01 and ch @ anchor < 0.45:
                            al = 1 + (al - 1) / 2
                            ch = slerp(a, bb, al)
                    if f:
                        ch = slerp(ch, mut_d.pop(), rng.uniform(*cfg["mu"]))
                    nxt.append(ch)
                    ops.append("外挿＋変異" if f else "外挿")
                for d in inj_d:
                    nxt.append(slerp(anchor, d, cfg["inj"]))
                    ops.append("注入")
            else:
                nxt = injs(anchor, b, N)
                ops = ["注入"] * N
            if log_steps is not None:
                parents = [pop[i] for i in sel]
                for ch, op in zip(nxt, ops):
                    if op != "elite":
                        log_steps.setdefault(op, []).append(min(1 - ch @ p for p in parents))
            pop = nxt
            sc = listen([(c, w, "右・絞り込み後" if op != "elite" else "右・エリート") for c, op in zip(pop, ops)])
            if float(np.max(sc)) > line_best:
                line_best, stall = float(np.max(sc)), 0
            else:
                stall += 1
        if policy == "none" or heard[0] + N > budget:
            if policy == "none":
                break
            continue
        # 引き直し
        mode = "xt" if (policy == "xt" or (policy == "mixed" and n_regacha % 2 == 0)) else "reinit"
        n_regacha += 1
        if mode == "xt":
            c_sel = pop[int(np.argmax(sc))]
            ws = [new_w() for _ in range(N)]
            sc2 = listen([(c_sel, wk, "左・x_T引き直し") for wk in ws])
            w = ws[int(np.argmax(sc2))]
            c_start = c_sel
        else:
            w = new_w()
            cand = [E[i] for i in rng.choice(len(E), N, replace=False)]
            sc2 = listen([(c, w, "左・初期化") for c in cand])
            c_start = cand[int(np.argmax(sc2))]
            anchor0 = c_start.copy()
    return best["v"], best["src"]


BASE = dict(ext=(1.1, 1.5), mu=(0.15, 0.35), inj=0.4, follow=0.6)
SETS = {
    # 2026-11-23（2回目）：変異の強さ・追随の強さ・候補の方向のばらけ
    "mutation": [(f"変異 μ {lo:g}〜{hi:g}", {**BASE, "mu": (lo, hi)})
                 for lo, hi in ((0.15, 0.35), (0.3, 0.5), (0.4, 0.6), (0.5, 0.7), (0.6, 0.8), (0.7, 0.9), (0.8, 1.0))],
    "best": [("今の設定", BASE), ("変異 μ 0.5〜0.7", {**BASE, "mu": (0.5, 0.7)})],
    "cap": [("今の設定", BASE), ("変異 μ 0.5〜0.6", {**BASE, "mu": (0.5, 0.6)}),
            ("変異 μ 0.45〜0.6", {**BASE, "mu": (0.45, 0.6)}), ("変異 μ 0.5〜0.7", {**BASE, "mu": (0.5, 0.7)})],
    # 2026-11-24：μ が 0.5 を超えると、変異の子は親より無作為な説明文に近くなる（選択よりランダムの寄与が大きい）。
    # 上限 0.5 に下げる案と、注入の α を上げて N・注入の1歩を変異にそろえる案（α も 0.5 までにとどめる）
    "parity": [("v5（μ 0.15〜0.35・α 0.4）", BASE),
               ("v6（μ 0.5〜0.6・α 0.4）", {**BASE, "mu": (0.5, 0.6)}),
               ("μ 0.4〜0.5・α 0.4", {**BASE, "mu": (0.4, 0.5)}),
               ("μ 0.45〜0.5・α 0.4", {**BASE, "mu": (0.45, 0.5)}),
               ("μ 0.4〜0.5・α 0.45", {**BASE, "mu": (0.4, 0.5), "inj": 0.45}),
               ("μ 0.4〜0.5・α 0.5", {**BASE, "mu": (0.4, 0.5), "inj": 0.5}),
               ("μ 0.5〜0.6・α 0.45", {**BASE, "mu": (0.5, 0.6), "inj": 0.45}),
               ("μ 0.5〜0.6・α 0.5", {**BASE, "mu": (0.5, 0.6), "inj": 0.5})],
    "follow": [(f"追随 {f:g}", {**BASE, "follow": f}) for f in (0.0, 0.3, 0.45, 0.6, 0.8, 1.0)],
    "diverse": [("今の設定", BASE),
                ("注入をばらけさせる（P・N）", {**BASE, "div_inj": True}),
                ("変異をばらけさせる（P）", {**BASE, "div_mut": True}),
                ("両方ばらけさせる", {**BASE, "div_inj": True, "div_mut": True})],
}
# 説明文プールを作り直したときの確かめ（docs/caption_pool_procedure.md の手順 8）。parity の主要 3 設定（v5・v6・今の設定）
SETS["parity_main"] = SETS["parity"][:3]
CONFIGS = [
    ("今の設定", dict(ext=(1.1, 1.5), mu=(0.15, 0.35), inj=0.4)),
    ("外挿を強く", dict(ext=(1.5, 2.5), mu=(0.15, 0.35), inj=0.4)),
    ("外挿をもっと強く", dict(ext=(2.0, 3.5), mu=(0.15, 0.35), inj=0.4)),
    ("変異を強く", dict(ext=(1.1, 1.5), mu=(0.3, 0.6), inj=0.4)),
    ("注入を強く", dict(ext=(1.1, 1.5), mu=(0.15, 0.35), inj=0.6)),
    ("全部強く", dict(ext=(1.5, 2.5), mu=(0.3, 0.6), inj=0.6)),
    ("全部もっと強く", dict(ext=(2.0, 3.5), mu=(0.4, 0.8), inj=0.8)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--persons", type=int, default=200)
    ap.add_argument("--budget", type=int, default=48)
    ap.add_argument("--betas", default="0.0,0.35")
    ap.add_argument("--policies", default="none,mixed")
    ap.add_argument("--gamma", type=float, default=None, help="未指定なら診断の値に合わせて決める")
    ap.add_argument("--pool", type=Path, default=None,
                    help="説明文プールの埋め込み（.pt）。未指定なら実験で使うもの。作り直す前のプールと比べるときに渡す")
    ap.add_argument("--band", default=None,
                    help="注入・変異の帯「下端,上端」（c* との cos）。未指定なら BAND。帯を決め直すとき（2026-12-04）に候補ごとに回した。下端が負なら --band=-1,0.7 と = で書く（2026-12-04 の結果は local/sim_band_20261204/）")
    ap.add_argument("--set", default="step", help="step（1回目：1歩の大きさ）/ mutation / parity / parity_main / follow / diverse / 組み合わせはカンマ区切り")
    args = ap.parse_args()
    if args.pool is not None:
        global POOL
        POOL = args.pool.resolve()
    if args.band is not None:
        global BAND
        BAND = tuple(float(x) for x in args.band.split(","))
    print(f"プール：{POOL}")
    print(f"帯：{BAND[0]:g}〜{BAND[1]:g}")

    E, T = load()
    gamma = calibrate_gamma(E) if args.gamma is None else args.gamma
    print(f"γ = {gamma:.3f}（同じ c で x_T だけ違う2つの音の距離 ≒ c の距離 {XT_CDIST}）")
    print(f"試聴 {args.budget}、代理利用者 {args.persons} 人 × お題 {len(T)} × β {args.betas}\n")
    world = World(E, gamma)

    def noise_for(t):
        return np.mean([np.std(E[np.random.default_rng(s).choice(len(E), 6, replace=False)] @ t)
                        for s in range(100)])

    betas = [float(x) for x in args.betas.split(",")]
    for policy in args.policies.split(","):
        print(f"=== 引き直し：{ {'none': 'しない（前のシミュレーションと同じ）', 'mixed': 'する（x_T → 出し直し の交互）', 'xt': 'x_T だけ', 'reinit': '出し直しだけ'}[policy] } ===")
        print("| 設定 | 右の1歩（c の距離、中央値） | N | P | 差 | P が勝つ | P の最終音が絞り込み後の右から |")
        print("|---|---|---:|---:|---:|---:|---:|")
        n_cache = {}
        configs = []
        for name in args.set.split(","):
            configs += CONFIGS if name == "step" else SETS[name]
        for name, cfg in configs:
            steps: dict = {}
            P_, N_, srcP = [], [], []
            for kw, t0 in T.items():
                for beta in betas:
                    rng0 = np.random.default_rng(1000)
                    targets = [slerp(t0, E[rng0.integers(len(E))], beta) for _ in range(args.persons)]
                    for p, tp in enumerate(targets):
                        nz = noise_for(tp)
                        vp, sp = run(world, np.random.default_rng(p), tp, nz, cfg, "P", policy, args.budget,
                                     log_steps=steps if p < 50 else None)
                        key = (cfg["inj"], cfg.get("div_inj", False), kw, beta, p)
                        if key not in n_cache:
                            n_cache[key] = run(world, np.random.default_rng(p), tp, nz, cfg, "N", policy, args.budget)[0]
                        P_.append(vp); N_.append(n_cache[key]); srcP.append(sp)
            P_, N_ = np.array(P_), np.array(N_)
            st = "、".join(f"{op} {np.median(v):.3f}" for op, v in sorted(steps.items()))
            refined = np.mean([s in ("右・絞り込み後",) for s in srcP]) * 100
            print(f"| {name} | {st} | {np.median(N_):.3f} | {np.median(P_):.3f} | {np.median(P_ - N_):+.3f} "
                  f"| {np.mean(P_ > N_) * 100:.0f}% | {refined:.0f}% |", flush=True)
        print()


if __name__ == "__main__":
    main()
