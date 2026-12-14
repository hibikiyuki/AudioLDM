"""注入帯の下端 0.2 を決めたときの計算（docs/caption_pool_procedure.md 付録 A.8、2026-12-14）。

  python scripts/measure_band_lower_median.py --count    # プールの類似度の分布と、下端ごとの帯の本数（CPU、数十秒）
  python scripts/measure_band_lower_median.py --drift    # 下端ごとの漂流を文章の上で比べる（GPU、12 分ほど）

--count
  プールの説明文どうしのコサイン類似度（MusicLDM の CLAP）の中央値と、下端を 0.70 から −0.20 まで 0.01 刻みで
  下げたときに、c* 1 本あたり帯 [下端, 0.7] に入る説明文の本数を数える。プールの各文を c* とし、自分自身は除く。

--drift
  漂流確認の試し（scripts/listen_band_drift.py、?id=TRY）で使った 60 本の c* と乱数をそのまま使い、帯の下端だけを
  変えて、右を 5 世代進める（毎世代、エリート以外の 5 体から無作為に 1 体を選ぶ）。音は作らず、c の動きだけを見る。
  下端 0.39 と −1 の列は output/band_drift/sequences.json にあるものを使い、最初の 4 本を作り直して一致を確かめる。
  あわせて、TRY の評定（実験者本人 1 人・30 本×2）を、列の 5 世代後の cos(c, c*) の区間ごとに平均する。

注意：--drift は、無作為に選んだときの文章の上の目安である。本番の参加者はお題に向かって選ぶ。0.2 は、この結果を
見た後に実験者が決めた値で、事前に定めた規則によるものではない（付録 A.8）。P と N の差や参加者のデータは使っていない。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
EMB = ROOT / "scripts/outputs/semantic_pool/semantic_pool_captions_embeddings_musicldm.pt"
DRIFT = ROOT / "output" / "band_drift"
HI = 0.7
DRIFT_LOS = (0.3, 0.2, 0.1, 0.0)
SHOW_LOS = (0.5, 0.45, 0.4, 0.39, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0)


def count() -> None:
    import torch
    e = torch.load(EMB, map_location="cpu", weights_only=False)
    X = torch.nn.functional.normalize(e["embeddings"].reshape(len(e["terms"]), -1).float(), dim=1).numpy()
    S = X @ X.T
    n = len(S)
    off = ~np.eye(n, dtype=bool)
    allc = S[off]
    per_med = np.array([np.median(S[i][off[i]]) for i in range(n)])
    print(f"プール {n} 本。説明文どうしの cos：中央値 {np.median(allc):.3f}・平均 {allc.mean():.3f}")
    print(f"  c* ごとの中央値：中央 {np.median(per_med):.3f}（10〜90 パーセント点 {np.percentile(per_med, 10):.3f}〜"
          f"{np.percentile(per_med, 90):.3f}）")
    np.fill_diagonal(S, np.nan)
    los = np.round(np.arange(HI, -0.205, -0.01), 2)
    rows = []
    for lo in los:
        cnt = np.nansum((S >= lo) & (S <= HI), axis=1)
        q = np.percentile(cnt, [5, 10, 25, 50, 75, 90])
        rows.append(dict(lo=float(lo), p5=q[0], p10=q[1], p25=q[2], med=q[3], p75=q[4], p90=q[5], mn=int(cnt.min()),
                         lt25=float(np.mean(cnt < 25))))
    full = np.nansum(S <= HI, axis=1)
    med = np.array([r["med"] for r in rows])
    slope = np.convolve(np.gradient(med, -los), np.ones(5) / 5, mode="same")
    print(f"本数の増え方（下端を下げる向き）が最大になる下端：{los[int(np.argmax(slope))]:.2f}")
    print("\n| 下端 | 帯に入る本数（中央値） | 10 パーセント点 | 最少 | 25 本未満の c* |\n|---|---:|---:|---:|---:|")
    for r in rows:
        if any(abs(r["lo"] - x) < 1e-9 for x in SHOW_LOS):
            print(f"| {r['lo'] + 0.0:.2f} | {r['med']:,.0f} | {r['p10']:,.0f} | {r['mn']} | {r['lt25']:.1%} |")
    print(f"| −1 | {np.median(full):,.0f} | | {int(full.min()):,} | |")
    DRIFT.mkdir(parents=True, exist_ok=True)
    out = DRIFT / "band_lower_counts.json"
    out.write_text(json.dumps({"N": n, "pair_median": float(np.median(allc)), "per_cstar_median": float(np.median(per_med)),
                               "full_median": float(np.median(full)), "rows": rows}, ensure_ascii=False), encoding="utf-8")
    print(f"\n書き出した：{out}")


def _try_ratings(seq: list) -> list[tuple[float, int]]:
    """TRY の評定を (5 世代後の cos, 評定) の組にする（下端あり・下端なしの 60 組）。"""
    import listen_band_drift as L
    plan = json.loads((DRIFT / "plan_A.json").read_text(encoding="utf-8"))["questions"]
    seen, rating = set(), {}
    for a in L.read_answers("TRY"):
        if a["q"] in seen:
            continue
        seen.add(a["q"])
        p = plan[a["q"]]
        rating[(p["ref"], p["type"])] = a["answer"]
    by_ref = {rec["ref"]: rec for rec in seq}
    return [(by_ref[r]["sequences"][b]["steps"][-1]["cos_to_start"], v)
            for (r, b), v in rating.items() if b in ("下端あり", "下端なし")]


def drift() -> None:
    import torch
    import listen_band_drift as L
    seq = json.loads((DRIFT / "sequences.json").read_text(encoding="utf-8"))["refs"]
    pipe, _ = L._build_pipe()
    pipe._generate_audio_batch_conditioning = lambda genotypes, *a, **k: [np.zeros(16, np.float32)] * len(genotypes)

    def run(rec, lo):
        c_star = pipe._encode_text_single(rec["caption"]).clone()     # make_sequences と同じ作り方
        return L._run_sequence(pipe, rec["caption"], c_star, rec["seeds"], (lo, HI))["steps"]

    t0 = time.time()
    bands = {}
    with torch.no_grad():
        diff = 0.0
        for rec in seq[:4]:
            for name, lo in (("下端あり", 0.39), ("下端なし", -1.0)):
                a = [st["cos_to_start"] for st in run(rec, lo)]
                b = [st["cos_to_start"] for st in rec["sequences"][name]["steps"]]
                diff = max(diff, float(np.max(np.abs(np.array(a) - np.array(b)))))
        print(f"作り直しと sequences.json の差（最大）：{diff:.2g}")
        if diff > 1e-4:
            sys.exit("TRY の列と一致しない（処理か乱数が変わっている）")
        for lo in DRIFT_LOS:
            bands[f"{lo:g}"] = [run(rec, lo) for rec in seq]
            print(f"  下端 {lo:g}（{time.time() - t0:.0f} 秒）", flush=True)
    bands = {"0.39": [rec["sequences"]["下端あり"]["steps"] for rec in seq], **bands,
             "-1": [rec["sequences"]["下端なし"]["steps"] for rec in seq]}
    print("\n| 下端 | 5 世代後の cos(c, c*) の平均 | 0.5 未満の列 | 注入した説明文の cos(d, 基準点) の中央値 |\n|---|---:|---:|---:|")
    summary = {}
    for name in sorted(bands, key=lambda k: -float(k)):
        fin = np.array([s[-1]["cos_to_start"] for s in bands[name]])
        ca = np.array([st["direction_cos_to_anchor"] for s in bands[name] for st in s[1:]
                       if st.get("direction_cos_to_anchor") is not None])
        curve = np.mean([[st["cos_to_start"] for st in s] for s in bands[name]], axis=0)
        summary[name] = {"final_mean": float(fin.mean()), "final_lt05": float(np.mean(fin < 0.5)),
                         "pick_cos_anchor_median": float(np.median(ca)), "curve": curve.round(4).tolist()}
        print(f"| {name.replace('-', '−')} | {fin.mean():.3f} | {np.mean(fin < 0.5):.0%} | {np.median(ca):.2f} |")
    pairs = _try_ratings(seq)
    if pairs:
        xs, ys = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        print(f"\nTRY の評定（1 違わない〜5 まったく違う、{len(pairs)} 組）を 5 世代後の cos で分けた平均：")
        for lo_, hi_ in ((0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 1.01)):
            m = (xs >= lo_) & (xs < hi_)
            print(f"  {lo_:.1f}〜{min(hi_, 1.0):.1f}：{m.sum()} 組、平均 {ys[m].mean():.2f}" if m.any() else
                  f"  {lo_:.1f}〜{hi_:.1f}：0 組")
    out = DRIFT / "text_bands.json"
    out.write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "hi": HI, "summary": summary,
                               "sequences": {k: v for k, v in bands.items() if k not in ("0.39", "-1")}},
                              ensure_ascii=False), encoding="utf-8")
    print(f"\n書き出した：{out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--drift", action="store_true")
    args = ap.parse_args()
    if not (args.count or args.drift):
        ap.error("--count か --drift を指定する")
    if args.count:
        count()
    if args.drift:
        drift()
    return 0


if __name__ == "__main__":
    sys.exit(main())
