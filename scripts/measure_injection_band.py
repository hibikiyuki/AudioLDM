#!/usr/bin/env python3
"""注入帯を音で測って決める（2026-12-03。決め方の案 1）。

背景（docs/caption_pool_procedure.md 付録 A）：今の帯 [0.39, 0.63] は、語のプールで例を 1 つ読んで引いた
[0.50, 0.80] を、説明文プールへ分位合わせで移したもので、音で確かめていない。帯の目的は
  (a) 近すぎて音が変わらない方向を引かない（上端）
  (b) 遠すぎて求める曲から外れる方向を引かない（下端。オープンキャンパスで見た逸脱）
の 2 つで、どちらも音の性質なので、生成した音で測る。

測り方（実験と同じ設定：MusicLDM、DDIM 50、ガイダンス 2.5、注入の α 0.4、提示する先頭 5.12 秒）
  - c*：説明文プールから N_REF 本を無作為に選ぶ（seed 0）
  - 方向 d：c* との cos で区間 BINS に分け、各区間から K 本（足りなければあるだけ）
  - 注入した子 c = slerp(c*, d, 0.4)。x_T は c* ごとに 2 通り（x0・x1）。子は両方の x_T で作る
  - 基準：同じ c* で x_T だけ違う 2 音（x_T の引き直し）
  - 音の埋め込み：MusicLDM に入っている CLAP の音声側（scripts/diagnose_audio_motion.py と同じ）

測る量
  - 変化量：子の音と、同じ x_T の c* の音との距離（1 − cos）。右では x_T が固定なので、参加者が聞く 1 歩に当たる
  - 引き直しの距離 R：同じ c* で x_T だけ違う 2 音の距離（c* ごと）の中央値
  - ジャンル：CLAP のゼロショット。ジャンル名は言葉のヒントのジャンル分類の全語（build_text_hints.HINTS["genre"]、
    MusicCaps のタグから機械的に作ったもの）。「<英語の表示> music」（すでに music を含むものはそのまま）と
    音の埋め込みの cos が最大のものをその音のジャンルとする
  - ジャンルの一致率：子の音（x0）と c* の音（x1）、子の音（x1）と c* の音（x0）のように、**x_T を入れ違えて**比べる。
    基準 A0 は c* の音（x0）と c* の音（x1）の一致率。こうすると、方向が c* に一致する極限（cos→1）で子の一致率が
    ちょうど A0 になり、同じ x_T を共有することによる見かけの一致が入らない

決める規則（測る前に決めた。2026-12-03）
  - 近すぎる区間：子の変化量の中央値 < 0.5 × R
    0.5 は、自己試行の診断で「右の 1 歩は音を動かしていない」とした水準（右の 1 歩 ≒ 引き直しの半分）
  - 遠すぎる区間：ジャンルの一致率 < 0.8 × A0
  - 上端：最も近い区間から下へたどり、近すぎる区間が続くあいだ、その区間の下限を上端とする（なければ上端なし）
  - 下端：最も遠い区間から上へたどり、遠すぎる区間が続くあいだ、その区間の上限を下端とする（なければ下端なし）
  - 区間の子が 20 個未満のときは判定に使わない（印を付けて表に出す）
  - 感度：上端は 1/3・1/2・2/3、下端は 0.7・0.8・0.9 で帯がどう動くかも並べる
  - 案 4（帯なしを既定とし、根拠が出た分だけ端を置く）のために、各区間の一致率 − A0 の 95% 信頼区間
    （c* を単位にしたブートストラップ）も出す

使い方:
  export NUMBA_CACHE_DIR=/tmp/numba_cache
  python scripts/measure_injection_band.py --generate        # 音を作る（GPU、40 分ほど）
  python scripts/measure_injection_band.py --measure         # 測って規則を当てる（数分）
  出力：output/band_measure/（音・manifest.json）、local/注入帯_測定.md（結果の表）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("HF_HOME", "/tmp/huggingface_cache")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
POOL_PT = ROOT / "scripts/outputs/semantic_pool/semantic_pool_captions_embeddings_musicldm.pt"
OUT = ROOT / "output" / "band_measure"
REPORT = ROOT / "local" / "注入帯_測定.md"

N_REF = 40
K = 3
ALPHA = 0.4
BINS = [(-1.0, 0.0)] + [(round(x, 1), round(x + 0.1, 1)) for x in np.arange(0.0, 0.95, 0.1)]
SELF_MAX = 0.999           # c* 自身（と同一文）は除く
PRESENT_S = 5.12
DDIM, GUIDANCE = 50, 2.5
MIN_N = 20
CURRENT_BAND = (0.39, 0.63)   # 測った時点で使っていた帯（報告で比べるため。2026-12-05 に [-1, 0.7] へ替えた）


def bin_label(b):
    return f"{b[0]:+.1f}〜{b[1]:.1f}" if b[0] < 0 else f"{b[0]:.1f}〜{b[1]:.1f}"


# ---------------------------------------------------------------- 生成
def generate(batch: int) -> None:
    import soundfile as sf
    import torch

    from audioldm.backends import build_backend
    from audioldm.iec import slerp_conditioning
    from audioldm.present_level import cap_level

    d = torch.load(POOL_PT, map_location="cpu", weights_only=False)
    terms, E = d["terms"], d["embeddings"].float()               # (N,1,512)、正規化済み
    En = E.reshape(len(terms), -1).numpy()
    rng = np.random.default_rng(0)
    refs = rng.choice(len(terms), N_REF, replace=False)

    be = build_backend("musicldm", None, "cuda", None, GUIDANCE, DDIM)
    sr = be.sampling_rate
    n_present = int(round(PRESENT_S * sr))
    (OUT / "wav").mkdir(parents=True, exist_ok=True)

    items = []          # 生成する音：{id, ref, kind, bin, dir, x, cos, path}
    for r, i in enumerate(refs):
        s = En @ En[i]
        for x in (0, 1):
            items.append({"ref": r, "kind": "ref", "bin": None, "dir": None, "x": x, "cos": 1.0})
        for b in BINS:
            cand = np.where((s >= b[0]) & (s < b[1]) & (s < SELF_MAX))[0]
            pick = rng.choice(cand, min(K, len(cand)), replace=False) if len(cand) else []
            for j in pick:
                for x in (0, 1):
                    items.append({"ref": r, "kind": "child", "bin": bin_label(b), "dir": int(j), "x": x,
                                  "cos": float(s[j])})
    seeds = {(r, x): int(rng.integers(0, 2**31 - 1)) for r in range(N_REF) for x in (0, 1)}

    def x_T(r, x):
        g = torch.Generator(device="cuda").manual_seed(seeds[(r, x)])
        return torch.randn((1,) + tuple(be.latent_shape), device="cuda", generator=g)

    for n, it in enumerate(items):
        tag = "ref" if it["kind"] == "ref" else f"{it['bin']}_{it['dir']}"
        it["path"] = str(OUT / "wav" / f"{it['ref']:02d}_{tag}_x{it['x']}.wav")
    def write_manifest():
        man = {"created": datetime.now().isoformat(timespec="seconds"), "pool": str(POOL_PT.relative_to(ROOT)),
               "n_ref": N_REF, "k": K, "alpha": ALPHA, "ddim": DDIM, "guidance": GUIDANCE, "present_s": PRESENT_S,
               "refs": [{"idx": int(i), "caption": terms[i]} for i in refs],
               "seeds": {f"{r}_{x}": v for (r, x), v in seeds.items()},
               "items": [{**it, "dir_caption": terms[it["dir"]] if it["dir"] is not None else None} for it in items]}
        (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")

    write_manifest()
    todo = [it for it in items if not Path(it["path"]).exists()]
    print(f"c* {N_REF} 本、音 {len(items)} 個（未生成 {len(todo)} 個）", flush=True)
    t0 = datetime.now()
    for k in range(0, len(todo), batch):
        chunk = todo[k:k + batch]
        cs, xs = [], []
        for it in chunk:
            c_ref = E[refs[it["ref"]]].unsqueeze(0)                  # (1,1,512)
            c = c_ref if it["kind"] == "ref" else slerp_conditioning(c_ref, E[it["dir"]].unsqueeze(0), ALPHA)
            cs.append(c)
            xs.append(x_T(it["ref"], it["x"]))
        wavs, _ = be.generate(torch.cat(cs).to("cuda"), torch.cat(xs))
        for it, w in zip(chunk, wavs):
            a = np.asarray(w).reshape(-1)[:n_present]
            a, _ = cap_level(a, sr=sr)
            sf.write(it["path"], a.astype(np.float32), sr)
        done = k + len(chunk)
        el = (datetime.now() - t0).total_seconds()
        print(f"  {done}/{len(todo)}（{el:.0f} 秒、残り約 {el / done * (len(todo) - done) / 60:.0f} 分）", flush=True)

    write_manifest()
    print(f"書き出した：{OUT / 'manifest.json'}")


# ---------------------------------------------------------------- 測定
def measure() -> None:
    import torch

    from build_text_hints import HINTS
    from diagnose_audio_motion import Embedder

    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    items = man["items"]
    emb = Embedder()
    A = emb.audio([it["path"] for it in items])
    for it, a in zip(items, A):
        it["a"] = a
    genres = [en for _ja, en, _t in HINTS["genre"][1]]
    G = emb.text([g if "music" in g.lower() else f"{g} music" for g in genres])
    for it in items:
        it["g"] = int(np.argmax(G @ it["a"]))

    ref = {(it["ref"], it["x"]): it for it in items if it["kind"] == "ref"}
    n_ref = man["n_ref"]
    R_each = np.array([1 - ref[(r, 0)]["a"] @ ref[(r, 1)]["a"] for r in range(n_ref)])
    A0_each = np.array([float(ref[(r, 0)]["g"] == ref[(r, 1)]["g"]) for r in range(n_ref)])
    R, A0 = float(np.median(R_each)), float(A0_each.mean())

    rows = {bin_label(b): {"chg": [], "agree": [], "ref": []} for b in BINS}
    for it in items:
        if it["kind"] != "child":
            continue
        r, x = it["ref"], it["x"]
        rows[it["bin"]]["chg"].append(1 - it["a"] @ ref[(r, x)]["a"])               # 同じ x_T
        rows[it["bin"]]["agree"].append(float(it["g"] == ref[(r, 1 - x)]["g"]))     # x_T を入れ違えて
        rows[it["bin"]]["ref"].append(r)

    brng = np.random.default_rng(0)

    def boot_diff(agree, refs, n=2000):
        """一致率 − A0 の 95% 区間。c* を単位に復元抽出する。"""
        agree, refs = np.array(agree), np.array(refs)
        out = []
        for _ in range(n):
            pick = brng.integers(0, n_ref, n_ref)
            m = np.concatenate([agree[refs == p] for p in pick])
            out.append((m.mean() if len(m) else np.nan) - A0_each[pick].mean())
        return np.nanpercentile(out, [2.5, 97.5])

    table = []
    for b in BINS:
        lab = bin_label(b)
        v = rows[lab]
        n = len(v["chg"])
        if n == 0:
            table.append({"bin": b, "lab": lab, "n": 0})
            continue
        table.append({"bin": b, "lab": lab, "n": n, "chg": float(np.median(v["chg"])),
                      "agree": float(np.mean(v["agree"])), "ci": boot_diff(v["agree"], v["ref"]),
                      "n_ref": len(set(v["ref"]))})

    def edges(f_up, f_lo):
        ok = [t for t in table if t["n"] >= MIN_N]
        hi = None
        for t in sorted(ok, key=lambda t: -t["bin"][0]):
            if t["chg"] < f_up * R:
                hi = t["bin"][0]
            else:
                break
        lo = None
        for t in sorted(ok, key=lambda t: t["bin"][0]):
            if t["agree"] < f_lo * A0:
                lo = t["bin"][1]
            else:
                break
        return lo, hi

    # 帯に入る説明文の数（c* ごとの中央値）
    d = torch.load(ROOT / man["pool"], map_location="cpu", weights_only=False)
    En = torch.nn.functional.normalize(d["embeddings"].reshape(len(d["terms"]), -1).float(), dim=-1).numpy()
    S = En[[r["idx"] for r in man["refs"]]] @ En.T

    def in_band(lo, hi):
        lo = -1.0 if lo is None else lo
        hi = SELF_MAX if hi is None else hi
        return int(np.median(((S >= lo) & (S <= hi)).sum(axis=1)))

    def fmt_edge(v, none):
        return none if v is None else f"{v:.1f}"

    L = [f"# 注入帯の測定（{datetime.now().strftime('%Y-%m-%d %H:%M')}）", "",
         f"作成：`python scripts/measure_injection_band.py --measure`。規則はスクリプト冒頭（測る前に決めたもの）。",
         f"音の生成：{man['created']}、c* {n_ref} 本、各区間 {man['k']} 方向 × x_T 2 通り、α {man['alpha']}、"
         f"DDIM {man['ddim']}、提示 {man['present_s']} 秒。プール {man['pool']}。", "",
         "## 基準（x_T の引き直し）", "",
         f"- 引き直しの距離 R（c* ごとの中央値）：**{R:.3f}**（四分位 {np.percentile(R_each, 25):.3f}〜{np.percentile(R_each, 75):.3f}）",
         f"- 引き直しでのジャンルの一致率 A0：**{A0:.2f}**（{int(A0_each.sum())}/{n_ref}）",
         f"- 判定の線：近すぎる＝変化量 < {0.5 * R:.3f}（0.5 × R）、遠すぎる＝一致率 < {0.8 * A0:.2f}（0.8 × A0）", "",
         "## 区間ごと", "",
         "| c* との cos | 子の数（c* の数） | 変化量の中央値 | 変化量 ÷ R | ジャンル一致率 | 一致率 − A0 の 95% 区間 | 判定 |",
         "|---|---:|---:|---:|---:|---|---|"]
    for t in table:
        if t["n"] == 0:
            L.append(f"| {t['lab']} | 0 | | | | | 方向なし |")
            continue
        j = []
        if t["n"] < MIN_N:
            j.append("数が少なく判定に使わない")
        else:
            if t["chg"] < 0.5 * R:
                j.append("近すぎる")
            if t["agree"] < 0.8 * A0:
                j.append("遠すぎる")
        lo95, hi95 = t["ci"]
        L.append(f"| {t['lab']} | {t['n']}（{t['n_ref']}） | {t['chg']:.3f} | {t['chg'] / R:.2f} | {t['agree']:.2f} "
                 f"| {lo95:+.2f}〜{hi95:+.2f} | {'・'.join(j) or '—'} |")
    lo, hi = edges(0.5, 0.8)
    L += ["", "## 規則を当てた結果", "",
          f"- 下端：**{fmt_edge(lo, 'なし')}**、上端：**{fmt_edge(hi, 'なし')}**",
          f"- 帯に入る説明文（c* ごとの中央値）：{in_band(lo, hi)} 本 / {len(En) - 1}"
          f"（今の帯 {CURRENT_BAND[0]}〜{CURRENT_BAND[1]} は {in_band(*CURRENT_BAND)} 本）", "",
          "## 感度（規則の数値を動かしたとき）", "",
          "| 上端の係数 ＼ 下端の係数 | 0.7 | 0.8 | 0.9 |", "|---|---|---|---|"]
    for fu in (1 / 3, 0.5, 2 / 3):
        cells = []
        for fl in (0.7, 0.8, 0.9):
            l_, h_ = edges(fu, fl)
            cells.append(f"{fmt_edge(l_, '−')}〜{fmt_edge(h_, '−')}")
        L.append(f"| {fu:.2f} × R | " + " | ".join(cells) + " |")
    L += ["", "「−」は端なし。", ""]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"書き出した：{REPORT}")


def main() -> int:
    global OUT, N_REF, REPORT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--n_ref", type=int, default=N_REF, help="試運転用（本番は既定の 40）")
    ap.add_argument("--out", type=Path, default=OUT, help="試運転用の出力先")
    args = ap.parse_args()
    if args.out != OUT:
        REPORT = args.out / "注入帯_測定.md"
    OUT, N_REF = args.out, args.n_ref
    if not (args.generate or args.measure):
        ap.error("--generate か --measure を指定する")
    if args.generate:
        generate(args.batch)
    if args.measure:
        measure()
    return 0


if __name__ == "__main__":
    sys.exit(main())
