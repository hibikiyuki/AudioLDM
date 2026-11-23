#!/usr/bin/env python3
"""第2段階（右）の候補が、音としてどれだけ動いているかを測る（2026-11-23）。

自己試行で、3条件とも最終音が「引き直し」から出ていた。仮説：右で次の候補を出しても、
耳で分かるほどには音が変わっていない。シミュレーションは条件ベクトル c の近さしか見ていないので、
生成された音の側で確かめる。

音の近さは、MusicLDM に入っている CLAP の音声側の埋め込み（c と同じ空間）のコサイン距離（1 − cos）。
参加者が聴く提示用の音（*_present.wav、先頭 5.12 秒）を使う。

比べるもの（ログの中に自然にある）
  左・初期化     ：「候補を出す」の6個。c は説明文プールからばらばら、x_T は共通 → c を大きく変えたときの散らばり
  左・持ち帰り   ：右から左へ戻ったときの6個。c はそのまま、x_T だけ引き直す → x_T だけを変えたときの散らばり
  T・同じ文      ：T で同じ文のまま生成し直した回の6個。これも x_T だけが違う
  右・1歩        ：右の「次の候補」の各音と、それを生んだ選んだ音との距離（エリート＝同じ音は除く）。x_T は固定
  右・世代内     ：右の6個どうしの散らばり
  右・出発点から ：右を続けたとき、その系統の出発点（左で選んだ音）から、選んだ音がどれだけ離れたか

使い方:
  python scripts/diagnose_audio_motion.py                       # output/iec_self_trial 以下を全部
  python scripts/diagnose_audio_motion.py --roots output/iec_self_trial/SELF_20261123
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("HF_HOME", "/tmp/huggingface_cache")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SNAP_GLOB = "hub/models--ucsd-reach--musicldm/snapshots/*"


# ---------------------------------------------------------------- 埋め込み
class Embedder:
    def __init__(self, device: str | None = None):
        import torch
        from transformers import ClapFeatureExtractor, ClapModel

        snaps = sorted(Path(os.environ["HF_HOME"]).glob(SNAP_GLOB))
        if not snaps:
            sys.exit("MusicLDM のモデルが見つかりません（HF_HOME）")
        snap = snaps[-1]
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ClapModel.from_pretrained(snap / "text_encoder").to(self.device).eval()
        self.fe = ClapFeatureExtractor.from_pretrained(snap / "feature_extractor")
        self.sr = self.fe.sampling_rate
        self.cache: dict[str, np.ndarray] = {}

    def audio(self, paths: list[str]) -> np.ndarray:
        import librosa

        todo = [p for p in paths if p not in self.cache]
        for i in range(0, len(todo), 16):
            chunk = todo[i:i + 16]
            wavs = [librosa.load(p, sr=self.sr, mono=True)[0] for p in chunk]
            inp = self.fe(wavs, sampling_rate=self.sr, return_tensors="pt")
            inp = {k: v.to(self.device) for k, v in inp.items()}
            with self.torch.no_grad():
                e = self.model.get_audio_features(**inp)
            e = self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy()
            for p, v in zip(chunk, e):
                self.cache[p] = v
        return np.stack([self.cache[p] for p in paths])

    def text(self, texts: list[str]) -> np.ndarray:
        from transformers import AutoTokenizer

        if not hasattr(self, "tok"):
            snaps = sorted(Path(os.environ["HF_HOME"]).glob(SNAP_GLOB))
            self.tok = AutoTokenizer.from_pretrained(snaps[-1] / "tokenizer")
        inp = self.tok(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            e = self.model.get_text_features(**inp)
        return self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.clip(a @ b, -1, 1))


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    om = np.arccos(np.clip(a @ b, -1, 1))
    if om < 1e-6:
        return a.copy()
    v = (np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om)
    return v / np.linalg.norm(v)


def pairwise(E: np.ndarray) -> list[float]:
    return [dist(E[i], E[j]) for i, j in itertools.combinations(range(len(E)), 2)]


# ---------------------------------------------------------------- セッションを読む
def present(sdir: Path, stem: str) -> str | None:
    p = sdir / f"{stem}_present.wav"
    if p.exists():
        return str(p)
    p = sdir / f"{stem}.wav"
    return str(p) if p.exists() else None


def left_rounds(sdir: Path, log: list[dict]) -> list[tuple[str, int, list[str]]]:
    """左の各回（初期化／持ち帰り）と、その6個の音。ファイルは (世代, 版) の順＝時間順に並ぶ。"""
    groups = defaultdict(list)
    for f in sdir.glob("seed_selection_*ind*.wav"):
        if f.name.endswith("_present.wav"):
            continue
        m = re.match(r"seed_selection_(?:v(\d+)_)?gen(\d+)_ind(\d+)\.wav", f.name)
        if m:
            groups[(int(m.group(2)), int(m.group(1) or 1))].append((int(m.group(3)), f.stem))
    files = [[present(sdir, s) for _, s in sorted(v)] for _, v in sorted(groups.items())]
    events = [e for e in log if e.get("action") in ("initialization", "return_to_gacha")]
    out = []
    for ev, fs in zip(events, files):
        kind = "init" if ev["action"] == "initialization" else "xT"
        out.append((kind, ev.get("gacha_round"), [f for f in fs if f]))
    return out


def right_steps(sdir: Path, log: list[dict]):
    """右の各「次の候補」：選んだ音（親）と、生まれた6個。"""
    hist = json.load(open(sdir / "iec_history.json", encoding="utf-8"))["history"]
    by_gen = {g["generation"]: g["individuals"] for g in hist}

    def path(g, i):
        return present(sdir, f"gen{g:03d}_gen{g:03d}_ind{i:02d}")

    steps = []
    for e in log:
        if e.get("action") != "evolve":
            continue
        g = e["generation"]
        if g - 1 not in by_gen or g not in by_gen:
            continue
        parents = [path(g - 1, i) for i in e.get("selected_indices", [])]
        kids = []
        for i, ind in enumerate(by_gen[g]):
            md = ind.get("metadata", {})
            op = md.get("operation") or md.get("initialization") or "?"
            kids.append((path(g, i), op))
        steps.append(dict(gen=g, parents=[p for p in parents if p], kids=[k for k in kids if k[0]],
                          sel_idx=e.get("selected_indices", []), diversity=e.get("diversity"),
                          centroid=e.get("centroid_dist"), anchor_cos=e.get("anchor_cos_to_start")))
    return steps, by_gen, path


def line_starts(log: list[dict]) -> dict[int, int]:
    """右の各世代が、どの「出発点の世代」から続いているか（右へ進んだ世代＝系統の始まり）。"""
    start_of, cur = {}, None
    for e in log:
        a = e.get("action")
        if a == "seed_selection_choice":
            cur = e.get("generation")
            start_of[cur] = cur
        elif a == "evolve" and cur is not None:
            start_of[e["generation"]] = cur
    return start_of


def text_rounds(sdir: Path, log: list[dict]):
    """T：同じ文のまま生成し直した回（2回目以降で、前の回と英文が同じ）。"""
    out, prev = [], None
    for e in log:
        if e.get("action") != "text_baseline_generate":
            continue
        r = e.get("round")
        fs = sorted(sdir.glob(f"text{r:03d}_gen{r:03d}_ind*_present.wav")) or \
            sorted(f for f in sdir.glob(f"text{r:03d}_gen{r:03d}_ind*.wav") if "present" not in f.name)
        same = prev is not None and e.get("prompt_en") == prev
        out.append((r, same, [str(f) for f in fs]))
        prev = e.get("prompt_en")
    return out


# ---------------------------------------------------------------- 本体
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="*", default=[str(ROOT / "output" / "iec_self_trial")])
    ap.add_argument("--out", default=str(ROOT / "output" / "diagnose_audio_motion"))
    args = ap.parse_args()

    sessions = []
    for r in args.roots:
        for log in sorted(Path(r).rglob("interaction_log.json")):
            sessions.append(log.parent)
    if not sessions:
        sys.exit("セッションが見つかりません")
    emb = Embedder()
    rows = []          # 1 行 = 1 つの距離
    cpairs = []        # c の距離と音の距離の組
    sess_rows = []
    for sdir in sessions:
        log = json.load(open(sdir / "interaction_log.json", encoding="utf-8"))
        meta = {}
        if (sdir / "session_meta.json").exists():
            meta = json.load(open(sdir / "session_meta.json", encoding="utf-8"))
        cond = meta.get("condition") or sdir.parent.name
        sid = f"{sdir.parent.parent.name}/{cond}/{sdir.name[-6:]}"
        tag = dict(session=sid, cond=cond, keyword=meta.get("task_keyword", ""))

        def add(kind, d, **kw):
            rows.append({**tag, "kind": kind, "dist": round(d, 4), **kw})

        if cond == "T":
            for r, same, fs in text_rounds(sdir, log):
                if len(fs) >= 2:
                    E = emb.audio(fs)
                    for d in pairwise(E):
                        add("T・同じ文" if same else "T・文を変えた回", d, round=r)
            continue
        if not (sdir / "iec_history.json").exists():
            continue
        for kind, rnd, fs in left_rounds(sdir, log):
            if len(fs) >= 2:
                E = emb.audio(fs)
                for d in pairwise(E):
                    add("左・初期化" if kind == "init" else "左・持ち帰り", d, round=rnd)
        steps, by_gen, path = right_steps(sdir, log)
        starts = line_starts(log)
        n_steps = 0
        for st in steps:
            if not st["parents"]:
                continue
            P = emb.audio(st["parents"])
            K = emb.audio([k for k, _ in st["kids"]])
            kid_d = []
            for (kp, op), kv in zip(st["kids"], K):
                d = min(dist(kv, pv) for pv in P)
                if d < 1e-4:
                    continue          # エリート（同じ音）
                kid_d.append(d)
                add("右・1歩", d, gen=st["gen"], op=op, n_sel=len(st["parents"]))
            uniq = [kv for kv in K if min(dist(kv, pv) for pv in P) >= 1e-4]
            for d in pairwise(np.stack(uniq)) if len(uniq) >= 2 else []:
                add("右・世代内", d, gen=st["gen"])
            n_steps += 1
            # 出発点からの距離：この系統の最初の世代の「出発点の音」（base_kept）から、選んだ音まで
            g0 = starts.get(st["gen"])
            if g0 is not None and g0 in by_gen:
                base = [path(g0, i) for i, ind in enumerate(by_gen[g0])
                        if ind.get("metadata", {}).get("initialization") == "base_kept"]
                base = [b for b in base if b]
                if base:
                    B = emb.audio(base[:1])[0]
                    for pv in P:
                        add("右・出発点から", dist(pv, B), gen=st["gen"], steps_from_start=st["gen"] - g0)
        sess_rows.append({**tag, "right_steps": n_steps})

        # c の距離と音の距離の対応（x_T が同じ2つの音で、c を文から計算し直せるもの）
        #   左・初期化：c = 説明文の埋め込み（x_T 共通）
        #   右・最初の6個（出発点＋注入）：c = slerp(出発点の文, 説明文, α)（x_T 共通）
        init_ev = [e for e in log if e.get("action") == "initialization"]
        for ev, (kind, _r, fs) in zip(init_ev, [x for x in left_rounds(sdir, log) if x[0] == "init"]):
            prompts = ev.get("candidate_prompts") or []
            if len(prompts) == len(fs) >= 2:
                C = emb.text(prompts)
                A = emb.audio(fs)
                for i, j in itertools.combinations(range(len(fs)), 2):
                    cpairs.append({**tag, "src": "左・初期化", "c_dist": dist(C[i], C[j]), "a_dist": dist(A[i], A[j])})
        for g, inds in by_gen.items():
            mds = [ind.get("metadata", {}) for ind in inds]
            if not mds or not all(m.get("initialization") in ("slerp_prompt", "base_kept") for m in mds):
                continue
            base_txt = mds[0].get("base_prompt")
            if not base_txt:
                continue
            fs = [path(g, i) for i in range(len(inds))]
            if not all(fs):
                continue
            texts = [base_txt] + [m.get("rand_prompt") or base_txt for m in mds]
            T = emb.text(texts)
            b = T[0]
            C = np.stack([b if m.get("initialization") == "base_kept" else slerp(b, T[i + 1], float(m.get("slerp_alpha", 0.4)))
                          for i, m in enumerate(mds)])
            A = emb.audio(fs)
            for i, j in itertools.combinations(range(len(fs)), 2):
                cpairs.append({**tag, "src": "右・最初の6個", "c_dist": dist(C[i], C[j]), "a_dist": dist(A[i], A[j])})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(out / "distances.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    if cpairs:
        with open(out / "c_vs_audio.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in cpairs for k in r}))
            w.writeheader()
            w.writerows(cpairs)

    order = ["左・初期化", "左・持ち帰り", "T・同じ文", "T・文を変えた回", "右・世代内", "右・1歩", "右・出発点から"]
    meaning = {
        "左・初期化": "c をプールからばらばらに（x_T 共通）",
        "左・持ち帰り": "c そのまま、x_T だけ引き直す",
        "T・同じ文": "同じ文で生成し直し（x_T だけ違う）",
        "T・文を変えた回": "最初の回・文を変えた回の6個どうし（x_T だけ違う）",
        "右・世代内": "右の6個どうし（エリートを除く）",
        "右・1歩": "選んだ音 → 次の候補（x_T 固定）",
        "右・出発点から": "系統の出発点 → その後に選んだ音",
    }
    lines = ["# 第2段階の候補は、音としてどれだけ動いているか", "",
             f"セッション {len(sess_rows)} 件（{', '.join(sorted({s['session'].split('/')[0] for s in sess_rows}))}）。"
             "距離は CLAP 音声埋め込みの 1 − cos（0 = 同じ音）。", "",
             "| 比べるもの | 何が違うか | n | 中央値 | 25〜75% |", "|---|---|---:|---:|---|"]
    for k in order:
        ds = np.array([r["dist"] for r in rows if r["kind"] == k])
        if len(ds) == 0:
            lines.append(f"| {k} | {meaning[k]} | 0 | ― | ― |")
            continue
        q1, md, q3 = np.percentile(ds, [25, 50, 75])
        lines.append(f"| {k} | {meaning[k]} | {len(ds)} | {md:.3f} | {q1:.3f}〜{q3:.3f} |")
    lines += ["", "## 右・1歩の内訳（生まれ方別）", "", "| 生まれ方 | n | 中央値 |", "|---|---:|---:|"]
    ops = defaultdict(list)
    for r in rows:
        if r["kind"] == "右・1歩":
            ops[r.get("op", "?")].append(r["dist"])
    for op, ds in sorted(ops.items()):
        lines.append(f"| {op} | {len(ds)} | {np.median(ds):.3f} |")
    lines += ["", "## 条件別（右・1歩）", "", "| 条件 | n | 中央値 |", "|---|---:|---:|"]
    for c in ("P", "N"):
        ds = [r["dist"] for r in rows if r["kind"] == "右・1歩" and r["cond"] == c]
        if ds:
            lines.append(f"| {c} | {len(ds)} | {np.median(ds):.3f} |")
    lines += ["", "## 右・出発点から（出発点から何回「次へ」を進めたか）", "", "| 回数 | n | 中央値 |", "|---|---:|---:|"]
    by = defaultdict(list)
    for r in rows:
        if r["kind"] == "右・出発点から":
            by[r["steps_from_start"]].append(r["dist"])
    for k2, ds in sorted(by.items()):
        lines.append(f"| {k2} | {len(ds)} | {np.median(ds):.3f} |")
    if cpairs:
        from scipy.stats import spearmanr

        cd = np.array([r["c_dist"] for r in cpairs])
        ad = np.array([r["a_dist"] for r in cpairs])
        rho = spearmanr(cd, ad).correlation
        lines += ["", "## c の距離と音の距離（x_T が同じ2つの音）", "",
                  f"組 {len(cpairs)}（左・初期化 {sum(r['src'] == '左・初期化' for r in cpairs)}、"
                  f"右・最初の6個 {sum(r['src'] == '右・最初の6個' for r in cpairs)}）。順位相関 ρ = {rho:.2f}", "",
                  "| c の距離 | n | 音の距離 中央値 | 25〜75% |", "|---|---:|---:|---|"]
        edges = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 2.0]
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (cd >= lo) & (cd < hi)
            if m.sum():
                q1, md, q3 = np.percentile(ad[m], [25, 50, 75])
                lines.append(f"| {lo:.2f}〜{hi:.2f} | {m.sum()} | {md:.3f} | {q1:.3f}〜{q3:.3f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n出力：{out}/report.md、distances.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
