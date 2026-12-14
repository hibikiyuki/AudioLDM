#!/usr/bin/env python3
"""変異を強くした右（μ 0.5〜0.7）を、MusicLDM で実際に生成して聴き比べる（2026-11-23）。

シミュレーション（scripts/sim_step_size.py）では、変異を μ 0.5〜0.7 に強めると P − N が広がった。
音として変わりすぎていないか、親の面影を残しているかを、実験用の画面と同じ処理（StudyController）で確かめる。

出発点ごとに：
  1. 左で候補を出し、1つ選んで右へ（右の最初の6個）
  2. 右の1つを選び、今の設定（μ 0.15〜0.35）で次の6個
  3. 次の世代に残ったエリート（＝選んだ音とまったく同じ音）を選び直し、μ 0.5〜0.7 で次の6個
     （2 と 3 の順番は出発点ごとに入れ替える）
  4. 同じ音を左へ持ち帰り、x_T だけ引き直した6個（比べるための基準）
音の距離（CLAP 音声埋め込みの 1 − cos）を測り、聴き比べの画面（--serve）を出す。

使い方:
  python scripts/listen_mutation_check.py --starts 6            # 生成して測る
  python scripts/listen_mutation_check.py --serve               # 聴き比べの画面（http://localhost:8080/）
  # 2026-11-24：比べる μ を指定し、別のフォルダに出す（前の結果を上書きしない）
  python scripts/listen_mutation_check.py --settings 0.4-0.5,0.5-0.6 --tag mu04_05
  python scripts/listen_mutation_check.py --tag mu04_05 --serve
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("HF_HOME", "/tmp/huggingface_cache")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "output" / "listen_mutation_check"
CAPTION_POOL = "scripts/outputs/semantic_pool/semantic_pool_captions.json"
OP_ORDER = {"外挿＋変異": 0, "外挿": 1, "注入": 2, "エリート": 3, "x_T": 4}
SETTINGS = {"今の設定（μ 0.15〜0.35）": (0.15, 0.35), "変異を強く（μ 0.5〜0.7）": (0.5, 0.7)}


def generate(n_starts: int, seed: int) -> dict:
    import numpy as np
    import torch

    from audioldm.prompt_pool import load_pool_json
    import audioldm.study_ui as su

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    _, ctrl = su.create_study_interface(
        "two_axis", population_size=6, backend="musicldm", present_seconds=5.12,
        ddim_steps=50, guidance_scale=2.5, cond_crossover="extrapolate", extrap_alpha_range=(1.1, 1.5),
        anchor_floor=0.45, anchor_follow=0.6, selection_feedback=True, condition="P",
        participant_id="MUTCHECK", output_dir=str(OUT / "sessions"), injection_band=(0.2, 0.7),  # 12-14 まで (-1.0, 0.7)
        prompt_pool=load_pool_json(CAPTION_POOL), pool_embeddings_path=CAPTION_POOL)
    pop = ctrl.itf.iec_system.population
    rng = random.Random(seed)
    names = list(SETTINGS)
    mu0 = (su.STUDY_EVOLVE["mu_min"], su.STUDY_EVOLVE["mu_max"])
    starts = []
    for s in range(n_starts):
        print(f"\n=== 出発点 {s + 1}/{n_starts} ===", flush=True)
        ctrl.generate_left()
        ctrl.start_right(rng.randrange(len(ctrl.left_paths)))
        j = rng.randrange(len(ctrl.right_paths))
        parent = ctrl.right_paths[j]
        order = names if s % 2 == 0 else names[::-1]
        rows = {}
        sel = j
        for name in order:
            su.STUDY_EVOLVE["mu_min"], su.STUDY_EVOLVE["mu_max"] = SETTINGS[name]
            ctrl.next_right([sel])
            inds = pop.current_generation
            ops = []
            for ind in inds:
                md = ind.metadata
                ops.append("エリート" if md.get("elite") else
                           {"extrapolate_then_mutate": "外挿＋変異", "crossover_conditioning_extrapolate": "外挿",
                            "random_sample": "注入"}.get(md.get("operation") or md.get("initialization"), "?"))
            rows[name] = list(zip(list(ctrl.right_paths), ops))
            sel = ops.index("エリート")           # 次は、同じ音（エリート）を選び直す
        su.STUDY_EVOLVE["mu_min"], su.STUDY_EVOLVE["mu_max"] = mu0
        ctrl.back_left([sel])                     # 同じ音を持ち帰り、x_T だけ引き直す
        rows["x_T だけ引き直し（基準）"] = [(p, "x_T") for p in ctrl.left_paths]
        starts.append({"parent": parent, "order": order, "rows": rows})
    return {"starts": starts, "session": str(ctrl.itf.session_dir), "settings": names}


def measure(man: dict) -> list[str]:
    import numpy as np
    from collections import defaultdict
    from diagnose_audio_motion import Embedder, dist

    emb = Embedder()
    by = defaultdict(list)
    for st in man["starts"]:
        P = emb.audio([st["parent"]])[0]
        for name, items in st["rows"].items():
            E = emb.audio([p for p, _ in items])
            for (p, op), e in zip(items, E):
                d = dist(P, e)
                if op == "エリート":
                    by[("エリート（同じ音のはず）", "")].append(d)
                    continue
                by[(name, op)].append(d)
    lines = ["| 設定 | 生まれ方 | n | 親からの音の距離 中央値 | 最小〜最大 |", "|---|---|---:|---:|---|"]
    for (name, op), ds in by.items():
        lines.append(f"| {name} | {op} | {len(ds)} | {np.median(ds):.3f} | {min(ds):.3f}〜{max(ds):.3f} |")
    return lines


def serve(man: dict, port: int) -> None:
    import gradio as gr

    names = man.get("settings", list(SETTINGS))   # 行の名前は生成したときのもの
    with gr.Blocks(title="変異の聴き比べ") as demo:
        gr.Markdown(f"# 変異の聴き比べ（{' と '.join(names)}）\n"
                    "各出発点で、まず「選んだ音（親）」を聴き、そのあと各行の6個を聴いてください。"
                    "見るところ：親の面影が残っているか／変わりすぎて別物になっていないか／今の設定より「動いた」と感じるか。")
        for k, st in enumerate(man["starts"]):
            gr.Markdown(f"## 出発点 {k + 1}")
            gr.Audio(st["parent"], label="選んだ音（親）", interactive=False)
            # 行の順番も固定する（生成した順ではなく、今の設定 → 変異を強く → x_T だけ引き直し）
            for name in names + ["x_T だけ引き直し（基準）"]:
                items = st["rows"][name]
                gr.Markdown(f"**{name}**")
                # 生まれ方の順にそろえる（外挿＋変異が、どの行でも左から同じ位置に来る）
                items = sorted(items, key=lambda it: OP_ORDER.get(it[1], 9))
                with gr.Row():
                    for p, op in items:
                        gr.Audio(p, label=op, interactive=False, min_width=120)
    demo.launch(server_name="0.0.0.0", server_port=port, allowed_paths=[str(ROOT / "output")], show_api=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261123)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--settings", default=None, help="比べる μ の範囲。例 0.4-0.5,0.5-0.6（既定は 0.15〜0.35 と 0.5〜0.7）")
    ap.add_argument("--tag", default=None, help="出力を output/listen_mutation_check/<tag>/ に分ける")
    args = ap.parse_args()
    global OUT, SETTINGS
    if args.tag:
        OUT = OUT / args.tag
    if args.settings:
        SETTINGS = {}
        for part in args.settings.split(","):
            lo, hi = (float(x) for x in part.split("-"))
            SETTINGS[f"μ {lo:g}〜{hi:g}"] = (lo, hi)
    OUT.mkdir(parents=True, exist_ok=True)
    mpath = OUT / "manifest.json"
    if args.serve:
        serve(json.loads(mpath.read_text(encoding="utf-8")), args.port)
        return 0
    man = generate(args.starts, args.seed)
    mpath.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# 変異を強くした右の音の動き", "", f"出発点 {len(man['starts'])}、セッション {man['session']}",
             "音の距離は CLAP 音声埋め込みの 1 − cos。参考：自己試行の x_T 引き直しは 0.137〜0.165。", ""]
    lines += measure(man)
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
