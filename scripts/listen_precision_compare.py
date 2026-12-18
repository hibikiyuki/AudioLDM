#!/usr/bin/env python3
"""計算の精度と DDIM の段階数を変えて、同じ (c, x_T) の音を聴き比べ、メルスペクトログラムで見比べる（2026-12-18 作成）。

本実験の時間を縮めるために、生成を速くできるかを確かめる。
  ref200：fp32・DDIM 200 段階。MusicLDM の論文と diffusers の MusicLDMPipeline の既定の段階数（基準）
  fp32  ：fp32・DDIM 50 段階。今のシステム。MusicLDM の公式実装（RetroCirce/MusicLDM の infer_musicldm.py）も fp32
  tf32  ：DDIM 50 段階。fp32 のまま、行列の掛け算だけ GPU の TF32 で行う（torch.backends.cuda.matmul.allow_tf32 = True）
  fp16  ：DDIM 50 段階。重みも途中の値も 16 ビット。diffusers の使用例と同じく torch_dtype=torch.float16 で読み込む

ref200 を置くのは、200 → 50 段階、fp32 → fp16 と一段ずつ比べると、少しずつの劣化に気づかない
おそれがあるため。両端（ref200 と fp16）を直接比べられるようにする。

結果（2026-12-18）を受けて、本実験の生成は fp16・50 段階にした（backends.DEFAULT_PRECISION）。
この確かめでは c を fp32 の文章の符号化で作り、生成に渡すときだけ fp16 にした。本番も同じ形。

比べるもの：12 行 × 4 通り = 48 個。行は listen_guidance_compare.py と同じ作り方（同じ SEED）。
  音はすべて本番と同じ：MusicLDM・w 2.0（backends.DEFAULT_GUIDANCE）・生成 10.24 秒・
  提示は先頭 5.12 秒・提示の音量の調整（fit_level）
あわせて、6 個の生成 1 回にかかる時間を測る（本番の 1 回と同じ 6 個。3 回の中央値）。

メルスペクトログラム：音量の調整をする前の、提示する先頭 5.12 秒から作る。
  16 kHz・窓 1024・ずらし 160（10 ms）・メル 128 帯（0〜8 kHz）・パワーの dB（1.0 を 0 dB）。
  色の範囲は全 48 個で共通（最大値から 80 dB 下まで）。差の図は |dB の差|（0〜20 dB）。
  「メルの差」は、80 dB の範囲に収めた 2 つの dB の差の絶対値の平均。

使い方:
  python scripts/listen_precision_compare.py              # 音・図・manifest.json を作る（GPU。output/precision_compare/）
  python scripts/listen_precision_compare.py --spec-only  # 保存した音（raw.npz）から図と差だけ作り直す
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("HF_HOME", "/tmp/huggingface_cache")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "output" / "precision_compare"
MODES = ("ref200", "fp32", "tf32", "fp16")
STEPS = {"ref200": 200, "fp32": 50, "tf32": 50, "fp16": 50}
PRESENT_S = 5.12
N_TIMING = 3
SR = 16000

# メルスペクトログラムの設定
N_FFT, HOP, N_MELS, FMAX = 1024, 160, 128, 8000
TOP_DB = 80.0
DIFF_MAX_DB = 20.0
DIFF_REFS = ("ref200", "fp32")     # 差の図の基準：DDIM 200（fp32）と、今の fp32・50 段階


def _set_tf32(on: bool) -> None:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = on   # PyTorch の既定は False
    torch.backends.cudnn.allow_tf32 = True       # 畳み込みは既定で True（公式実装の torch 1.13.1 でも同じ）


def generate_all() -> None:
    import soundfile as sf
    import torch
    from diffusers import MusicLDMPipeline

    import listen_band_drift as lbd        # 本番と同じ組み立て（_build_pipe・_run_sequence・_x_T）
    import listen_guidance_compare as lgc  # 同じ行（_texts・SEED・BAND・_clap_cos）
    from audioldm.backends import DEFAULT_GUIDANCE
    from audioldm.present_level import fit_level

    if (OUT / "manifest.json").exists():
        sys.exit(f"{OUT / 'manifest.json'} がすでにある。作り直すなら消してから")
    (OUT / "wav").mkdir(parents=True, exist_ok=True)
    _set_tf32(False)
    pipe, pool = lbd._build_pipe(precision="fp32")   # fp32・TF32・200 段階はこのパイプライン。fp16 は下で別に読み込む
    w = DEFAULT_GUIDANCE["musicldm"]
    pipe.backend.guidance_scale = w          # _build_pipe は 2.5 を渡すので、本番の 2.0 に戻す
    rng = np.random.default_rng(lgc.SEED)

    # 行の作り方は listen_guidance_compare.py と同じ
    rows = lgc._texts()
    idx = [int(i) for i in rng.choice(len(pool), 8, replace=False)]
    for i in idx[:4]:
        rows.append({"kind": "左", "label": "左の候補（説明文の c）", "text": pool[i], "pool_index": i})
    for i in idx[4:]:
        rows.append({"kind": "右", "label": "右を 5 回進めた後の c", "text": pool[i], "pool_index": i})
    for r, row in enumerate(rows):
        row["row"] = r
        row["x_T_seed"] = int(rng.integers(0, 2**31 - 1))

    real_gen = pipe._generate_audio_batch_conditioning
    pipe._generate_audio_batch_conditioning = lambda genotypes, *a, **k: [np.zeros(16, np.float32)] * len(genotypes)
    cs = []
    with torch.no_grad():
        for row in rows:
            c0 = pipe._encode_text_single(row["text"]).clone()
            if row["kind"] != "右":
                cs.append(c0.reshape(1, 1, -1))
                continue
            sd = {"xt2": row["x_T_seed"], "np": int(rng.integers(0, 2**31 - 1)), "sel": int(rng.integers(0, 2**31 - 1))}
            seq = lbd._run_sequence(pipe, row["text"], c0, sd, lgc.BAND)
            row["sequence"] = {"seeds": sd, "steps": seq["steps"]}
            c = torch.tensor(seq["final"], dtype=torch.float32).reshape(1, 1, -1).to(pipe.device)
            row["cos_to_start"] = lbd._cos(c, c0)
            cs.append(c)
    pipe._generate_audio_batch_conditioning = real_gen

    c_batch = torch.cat(cs).to(pipe.device)
    x_batch = torch.cat([lbd._x_T(pipe, row["x_T_seed"]) for row in rows])
    duration = pipe.backend.duration

    print("fp16 のパイプラインを読み込み中（diffusers の使用例と同じ torch_dtype=torch.float16）", flush=True)
    p16 = MusicLDMPipeline.from_pretrained(pipe.backend.model_name, torch_dtype=torch.float16).to(pipe.device)
    p16.set_progress_bar_config(disable=True)

    def generate(mode: str, c, x) -> list:
        _set_tf32(mode == "tf32")
        with torch.no_grad():
            if mode == "fp16":
                out = p16(prompt_embeds=c.reshape(c.shape[0], -1).half(), latents=x.half(),
                          num_inference_steps=STEPS[mode], guidance_scale=w, audio_length_in_s=duration)
                wavs = [np.asarray(a, dtype=np.float32).reshape(-1) for a in out.audios]
            else:
                pipe.backend.ddim_steps = STEPS[mode]
                ws, _ = pipe.backend.generate(c, x)
                wavs = [np.asarray(a, dtype=np.float32).reshape(-1) for a in ws]
        torch.cuda.synchronize()
        _set_tf32(False)
        pipe.backend.ddim_steps = 50
        return wavs

    timing = {}
    for mode in MODES:
        generate(mode, c_batch[:6], x_batch[:6])          # 1 回目は除く（立ち上がりの分）
        ts = []
        for _ in range(N_TIMING):
            t0 = time.time()
            generate(mode, c_batch[:6], x_batch[:6])
            ts.append(time.time() - t0)
        timing[mode] = {"median_seconds": float(np.median(ts)), "runs": [round(t, 3) for t in ts]}
        print(f"  {mode}: 6 個の生成 1 回 {np.median(ts):.2f} 秒", flush=True)

    n_present = int(PRESENT_S * SR)
    raw = {}
    for mode in MODES:
        wavs = generate(mode, c_batch, x_batch)
        for row, c, full in zip(rows, cs, wavs):
            a = full[:n_present]
            finite = bool(np.isfinite(a).all())
            a = np.nan_to_num(a)
            raw[f"{row['row']:02d}_{mode}"] = a
            a_fit, gain = fit_level(a, SR, pipe.present_rms_cap_dbfs, pipe.present_a_cap_db, pipe.present_a_floor_db)
            name = f"{row['row']:02d}_{mode}.wav"
            sf.write(OUT / "wav" / name, np.asarray(a_fit, dtype=np.float32), SR, subtype="PCM_16")
            row.setdefault("audio", {})[mode] = {
                "file": f"wav/{name}", "gain_db": float(gain), "finite": finite,
                "rms_dbfs_raw": float(20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-12)),
                "clap_cos": lgc._clap_cos(pipe, a, c)}
        print(f"  {mode}：12 個を書き出した", flush=True)
    np.savez_compressed(OUT / "raw.npz", **raw)    # 音量の調整をする前の提示 5.12 秒（図はここから作る）

    out = {"created": datetime.now().isoformat(timespec="seconds"), "seed": lgc.SEED, "modes": list(MODES),
           "ddim_steps": STEPS, "scheduler": type(pipe.backend.pipe.scheduler).__name__,
           "guidance_scale": w, "band": list(lgc.BAND), "present_seconds": PRESENT_S,
           "backend": "musicldm", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "timing_batch6": timing, "rows": rows}
    (OUT / "manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"書き出した：{OUT / 'manifest.json'}")


def make_spectrograms() -> None:
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    raw = np.load(OUT / "raw.npz")
    (OUT / "spec").mkdir(exist_ok=True)
    (OUT / "diff").mkdir(exist_ok=True)

    db = {}
    for k in raw.files:
        S = librosa.feature.melspectrogram(y=raw[k].astype(np.float32), sr=SR, n_fft=N_FFT, hop_length=HOP,
                                           win_length=N_FFT, n_mels=N_MELS, fmin=0, fmax=FMAX, power=2.0)
        db[k] = 10.0 * np.log10(np.maximum(S, 1e-10))
    vmax = float(np.ceil(max(float(v.max()) for v in db.values()) / 5.0) * 5.0)
    vmin = vmax - TOP_DB
    clip = {k: np.clip(v, vmin, vmax) for k, v in db.items()}

    def dist(a: str, b: str) -> float:
        return float(np.mean(np.abs(clip[a] - clip[b])))

    def corr(a: str, b: str) -> float:
        return float(np.corrcoef(raw[a], raw[b])[0, 1])

    for row in m["rows"]:
        r = f"{row['row']:02d}"
        for mode in m["modes"]:
            k = f"{r}_{mode}"
            info = row["audio"][mode]
            plt.imsave(OUT / "spec" / f"{k}.png", clip[k], cmap="magma", vmin=vmin, vmax=vmax, origin="lower")
            info["spec"] = f"spec/{k}.png"
            info["mel_diff_db"], info["wave_corr"], info["diff"] = {}, {}, {}
            for ref in DIFF_REFS:
                if ref == mode:
                    continue
                kr = f"{r}_{ref}"
                info["mel_diff_db"][ref] = dist(k, kr)
                info["wave_corr"][ref] = corr(k, kr)
                name = f"{k}_vs_{ref}.png"
                plt.imsave(OUT / "diff" / name, np.abs(clip[k] - clip[kr]), cmap="Reds",
                           vmin=0.0, vmax=DIFF_MAX_DB, origin="lower")
                info["diff"][ref] = f"diff/{name}"

    # 色の帯（凡例）
    grad = np.linspace(0, 1, 256)[None, :].repeat(12, axis=0)
    plt.imsave(OUT / "spec" / "colorbar.png", grad, cmap="magma")
    plt.imsave(OUT / "diff" / "colorbar.png", grad, cmap="Reds")

    # 目安：同じ精度・段階で、別の行の音どうしのメルの差（66 組）
    n = len(m["rows"])
    between = {mode: float(np.median([dist(f"{i:02d}_{mode}", f"{j:02d}_{mode}")
                                      for i, j in combinations(range(n), 2)])) for mode in m["modes"]}
    mel_top = float(librosa.hz_to_mel(FMAX))
    m["spectrogram"] = {
        "sr": SR, "n_fft": N_FFT, "hop": HOP, "n_mels": N_MELS, "fmax": FMAX,
        "vmin_db": vmin, "vmax_db": vmax, "diff_max_db": DIFF_MAX_DB, "diff_refs": list(DIFF_REFS),
        "frames": int(next(iter(db.values())).shape[1]),
        "yticks": [{"hz": f, "frac": float(librosa.hz_to_mel(f)) / mel_top} for f in (250, 500, 1000, 2000, 4000, 8000)],
        "between_rows_median_db": between,
    }
    (OUT / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"色の範囲 {vmin:.0f}〜{vmax:.0f} dB。別の行の音どうしのメルの差（中央値）："
          + "・".join(f"{k} {v:.1f}" for k, v in between.items()))
    for ref in DIFF_REFS:
        for mode in m["modes"]:
            if mode == ref:
                continue
            d = [row["audio"][mode]["mel_diff_db"][ref] for row in m["rows"]]
            c = [row["audio"][mode]["wave_corr"][ref] for row in m["rows"]]
            print(f"  {mode} と {ref}：メルの差 中央値 {np.median(d):.2f} dB（{min(d):.2f}〜{max(d):.2f}）・"
                  f"波形の相関 中央値 {np.median(c):.3f}（{min(c):.3f}〜{max(c):.3f}）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-only", action="store_true", help="保存した音から図と差だけ作り直す")
    args = ap.parse_args()
    if not args.spec_only:
        generate_all()
    make_spectrograms()


if __name__ == "__main__":
    main()
