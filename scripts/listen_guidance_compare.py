#!/usr/bin/env python3
"""ガイダンスの強さ w を 2.0・2.5・3.5 に変えて、同じ (c, x_T) の音を聴き比べる（2026-12-17 作成）。

2.5 は AudioLDM の公開実装の既定値を引き継いだ値で、検討して決めたものではない
（audioldm/pipeline.py の既定値。MusicLDM に替えたときも見直していない。diffusers の
MusicLDMPipeline の既定値は 2.0）。本実験の前に、w を変えると音がどう変わるかを耳で確かめる。
結果（2026-12-17 実験者）：2.5・3.5 では音の崩れを感じ、2.0 では薄い。MusicLDM の既定 2.0 にした（backends.DEFAULT_GUIDANCE）。

比べるもの：12 行 × w 3 通り = 36 個。行ごとに c と x_T を固定し、w だけを変える。
  文章 4 行   ：T で書かれそうな文。お題の翻訳（GAS の出力「Fun songs」「Sad song」）と、
                詳しく書いた文（check_keyword_feasibility.py の crafted）
  左 4 行     ：P の左の候補と同じ c（説明文プールの説明文の CLAP 埋め込みそのもの）
  右 4 行     ：P の右を 5 回進めた後の c。本番と同じ処理（listen_band_drift.py の _run_sequence。
                注入帯は本番の [0.2, 0.7]、選ぶ個体は毎回無作為）。外挿・突然変異を経た c に
                w がどう効くかを見る
  音はすべて本番と同じ：MusicLDM・DDIM 50 段階・生成 10.24 秒・提示は先頭 5.12 秒・提示の音量の調整（fit_level）

使い方:
  python scripts/listen_guidance_compare.py            # 音と manifest.json を作る（GPU。output/guidance_compare/）
"""
from __future__ import annotations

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
import listen_band_drift as lbd  # noqa: E402  本番と同じ組み立て（_build_pipe・_run_sequence・_x_T）

OUT = ROOT / "output" / "guidance_compare"
WS = (2.0, 2.5, 3.5)
BAND = (0.2, 0.7)                 # 本番の注入帯（run_self_trial.py）
SEED = 20261217
PRESENT_S = 5.12
FEAS = ROOT / "output" / "keyword_feasibility" / "tanoshii_kanashii_20261215" / "prompts.json"


def _texts() -> list:
    d = json.loads(FEAS.read_text(encoding="utf-8"))
    rows = []
    for key in ("tanoshii", "kanashii"):
        rows.append({"kind": "文章", "label": f"{d[key]['keyword_ja']}（翻訳）", "text": d[key]["ja"]})
        rows.append({"kind": "文章", "label": f"{d[key]['keyword_ja']}（詳しく書いた文）", "text": d[key]["crafted"]})
    return rows


def _clap_cos(pipe, audio16k: np.ndarray, c) -> float:
    """音の CLAP 音響埋め込みと c の cos（音が c にどれだけ沿っているかの目安）。"""
    import librosa
    import torch
    import torch.nn.functional as F

    p = pipe.backend.pipe
    sr_t = p.feature_extractor.sampling_rate
    a = librosa.resample(np.asarray(audio16k, dtype=np.float32), orig_sr=16000, target_sr=sr_t)
    feat = p.feature_extractor([a], return_tensors="pt", sampling_rate=sr_t).input_features
    with torch.no_grad():
        emb = pipe.backend.clap.get_audio_features(input_features=feat.to(pipe.device))   # CLAP はいつも fp32
    return float(F.cosine_similarity(emb.flatten().float(), c.flatten().float().to(emb.device), dim=0))


def main() -> None:
    import soundfile as sf
    import torch

    from audioldm.present_level import fit_level

    if (OUT / "manifest.json").exists():
        sys.exit(f"{OUT / 'manifest.json'} がすでにある。作り直すなら消してから")
    (OUT / "wav").mkdir(parents=True, exist_ok=True)
    pipe, pool = lbd._build_pipe()
    rng = np.random.default_rng(SEED)

    rows = _texts()
    idx = [int(i) for i in rng.choice(len(pool), 8, replace=False)]
    for i in idx[:4]:
        rows.append({"kind": "左", "label": "左の候補（説明文の c）", "text": pool[i], "pool_index": i})
    for i in idx[4:]:
        rows.append({"kind": "右", "label": "右を 5 回進めた後の c", "text": pool[i], "pool_index": i})
    for r, row in enumerate(rows):
        row["row"] = r
        row["x_T_seed"] = int(rng.integers(0, 2**31 - 1))

    # c を作る（右は本番と同じ処理で 5 回進める。進める間は音を作らない）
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
            seq = lbd._run_sequence(pipe, row["text"], c0, sd, BAND)
            row["sequence"] = {"seeds": sd, "steps": seq["steps"]}
            c = torch.tensor(seq["final"], dtype=torch.float32).reshape(1, 1, -1).to(pipe.device)
            row["cos_to_start"] = lbd._cos(c, c0)
            cs.append(c)
    pipe._generate_audio_batch_conditioning = real_gen
    for row, c in zip(rows, cs):
        row["c_norm"] = float(c.norm())

    # 音を作る（w だけを変える）
    sr = 16000
    n_present = int(PRESENT_S * sr)
    c_batch = torch.cat(cs).to(pipe.device)
    x_batch = torch.cat([lbd._x_T(pipe, row["x_T_seed"]) for row in rows])
    t0 = datetime.now()
    for w in WS:
        pipe.backend.guidance_scale = w
        with torch.no_grad():
            wavs, _ = pipe.backend.generate(c_batch, x_batch)
        for row, c, wav in zip(rows, cs, wavs):
            full = np.asarray(wav).reshape(-1)
            a = full[:n_present]
            a_fit, gain = fit_level(a, sr, pipe.present_rms_cap_dbfs, pipe.present_a_cap_db, pipe.present_a_floor_db)
            name = f"{row['row']:02d}_w{w:.1f}.wav"
            sf.write(OUT / "wav" / name, np.asarray(a_fit, dtype=np.float32), sr, subtype="PCM_16")
            row.setdefault("audio", {})[f"{w:.1f}"] = {
                "file": f"wav/{name}", "gain_db": float(gain),
                "rms_dbfs_raw": float(20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-12)),
                "clap_cos": _clap_cos(pipe, a, c)}
        print(f"  w={w}（{(datetime.now() - t0).total_seconds():.0f} 秒）", flush=True)
    pipe.backend.guidance_scale = 2.5

    out = {"created": datetime.now().isoformat(timespec="seconds"), "seed": SEED, "ws": list(WS),
           "band": list(BAND), "ddim_steps": 50, "present_seconds": PRESENT_S, "backend": "musicldm",
           "rows": rows}
    (OUT / "manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"書き出した：{OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
