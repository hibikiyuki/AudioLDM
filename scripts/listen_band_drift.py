#!/usr/bin/env python3
"""注入帯：右で世代を重ねたときの漂流を、人が聴いて確かめる（2026-12-11 作成）。

規則の正本は local/注入帯_漂流確認_規則案.md（2026-12-07）。ここに写したのは、その §0〜§7 の要点である。
**状態：案のまま終了（2026-12-14）。** 規則は確定せず、2 人による聴取は行っていない。実験者本人が 12-12 に
?id=TRY で試しに聴いた後、この規則によらずに下端を 0.2 と決めた（docs/caption_pool_procedure.md 付録 A.8）。
TRY の列（output/band_drift/sequences.json）と回答は、scripts/measure_band_lower_median.py --drift が使う。
以下は 12-07〜12 の案の記録である。
（12-07〜13 の状態：案（実験者の了承前）。了承したら、この行を「確定（日付）」に書き換え、以後は規則を変えない。）
音と問題は先に作ってあるが、規則の了承より前に、実験者は音を聴かない（聴いてから規則を決めると、
「聴く前に決めた」と書けなくなる）。

問い：右で世代を重ねたとき、下端を外すと、下端を置いた場合より、出発点からジャンルが離れるか。

比べる 2 つの帯（違いは下端の有無だけ。上端 0.7 は音の変化量で決めた値なので、どちらも同じ）
  下端あり [0.39, 0.7]：12-05 まで使っていた下端 0.39（オープンキャンパスの逸脱への対策に由来する）
  下端なし [−1, 0.7] ：今の帯
  戻す場合の下端は 0.39 に限る。ほかの値は探さない。

作るもの（--make）
  - 出発点：説明文プール（1,714 本）から c* を 60 本無作為に選ぶ（種 0）。前回の聴取（output/band_measure/）で
    使った c* は除く。聴く人ごとに 30 本ずつ（A と B は別の c*）。c* ごとに x_T を 2 つ（x_T1 は出発点の音、
    x_T2 は右の列）
  - 右の列：c* ごとに、2 つの帯で 1 本ずつ。本番の P と同じ処理（AudioLDM_IEC.initialize_population_conditioning
    と evolve_population_conditioning。STUDY_EVOLVE、外挿交叉、歯止め 0.45、追随 0.6、最初の 6 個は並べ替え）で
    右を 5 世代進める。x_T は x_T2 に固定する
  - 選び方：各世代で、エリート（最初の 6 個では出発点そのもの）を除く 5 体から 1 体を無作為に選ぶ。
    5 回進めた後の 6 個からも同じように 1 体を選び、それを「5 世代後の音」とする
    （選択が漂流を打ち消さない、厳しめの状況に当たる）
  - 乱数：2 本の列で、選ぶ位置の乱数・x_T の種・説明文を引く乱数の種をそろえる。違いは帯だけ
  - 各世代の c、選んだ子の作り方、引いた説明文とその cos を sequences.json に残す
  - 音：先頭 5.12 秒、提示の音量は本番と同じ（上限と下限。audioldm/present_level.fit_level）

聴く対（1 人 72 問、およそ 18 分。中ほどに休憩の画面）
  下端あり：(c*, x_T1) と (5 世代後の c〔下端あり〕, x_T2) … 30
  下端なし：(c*, x_T1) と (5 世代後の c〔下端なし〕, x_T2) … 30
  基準    ：(c*, x_T1) と (c*, x_T2)。尺度の目安で、判定には使わない … 10
  確認    ：同じ音を 2 回 … 2
  x_T を入れ違えて対にするのは、前回の聴取（付録 A.7）と同じ扱いである。
  問いの順番は無作為（同じ c* の対は続けない）。左右は、種類ごとにちょうど半数を入れ替える。

問い（前回と同じ）：2 つの音は、ジャンルとしてどのくらい違いますか？
  1 違わない（同じジャンル）／2 少し違う（近いジャンル）／3 ある程度違う／4 かなり違う／5 まったく違う（別の種類の曲）
  楽器・テンポ・雰囲気・音質の違いは数えないよう求める。聴く人には、帯や仮説、対の種類を伝えない。
  実験者本人の回答（?id=TRY）は判定に使わない。

判定の規則（--summary）
  - c* ごとに d = 評定〔下端なし〕− 評定〔下端あり〕
  - 主：d の平均 D の 90% 区間（c* を単位に、聴く人ごとに c* を復元抽出するブートストラップ、10,000 回）
  - 副：「かなり違う」以上（4・5）の割合の差 D4 = 割合〔下端なし〕− 割合〔下端あり〕。同じ方法で 90% 区間
  - D と D4 のどちらかで、90% 区間がまるごと 0 より上なら、下端 0.39 を戻して帯を [0.39, 0.7] にする。
    どちらも当たらなければ [−1, 0.7] のままとする
  - 除外：確認の 2 問のどちらかに 3 以上を付けた人と、最後まで答えなかった人
  - 使わないもの：P と N の差（シミュレーションも含む）、参加者のデータ（PILOT を含む）。結果を見てから
    帯の候補を足さない

使い方:
  export NUMBA_CACHE_DIR=/tmp/numba_cache
  python scripts/listen_band_drift.py --make               # 列・音・問題を作る（GPU。output/band_drift/）
  python scripts/listen_band_drift.py --zip local/注入帯_漂流確認_音.zip   # 実験者用に、名前付きの音を zip にまとめる
  python scripts/listen_band_drift.py --serve --port 8090  # 画面。聴く人 A は http://localhost:8090/?id=A
                                                          # 試し（集計に入らない）は ?id=TRY。やり直すなら answers_TRY.jsonl を消す
  python scripts/listen_band_drift.py --summary            # 集計して規則を当てる（local/注入帯_漂流確認.md）
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import sys
import zipfile
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("HF_HOME", "/tmp/huggingface_cache")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CAPTION_POOL = "scripts/outputs/semantic_pool/semantic_pool_captions.json"   # 本番と同じ（run_self_trial.py）
PREV_MANIFEST = ROOT / "output" / "band_measure" / "manifest.json"           # 前回の聴取の c*（除く）
OUT = ROOT / "output" / "band_drift"
REPORT = ROOT / "local" / "注入帯_漂流確認.md"

BANDS = {"下端あり": (0.39, 0.7), "下端なし": (-1.0, 0.7)}
LISTENERS = ("A", "B")
N_PER_LISTENER = 30
N_BASE = 10          # 基準の対（1 人あたり）
N_GEN = 5
SEED = 0
PRESENT_S = 5.12
# 本番の右（audioldm/study_ui.py の STUDY_EVOLVE と next_right、scripts/run_self_trial.py の起動引数）
EVOLVE = dict(mutation_mu_range=(0.4, 0.5), p_mut=0.7, elite_count=1, random_sample_count=2, random_b1_count=0,
              x_T_mode="shared", weighted_b2=True, crossover_type="extrapolate", extrap_alpha_range=(1.1, 1.5),
              anchor_floor=0.45, anchor_follow=0.6)
INJECT_ALPHA = 0.4
TYPES = ("下端あり", "下端なし", "基準", "確認")
CI = 0.90
N_BOOT = 10000


# ---------------------------------------------------------------- 列を作る
def _build_pipe(precision=None):
    from audioldm.iec_pipeline import AudioLDM_IEC
    from audioldm.prompt_pool import load_pool_json

    pool = load_pool_json(str(ROOT / CAPTION_POOL))
    # launch_iec_demo.py が本番で渡すのと同じ値（model_name は MusicLDM では使われない）
    # precision は 2026-12-18 に足した（None は backends の既定＝fp16。この確かめの当時は fp32）
    pipe = AudioLDM_IEC(model_name="audioldm-m-full", population_size=6, duration=None, ga_mode="latent",
                        injection_band=BANDS["下端なし"], prompt_pool=pool,
                        pool_embeddings_path=str(ROOT / CAPTION_POOL), backend="musicldm",
                        ddim_steps=50, guidance_scale=2.5, present_seconds=PRESENT_S, precision=precision)
    pipe.ga_mode = "conditioning"      # create_study_interface と同じ
    pipe.shuffle_initial = True        # 本番の画面と同じ（study_ui.py。最初の 6 個を並べ替える）
    return pipe, pool


def _cos(a, b) -> float:
    import torch.nn.functional as F
    return float(F.cosine_similarity(a.flatten().float(), b.flatten().float().to(a.device), dim=0))


def _x_T(pipe, seed: int):
    """initialize_population_conditioning（x_T_mode="shared"）と同じ作り方。"""
    import torch
    gen = torch.Generator(device=pipe.device).manual_seed(int(seed))
    return torch.randn((1,) + tuple(pipe.latent_shape), device=pipe.device, generator=gen)


def _is_kept(ind) -> bool:
    md = ind.metadata
    return bool(md.get("elite")) or md.get("initialization") == "base_kept"


def _run_sequence(pipe, caption: str, c_star, seeds: dict, band) -> dict:
    """本番の P と同じ処理で右を N_GEN 世代進め、各世代で無作為に 1 体を選ぶ。音は作らない。"""
    pipe.injection_band = tuple(band)
    pipe.reset_inject_history()
    for k in ("_anchor_evolved", "_anchor_follows", "_anchor_returns", "_anchor_replaced"):
        if hasattr(pipe, k):
            delattr(pipe, k)
    pipe.population.generation_number = 0
    pipe.population.current_generation = []
    pipe.population.history = []
    np.random.seed(seeds["np"])                 # 説明文を引く乱数（プールからの選択は np.random を使う）
    sel_rng = random.Random(seeds["sel"])       # 選ぶ位置
    pipe.initialize_population_conditioning(
        prompt=caption, slerp_alpha=INJECT_ALPHA, x_T_seed=seeds["xt2"], x_T_mode="shared",
        base_embedding=c_star, advance_generation=False, weighted_b2=EVOLVE["weighted_b2"])
    c_start = pipe._conditioning_c_start
    steps = []
    for g in range(N_GEN + 1):
        cur = pipe.population.current_generation
        cand = [i for i, ind in enumerate(cur) if not _is_kept(ind)]
        assert len(cand) == 5, f"エリートを除くと {len(cand)} 体（5 のはず）"
        k = sel_rng.choice(cand)
        ind = cur[k]
        md = ind.metadata
        op = md.get("operation") or md.get("initialization")
        d_text = md.get("pool_prompt") if "mutate" in str(op) else (
            md.get("rand_prompt") if op in ("random_sample", "slerp_prompt") else None)
        anchor = pipe._conditioning_c_base
        step = {"generation": g, "picked": k, "operation": op, "direction": d_text,
                "cos_to_start": _cos(ind.embedding, c_start), "anchor_cos_to_start": _cos(anchor, c_start)}
        if d_text:
            e = pipe._encode_text_single(d_text)
            step["direction_cos_to_anchor"] = _cos(e, anchor)
            step["direction_cos_to_start"] = _cos(e, c_start)
        steps.append(step)
        if g == N_GEN:
            return {"band": list(band), "steps": steps, "final": ind.embedding.detach().cpu().flatten().tolist()}
        pipe.evolve_population_conditioning(selected_indices=[k], **EVOLVE)


def make_sequences(n_ref: int) -> None:
    import torch

    OUT.mkdir(parents=True, exist_ok=True)
    seq_path = OUT / "sequences.json"
    if seq_path.exists():
        sys.exit(f"{seq_path} がすでにある。作り直すなら消してから（回答が始まっていないか確かめる）")
    if not PREV_MANIFEST.exists():
        sys.exit(f"{PREV_MANIFEST} がない（前回の聴取の c* を除けない）")
    prev = {r["caption"] for r in json.loads(PREV_MANIFEST.read_text(encoding="utf-8"))["refs"]}
    pipe, pool = _build_pipe()
    usable = [i for i, t in enumerate(pool) if t not in prev]
    rng = np.random.default_rng(SEED)
    refs = [int(i) for i in rng.choice(usable, n_ref, replace=False)]
    seeds = [{k: int(v) for k, v in zip(("xt1", "xt2", "np", "sel"), rng.integers(0, 2**31 - 1, 4))} for _ in refs]

    # 列を作る間は音を作らない（本番の処理のうち、生成だけを差し替える。c の作り方は変えない）
    real_gen = pipe._generate_audio_batch_conditioning
    pipe._generate_audio_batch_conditioning = lambda genotypes, *a, **k: [np.zeros(16, np.float32)] * len(genotypes)
    out = {"created": datetime.now().isoformat(timespec="seconds"), "seed": SEED, "pool": CAPTION_POOL,
           "excluded_prev": len(prev), "n_gen": N_GEN, "evolve": {k: list(v) if isinstance(v, tuple) else v
                                                                  for k, v in EVOLVE.items()},
           "inject_alpha": INJECT_ALPHA, "bands": BANDS, "refs": []}
    t0 = datetime.now()
    with torch.no_grad():
        for r, (idx, sd) in enumerate(zip(refs, seeds)):
            caption = pool[idx]
            c_star = pipe._encode_text_single(caption).clone()
            rec = {"ref": r, "pool_index": idx, "caption": caption, "seeds": sd, "c_star": c_star.cpu().flatten().tolist(),
                   "sequences": {}}
            for name, band in BANDS.items():
                rec["sequences"][name] = _run_sequence(pipe, caption, c_star, sd, band)
            out["refs"].append(rec)
            el = (datetime.now() - t0).total_seconds()
            print(f"  列 {r + 1}/{len(refs)}（{el:.0f} 秒）", flush=True)
    pipe._generate_audio_batch_conditioning = real_gen
    seq_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"書き出した：{seq_path}")
    make_audio(pipe)


def make_audio(pipe=None, batch: int = 12) -> None:
    """出発点 (c*, x_T1)・基準 (c*, x_T2)・5 世代後 (c_final, x_T2) を 2 つの帯で作る。"""
    import soundfile as sf
    import torch

    from audioldm.present_level import fit_level

    seq = json.loads((OUT / "sequences.json").read_text(encoding="utf-8"))
    if pipe is None:
        pipe, _ = _build_pipe()
    sr = 16000
    n_present = int(PRESENT_S * sr)
    (OUT / "wav").mkdir(parents=True, exist_ok=True)
    items = []
    for rec in seq["refs"]:
        r, sd = rec["ref"], rec["seeds"]
        c_star = rec["c_star"]
        items.append({"ref": r, "kind": "start", "c": c_star, "seed": sd["xt1"]})
        items.append({"ref": r, "kind": "base", "c": c_star, "seed": sd["xt2"]})
        for name in BANDS:
            items.append({"ref": r, "kind": name, "c": rec["sequences"][name]["final"], "seed": sd["xt2"]})
    for it in items:
        it["path"] = str(OUT / "wav" / f"{it['ref']:02d}_{it['kind']}.wav")
    todo = [it for it in items if not Path(it["path"]).exists()]
    print(f"音 {len(items)} 個（未生成 {len(todo)} 個）", flush=True)
    t0 = datetime.now()
    with torch.no_grad():
        for k in range(0, len(todo), batch):
            chunk = todo[k:k + batch]
            cs = torch.cat([torch.tensor(it["c"], dtype=torch.float32).reshape(1, 1, -1) for it in chunk]).to(pipe.device)
            xs = torch.cat([_x_T(pipe, it["seed"]) for it in chunk])
            wavs, _ = pipe.backend.generate(cs, xs)
            for it, w in zip(chunk, wavs):
                a = np.asarray(w).reshape(-1)[:n_present]
                a, gain = fit_level(a, sr, pipe.present_rms_cap_dbfs, pipe.present_a_cap_db, pipe.present_a_floor_db)
                it["gain_db"] = float(gain)
                sf.write(it["path"], np.asarray(a, dtype=np.float32), sr)
            el = (datetime.now() - t0).total_seconds()
            done = k + len(chunk)
            print(f"  {done}/{len(todo)}（{el:.0f} 秒、残り約 {el / done * (len(todo) - done) / 60:.0f} 分）", flush=True)
    man = {"created": datetime.now().isoformat(timespec="seconds"), "present_s": PRESENT_S,
           "items": [{k: v for k, v in it.items() if k != "c"} for it in items]}
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"書き出した：{OUT / 'manifest.json'}")
    make_plans()


# ---------------------------------------------------------------- 問題を作る
def make_plans() -> None:
    seq = json.loads((OUT / "sequences.json").read_text(encoding="utf-8"))
    wav = lambda r, kind: str(OUT / "wav" / f"{r:02d}_{kind}.wav")  # noqa: E731
    rng = random.Random(SEED)
    refs = [rec["ref"] for rec in seq["refs"]]
    cap = {rec["ref"]: rec["caption"] for rec in seq["refs"]}
    per = len(refs) // len(LISTENERS)               # 本番は 30（試運転で本数を減らしたときだけ違う）
    n_base = min(N_BASE, max(per - 2, 0))
    for li, lid in enumerate(LISTENERS):
        path = OUT / f"plan_{lid}.json"
        if path.exists():
            sys.exit(f"{path} がすでにある。作り直すなら消してから（回答が始まっていないか確かめる）")
        mine = refs[li * per:(li + 1) * per]
        pairs = []
        for r in mine:
            for t in ("下端あり", "下端なし"):
                pairs.append({"type": t, "ref": r, "ref_caption": cap[r], "wav": [wav(r, "start"), wav(r, t)]})
        order = mine[:]
        rng.shuffle(order)
        for r in order[:n_base]:
            pairs.append({"type": "基準", "ref": r, "ref_caption": cap[r], "wav": [wav(r, "start"), wav(r, "base")]})
        for r in order[n_base:n_base + 2]:            # 基準のない c* から 2 本
            pairs.append({"type": "確認", "ref": r, "ref_caption": cap[r], "wav": [wav(r, "start"), wav(r, "start")]})
        for _ in range(100000):
            rng.shuffle(pairs)
            if all(pairs[j]["ref"] != pairs[j + 1]["ref"] for j in range(len(pairs) - 1)):
                break
        else:
            sys.exit("同じ c* の対が続かない並べ方が見つからなかった")
        for t in TYPES:                                # 種類ごとに、ちょうど半数の左右を入れ替える
            idx = [j for j, p in enumerate(pairs) if p["type"] == t]
            rng.shuffle(idx)
            for j in idx[:len(idx) // 2]:
                pairs[j]["wav"] = pairs[j]["wav"][::-1]
        plan = {"listener": lid, "created": datetime.now().isoformat(timespec="seconds"), "seed": SEED,
                "rule": "local/注入帯_漂流確認_規則案.md", "questions": pairs}
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"書き出した：{path}（{len(pairs)} 問）")


# ---------------------------------------------------------------- 実験者用の zip
README = """# 注入帯の漂流確認：比較用の音（実験者用）

作成：`python scripts/listen_band_drift.py --zip ...`（{created}）。規則：local/注入帯_漂流確認_規則案.md（状態：案）。

**この zip は聴く人に渡さない。** ファイル名に対の種類が出ている。聴く人には `--serve` の画面（名前を伏せて出す）を使う。
**規則を了承するまで、実験者もここの音を聴かない**（聴いてから規則を決めると「聴く前に決めた」と書けなくなる）。

## 中身

`音/cNN/` に c* 1 本ごとの 4 つの音（各 5.12 秒、提示の音量は本番と同じ）：

| ファイル | 何の音か |
|---|---|
| 1_出発点.wav | c* と x_T1（右の列とは別の x_T） |
| 2_基準.wav | c* と x_T2（x_T だけを替えた音。尺度の目安） |
| 3_下端あり_5世代後.wav | 帯 [0.39, 0.7] で右を 5 世代進めた音（x_T2） |
| 4_下端なし_5世代後.wav | 帯 [−1, 0.7]（今の帯）で右を 5 世代進めた音（x_T2） |

聴取で比べるのは「1 と 3」「1 と 4」「1 と 2」（1 は x_T1、ほかは x_T2 なので、x_T を入れ違えた対になる）。

`一覧.csv`：c* ごとの説明文、聴く人（A・B）、5 世代後の c と c* の cos（2 つの帯）、各世代で選んだ子の作り方と引いた説明文。
各世代で、エリートを除く 5 体から 1 体を無作為に選んでいる（選択が漂流を打ち消さない、厳しめの状況）。
"""


def make_zip(dest: Path) -> None:
    seq = json.loads((OUT / "sequences.json").read_text(encoding="utf-8"))
    names = [("start", "1_出発点"), ("base", "2_基準"), ("下端あり", "3_下端あり_5世代後"), ("下端なし", "4_下端なし_5世代後")]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["c", "聴く人", "説明文（c*）"] + [f"{b}：5世代後の cos(c, c*)" for b in BANDS]
               + [f"{b}：世代{g}の作り方／引いた説明文（cos(d, c*)）" for b in BANDS for g in range(N_GEN + 1)])
    per = max(len(seq["refs"]) // len(LISTENERS), 1)
    for rec in seq["refs"]:
        r = rec["ref"]
        lid = LISTENERS[r // per] if r // per < len(LISTENERS) else "—"
        row = [f"c{r + 1:02d}", lid, rec["caption"]]
        row += [f"{rec['sequences'][b]['steps'][-1]['cos_to_start']:.3f}" for b in BANDS]
        for b in BANDS:
            for st in rec["sequences"][b]["steps"]:
                d = st.get("direction")
                row.append(f"{st['operation']}" + (f"／{d}（{st['direction_cos_to_start']:.2f}）" if d else ""))
        w.writerow(row)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.md", README.format(created=datetime.now().strftime("%Y-%m-%d %H:%M")))
        z.writestr("一覧.csv", "﻿" + buf.getvalue())       # Excel で文字化けしないよう BOM を付ける
        for rec in seq["refs"]:
            r = rec["ref"]
            for kind, nm in names:
                z.write(OUT / "wav" / f"{r:02d}_{kind}.wav", f"音/c{r + 1:02d}/{nm}.wav")
    print(f"書き出した：{dest}（{dest.stat().st_size / 1e6:.1f} MB）")


# ---------------------------------------------------------------- 画面（listen_band_lower.py と同じ。休憩の画面を足した）
PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>聴き比べ</title>
<style>
 body{font-family:system-ui,"Hiragino Sans","Noto Sans JP",sans-serif;max-width:640px;margin:2em auto;padding:0 1em;line-height:1.7;color:#222}
 h1{font-size:1.3em} .q{font-size:1.1em;margin:1.2em 0 .6em}
 .pair{display:flex;gap:1em;flex-wrap:wrap;margin:1em 0}
 .snd{flex:1;min-width:240px;border:1px solid #ccc;border-radius:8px;padding:.8em}
 .snd b{display:block;margin-bottom:.4em} audio{width:100%}
 .ans{display:flex;gap:.5em;margin-top:1.2em}
 .ans button{flex:1;padding:.6em .3em;font-size:.95em;line-height:1.35}
 .ans button span{display:block;font-size:1.3em;font-weight:bold}
 button{font-size:1.05em;padding:.7em 1.4em;border-radius:8px;border:1px solid #888;background:#f4f4f4;cursor:pointer}
 button:disabled{opacity:.4;cursor:default} button.go{background:#2a6;color:#fff;border-color:#2a6}
 .note{color:#666;font-size:.92em} .bar{height:6px;background:#eee;border-radius:3px} .bar i{display:block;height:6px;background:#2a6;border-radius:3px}
</style></head><body>
<div id="app">読み込み中…</div>
<script>
const id = new URLSearchParams(location.search).get("id");
const app = document.getElementById("app");
let st = null, played = {}, plays = {}, t0 = 0;
const SCALE = ["違わない<br><small>（同じジャンル）</small>", "少し違う<br><small>（近いジャンル）</small>", "ある程度違う",
               "かなり違う", "まったく違う<br><small>（別の種類の曲）</small>"];
const breakKey = () => "drift_break_" + id;

function intro() {
  app.innerHTML = `<h1>聴き比べのお願い</h1>
  <p>これから ${st.total} 問、2 つの短い音（各 5 秒）を聴き比べていただきます。</p>
  <p>各問で、<b>2 つの音が、ジャンルとしてどのくらい違うか</b>を、5 段階で答えてください。</p>
  <p>ジャンルとは、ロック・クラシック・ジャズ・電子音楽・アンビエントのような、曲の種類のことです。
  <b>楽器・テンポ・雰囲気・音質の違いは数えず</b>、曲の種類としての違いだけを答えてください。
  たとえば、楽器やテンポが違っても同じ種類の曲だと思えば「違わない」を選んでください。
  迷ったときは、直感で選んでください。正解はありません。</p>
  <p class="note">両方の音を一度ずつ聴くと、答えのボタンが押せるようになります。何度聴き直してもかまいません。
  答えた問には戻れません。音量は、最初の問で聴きやすい大きさに合わせ、その後は変えないでください。
  所要時間は 20 分ほどです。半分のところで休憩の画面が出ます。途中でページを閉じても、同じ URL を開くと続きから再開できます。</p>
  <button class="go" onclick="render()">始める</button>`;
}

function rest() {
  app.innerHTML = `<h1>半分が終わりました</h1>
  <p>ここで少し休憩してください。ヘッドホンを外してもかまいません。</p>
  <p>再開するときは、音量を変えずに「続ける」を押してください。</p>
  <button class="go" onclick="localStorage.setItem(breakKey(), '1'); render()">続ける</button>`;
}

function render() {
  if (st.done >= st.total) {
    app.innerHTML = `<h1>終わりました</h1><p>ご協力ありがとうございました。このページを閉じてください。</p>`;
    return;
  }
  const n = st.done;
  if (n === Math.floor(st.total / 2) && !localStorage.getItem(breakKey())) { rest(); return; }
  played = {0: false, 1: false}; plays = {0: 0, 1: 0}; t0 = Date.now();
  app.innerHTML = `<div class="bar"><i style="width:${100 * n / st.total}%"></i></div>
  <div class="q">問 ${n + 1} / ${st.total}：2 つの音は、ジャンルとしてどのくらい違いますか？</div>
  <div class="pair">
    <div class="snd"><b>音 1</b><audio id="a0" controls preload="auto" src="/audio?id=${id}&q=${n}&s=0"></audio></div>
    <div class="snd"><b>音 2</b><audio id="a1" controls preload="auto" src="/audio?id=${id}&q=${n}&s=1"></audio></div>
  </div>
  <div class="ans">${SCALE.map((l, i) =>
    `<button class="r" disabled onclick="answer(${i + 1})"><span>${i + 1}</span>${l}</button>`).join("")}
  </div>
  <p class="note" id="hint">両方の音を聴くと、ボタンが押せるようになります。</p>`;
  for (const s of [0, 1]) {
    const a = document.getElementById("a" + s);
    a.addEventListener("play", () => {
      plays[s]++;
      const o = document.getElementById("a" + (1 - s)); if (!o.paused) o.pause();   // 同時に鳴らさない
    });
    a.addEventListener("ended", () => { played[s] = true; check(); });
  }
}

function check() {
  if (played[0] && played[1]) {
    document.querySelectorAll("button.r").forEach(b => b.disabled = false);
    document.getElementById("hint").textContent = "";
  }
}

async function answer(v) {
  document.querySelectorAll("button.r").forEach(b => b.disabled = true);
  const body = {id, q: st.done, answer: v, seconds: (Date.now() - t0) / 1000, plays};
  const r = await fetch("/answer", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (!r.ok) { alert("保存できませんでした。実験者に知らせてください。"); return; }
  st = await r.json(); render();
}

(async () => {
  if (!id) { app.innerHTML = "<p>URL の最後に ?id=A のように番号を付けて開いてください。</p>"; return; }
  const r = await fetch("/state?id=" + encodeURIComponent(id));
  if (!r.ok) { app.innerHTML = "<p>番号が見つかりません。実験者に知らせてください。</p>"; return; }
  st = await r.json();
  if (st.done === 0) intro(); else render();
})();
</script></body></html>
"""


def answers_path(lid: str) -> Path:
    return OUT / f"answers_{lid}.jsonl"


def read_answers(lid: str) -> list:
    p = answers_path(lid)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def serve(port: int) -> None:
    plans = {}
    for lid in LISTENERS:
        p = OUT / f"plan_{lid}.json"
        if not p.exists():
            sys.exit(f"{p} がない。先に --make を実行する")
        plans[lid] = json.loads(p.read_text(encoding="utf-8"))
    plans["TRY"] = plans["A"]     # 試し用（A と同じ問。answers_TRY.jsonl に書き、集計には入らない）

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _state(self, lid):
            return {"total": len(plans[lid]["questions"]), "done": len(read_answers(lid))}

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/":
                b = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            elif u.path == "/state" and q.get("id") in plans:
                self._json(self._state(q["id"]))
            elif u.path == "/audio" and q.get("id") in plans:
                try:
                    wav = Path(plans[q["id"]]["questions"][int(q["q"])]["wav"][int(q["s"])])
                except (KeyError, IndexError, ValueError):
                    return self._json({"error": "bad request"}, 404)
                b = wav.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if urlparse(self.path).path != "/answer":
                return self._json({"error": "not found"}, 404)
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            lid = d.get("id")
            if lid not in plans or d.get("answer") not in (1, 2, 3, 4, 5):
                return self._json({"error": "bad request"}, 400)
            done = len(read_answers(lid))
            if d.get("q") != done:                     # 二重送信・古い画面からの送信は数えない
                return self._json(self._state(lid))
            rec = {"q": done, "answer": d["answer"], "seconds": d.get("seconds"), "plays": d.get("plays"),
                   "time": datetime.now().isoformat(timespec="seconds")}
            with answers_path(lid).open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._json(self._state(lid))

    print("聴き比べの画面：" + "、".join(f"http://localhost:{port}/?id={l}" for l in LISTENERS)
          + f"（試しは ?id=TRY）", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()


# ---------------------------------------------------------------- 集計
def _boot_ci(groups: list, n: int = N_BOOT, level: float = CI, seed: int = 0):
    """groups：聴く人ごとの値の並び（c* 単位）。聴く人ごとに復元抽出し、全体の平均の区間を返す。"""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        vals = [v for g in groups for v in (rng.choice(g) for _ in g)]
        out.append(sum(vals) / len(vals))
    out.sort()
    a = (1 - level) / 2
    return out[int(a * n)], out[int((1 - a) * n) - 1]


def summary() -> None:
    seq = json.loads((OUT / "sequences.json").read_text(encoding="utf-8"))
    L = [f"# 注入帯の漂流確認：聴取の結果（{datetime.now().strftime('%Y-%m-%d %H:%M')}）", "",
         "作成：`python scripts/listen_band_drift.py --summary`。規則：スクリプト冒頭と local/注入帯_漂流確認_規則案.md。",
         "評定：ジャンルとしての違い。1 違わない（同じジャンル）〜5 まったく違う（別の種類の曲）。大きいほど違う。", "",
         "## 聴く人", "", "| 聴く人 | 回答 | 確認の 2 問 | 使うか | 1 問の時間（中央値） |", "|---|---:|---|---|---:|"]
    d_groups, d4_groups, by_type = [], [], {t: [] for t in TYPES}
    per_listener = []
    for lid in LISTENERS:
        plan = json.loads((OUT / f"plan_{lid}.json").read_text(encoding="utf-8"))["questions"]
        ans = read_answers(lid)
        catch = [a["answer"] for a in ans if plan[a["q"]]["type"] == "確認"]
        use = len(ans) == len(plan) and all(c <= 2 for c in catch)
        secs = sorted(a["seconds"] for a in ans if a.get("seconds") is not None)
        med = secs[len(secs) // 2] if secs else float("nan")
        L.append(f"| {lid} | {len(ans)}/{len(plan)} | {'・'.join(map(str, catch)) or '—'} "
                 f"| {'使う' if use else '使わない'} | {med:.0f} 秒 |")
        if not use:
            continue
        rating = {}
        for a in ans:
            p = plan[a["q"]]
            rating[(p["ref"], p["type"])] = a["answer"]
            by_type[p["type"]].append(a["answer"])
        refs = sorted({p["ref"] for p in plan if p["type"] in ("下端あり", "下端なし")})
        d = [rating[(r, "下端なし")] - rating[(r, "下端あり")] for r in refs]
        d4 = [int(rating[(r, "下端なし")] >= 4) - int(rating[(r, "下端あり")] >= 4) for r in refs]
        d_groups.append(d)
        d4_groups.append(d4)
        per_listener.append((lid, {t: [rating[(r, t)] for r in refs] for t in ("下端あり", "下端なし")}, d))
    L += ["", "## 種類ごと（記述。判定には使わない）", "", "| 種類 | 対の数 | 平均 | 4 以上の割合 | 評定 1〜5 の数 |",
          "|---|---:|---:|---:|---|"]
    for t in TYPES:
        r = by_type[t]
        if r:
            L.append(f"| {t} | {len(r)} | {sum(r) / len(r):.2f} | {sum(v >= 4 for v in r) / len(r):.2f} "
                     f"| {'・'.join(str(r.count(v)) for v in range(1, 6))} |")
        else:
            L.append(f"| {t} | 0 | | | |")
    L += ["", "聴く人ごと：" + "、".join(
        f"{lid}（下端あり {sum(v['下端あり']) / len(v['下端あり']):.2f}、下端なし {sum(v['下端なし']) / len(v['下端なし']):.2f}、"
        f"d の平均 {sum(d) / len(d):+.2f}）" for lid, v, d in per_listener) if per_listener else "聴く人ごと：なし"]
    if d_groups:
        D = sum(sum(g) for g in d_groups) / sum(len(g) for g in d_groups)
        D4 = sum(sum(g) for g in d4_groups) / sum(len(g) for g in d4_groups)
        lo, hi = _boot_ci(d_groups)
        lo4, hi4 = _boot_ci(d4_groups)
        restore = lo > 0 or lo4 > 0
        L += ["", "## 規則を当てた結果", "",
              f"- 主：D（下端なし − 下端あり の評定の差の平均）＝ **{D:+.2f}**、{int(CI * 100)}% 区間 {lo:+.2f}〜{hi:+.2f}"
              f"（c* {sum(len(g) for g in d_groups)} 本）",
              f"- 副：D4（4 以上を付けた割合の差）＝ **{D4:+.2f}**、{int(CI * 100)}% 区間 {lo4:+.2f}〜{hi4:+.2f}", "",
              "**" + ("下端 0.39 を戻し、帯を [0.39, 0.7] にする（区間がまるごと 0 より上）" if restore else
                      "帯は [−1, 0.7] のまま（どちらの区間も 0 を含むか、0 より下）") + "**", "",
              "「漂流しない」とは書かない。検出できる大きさ（およそ 0.5 段階）と、選び方が無作為であることを限界に書く。"]
    else:
        L += ["", "## 規則を当てた結果", "", "使える回答がないので決められない"]
    # 記述：各世代の cos(選んだ c, c*) の平均
    L += ["", "## 列の様子（記述。判定には使わない）", "",
          f"各世代で選んだ c と出発点 c* の cos（テキスト埋め込み。{len(seq['refs'])} 本の平均）：", "",
          "| 帯 | " + " | ".join(f"世代 {g}" for g in range(N_GEN + 1)) + " |", "|---|" + "---:|" * (N_GEN + 1)]
    for b in BANDS:
        means = [np.mean([rec["sequences"][b]["steps"][g]["cos_to_start"] for rec in seq["refs"]])
                 for g in range(N_GEN + 1)]
        L.append(f"| {b} | " + " | ".join(f"{m:.3f}" for m in means) + " |")
    for b in BANDS:
        ops, dc = {}, []
        for rec in seq["refs"]:
            for st in rec["sequences"][b]["steps"][1:]:
                ops[st["operation"]] = ops.get(st["operation"], 0) + 1
                if "direction_cos_to_anchor" in st:
                    dc.append(st["direction_cos_to_anchor"])
        L.append(f"\n{b}：選んだ子の作り方 " + "、".join(f"{k} {v}" for k, v in sorted(ops.items()))
                 + (f"。引いた説明文の cos(d, c*) 中央値 {np.median(dc):.2f}（最小 {min(dc):.2f}、0 未満 {sum(v < 0 for v in dc)} 本）"
                    if dc else ""))
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"書き出した：{REPORT}")


def main() -> int:
    global OUT, REPORT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make", action="store_true", help="列・音・問題を作る（GPU）")
    ap.add_argument("--zip", type=Path, default=None, help="実験者用に、名前付きの音をこの zip にまとめる")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--n_ref", type=int, default=N_PER_LISTENER * len(LISTENERS), help="試運転用（本番は 60）")
    ap.add_argument("--out", type=Path, default=OUT, help="試運転用の出力先")
    args = ap.parse_args()
    if args.out != OUT:              # 試運転：結果の表も出力先に書く（local/ の結果を上書きしない）
        REPORT = args.out / "注入帯_漂流確認.md"
    OUT = args.out
    if args.make:
        make_sequences(args.n_ref)
    if args.zip:
        make_zip(args.zip)
    if args.summary:
        summary()
    if args.serve:
        serve(args.port)
    if not (args.make or args.zip or args.serve or args.summary):
        ap.error("--make・--zip・--serve・--summary のどれかを指定する")
    return 0


if __name__ == "__main__":
    sys.exit(main())
