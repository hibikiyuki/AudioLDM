#!/usr/bin/env python3
"""音量合わせの音を作る（2026-11-27、study_v10・survey_v3）。

参加者を大きな音で不快にさせないため、実験の最初（事前アンケートの画面）で、
「本番でいちばん大きく聞こえうる大きさ」の音を鳴らし、それが不快でない音量に合わせてもらう。

決め方：
  - 大きさ：提示用の音の上限（audioldm/present_level.py）ちょうど。聞こえの大きさ（A 特性）を
    PRESENT_A_CAP_DB（−16 dB）にそろえる。本番の音はどれも、この上限を超えないように下げてある
    （RMS も PRESENT_RMS_CAP_DBFS 以下であることを確かめる）
  - 中身：実験者が聴いて選んだ、まともに聞こえる音（2026-11-27、候補10本から「候補06」）。
    はじめは「これまででいちばん大きく聞こえた音」をそのまま使ったが、チップチューンの外れ値で、
    「こんな音ばかり聴かされるのか」と思わせかねなかった。大きさは上限で決まるので、中身は選んでよい
  - 割れないこと：そろえた後のピークが −1 dBFS 以下でなければ止める

使い方:
  python scripts/make_volume_check.py                 # 既定の音（候補06の元）で作る
  python scripts/make_volume_check.py --source <*_present.wav>
  python scripts/make_volume_check.py --list 10       # 上限ちょうどに割れずに届く音を、元の大きい順に挙げる
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
OUT_WAV = ROOT / "audioldm" / "volume_check.wav"
OUT_JSON = ROOT / "audioldm" / "volume_check.json"
# 2026-11-27 に実験者が聴いて選んだ（local/音量合わせ_候補/ の候補06。エレキギターの元気な演奏）
DEFAULT_SOURCE = "output/e2e_study_ui/UICHECK2/P/session_20261116_053115/seed_selection_gen000_ind05_present.wav"
PEAK_LIMIT_DBFS = -1.0


def load_level():
    """audioldm/present_level.py だけを読む（audioldm パッケージ全体は torch まで読むので避ける）。"""
    spec = importlib.util.spec_from_file_location("present_level", ROOT / "audioldm" / "present_level.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_mono(p) -> tuple[np.ndarray, int]:
    x, sr = sf.read(p, dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def peak_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.abs(x).max() + 1e-12))


def list_candidates(lv, n: int) -> int:
    rows = []
    for p in sorted(glob.glob(str(ROOT / "output" / "**" / "*_present.wav"), recursive=True)):
        try:
            x, sr = read_mono(p)
        except Exception:
            continue
        if len(x) < sr:
            continue
        a = lv.a_weight_db(x, sr)
        g = lv.PRESENT_A_CAP_DB - a
        if g < 0 or peak_db(x) + g > PEAK_LIMIT_DBFS or lv.rms_db(x) + g > lv.PRESENT_RMS_CAP_DBFS:
            continue
        rows.append((a, g, peak_db(x) + g, p))
    rows.sort(reverse=True)
    print(f"A 特性 {lv.PRESENT_A_CAP_DB} に割れずに届く音：{len(rows)} 本（元の大きい順）")
    for a, g, pk, p in rows[:n]:
        print(f"  元の A {a:6.1f}  上げる {g:4.1f} dB  ピーク {pk:5.1f} dBFS  {Path(p).relative_to(ROOT)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default=DEFAULT_SOURCE, help="元にする提示用の音（リポジトリからの相対パスでも可）")
    ap.add_argument("--list", type=int, default=0, help="候補を挙げるだけ（数）")
    args = ap.parse_args()
    lv = load_level()
    if args.list:
        return list_candidates(lv, args.list)

    src = Path(args.source)
    src = src if src.is_absolute() else ROOT / src
    x, sr = read_mono(src)
    a0, r0 = lv.a_weight_db(x, sr), lv.rms_db(x)
    gain = lv.PRESENT_A_CAP_DB - a0
    y = (x * 10 ** (gain / 20)).astype(np.float32)
    a, r, pk = lv.a_weight_db(y, sr), lv.rms_db(y), peak_db(y)
    if pk > PEAK_LIMIT_DBFS:
        print(f"❌ そろえると割れる（ピーク {pk:.1f} dBFS）。別の音を選んでください（--list）")
        return 1
    if r > lv.PRESENT_RMS_CAP_DBFS + 0.01:
        print(f"❌ RMS が上限を超える（{r:.1f} dBFS）。本番の音はこの大きさにならないので、合わせる音に向かない")
        return 1
    sf.write(OUT_WAV, y, sr)
    OUT_JSON.write_text(json.dumps({
        "made": "scripts/make_volume_check.py",
        "source": str(src.relative_to(ROOT)),
        "chosen_by": "実験者が候補10本を聴いて選んだ（2026-11-27、候補06）",
        "a_cap_db": lv.PRESENT_A_CAP_DB,
        "rms_cap_dbfs": lv.PRESENT_RMS_CAP_DBFS,
        "a_weighted_db": round(a, 2),
        "rms_dbfs": round(r, 2),
        "peak_dbfs": round(pk, 2),
        "gain_db": round(gain, 2),
        "source_a_weighted_db": round(a0, 2),
        "source_rms_dbfs": round(r0, 2),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"書き出した：{OUT_WAV.relative_to(ROOT)}（A {a:.1f} dB、RMS {r:.1f} dBFS、ピーク {pk:.1f} dBFS、"
          f"元から {gain:+.1f} dB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
