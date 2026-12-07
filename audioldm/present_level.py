"""提示する音の大きさの上限（2026-11-27、study_v10・survey_v3）。

参加者を大きな音で不快にさせないため、提示用の音（*_present.wav）に2つの上限をかける。
どちらも下げるだけで、上げはしない。分析に使う全長の音（*.wav）は変えない。

  - RMS の上限 −12 dBFS：低い音が多い音（ヘッドホンで圧が強い）を抑える
  - 聞こえの大きさ（A 特性で重みを付けた RMS）の上限 −16 dB：耳に大きく聞こえる音を抑える

これまでの提示音 1,772 本では、RMS は中央値 −18.9・最大 −9.2 で、上限に当たるのは約1.5%（下げ幅は最大約3dB）。
A 特性は中央値 −25.6・上位1% −17.3 で、−16 を超えるのは2本だけ（チップチューンの −12.9 と −15.5。下げ幅は最大約3dB）。

音量合わせの音（audioldm/volume_check.wav、scripts/make_volume_check.py）は A 特性 −16 ちょうどにそろえる。
本番で、それより大きく聞こえる音は出ない。

下限（2026-12-05、study_v12）：パイロット 1 人目で、極端に小さい音に参加者が戸惑った（提示音 192 本中 10 本が
A 特性 −40 dB 未満、T の 1 回では 6 個中 4 個が −61〜−67 dB）。そこで、A 特性 −40 dB に満たない提示用の音を
−40 dB まで上げる（fit_level）。これまでの提示音 936 本では、−40 未満は 3.3%（31 本）。上げるときは、
ピークが −1 dBFS を超えない範囲にとどめ、上の 2 つの上限も超えない。下げる処理（上限）は前と同じ。

numpy だけを使う（アンケートや scripts から、torch を読まずに使えるように）。
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

PRESENT_RMS_CAP_DBFS = -12.0
PRESENT_A_CAP_DB = -16.0
PRESENT_A_FLOOR_DB = -40.0     # 下限（2026-12-05）
PRESENT_PEAK_MAX_DBFS = -1.0   # 下限まで上げるときに、ピークがこれを超えないようにする


def rms_db(x: np.ndarray) -> float:
    """RMS（dBFS）。"""
    if len(x) == 0:
        return -np.inf
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20.0 * np.log10(r) if r > 0 else -np.inf


def a_weight_db(x: np.ndarray, sr: int = 16000) -> float:
    """A 特性で重みを付けた RMS（dB。1 kHz の正弦波なら RMS と同じ値）。"""
    if len(x) == 0:
        return -np.inf
    spec = np.fft.rfft(np.asarray(x, dtype=np.float64))
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    f2 = f ** 2
    ra = (12194.0 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
                                    * (f2 + 12194.0 ** 2))
    f2k = 1000.0 ** 2
    ra1k = (12194.0 ** 2 * f2k ** 2) / ((f2k + 20.6 ** 2) * np.sqrt((f2k + 107.7 ** 2) * (f2k + 737.9 ** 2))
                                       * (f2k + 12194.0 ** 2))
    y = np.fft.irfft(spec * (ra / ra1k), n=len(x))
    r = float(np.sqrt(np.mean(y ** 2)))
    return 20.0 * np.log10(r) if r > 0 else -np.inf


def cap_level(audio: np.ndarray, sr: int = 16000,
              rms_cap_dbfs: Optional[float] = PRESENT_RMS_CAP_DBFS,
              a_cap_db: Optional[float] = PRESENT_A_CAP_DB) -> Tuple[np.ndarray, float]:
    """RMS・A 特性のどちらかが上限を超えていれば、両方が上限以下になるまで下げる。

    戻り値は (音, 下げた量 dB（0 以下）)。上限より小さい音は、そのまま返す。
    """
    gain = 0.0
    if rms_cap_dbfs is not None:
        gain = min(gain, rms_cap_dbfs - rms_db(audio))
    if a_cap_db is not None:
        gain = min(gain, a_cap_db - a_weight_db(audio, sr))
    if not np.isfinite(gain) or gain >= 0.0:
        return audio, 0.0
    out = np.asarray(audio) * (10.0 ** (gain / 20.0))
    return out.astype(np.asarray(audio).dtype, copy=False), float(gain)


def peak_db(x: np.ndarray) -> float:
    """ピーク（dBFS）。"""
    m = float(np.max(np.abs(x))) if len(x) else 0.0
    return 20.0 * np.log10(m) if m > 0 else -np.inf


def fit_level(audio: np.ndarray, sr: int = 16000,
              rms_cap_dbfs: Optional[float] = PRESENT_RMS_CAP_DBFS,
              a_cap_db: Optional[float] = PRESENT_A_CAP_DB,
              a_floor_db: Optional[float] = PRESENT_A_FLOOR_DB,
              peak_max_dbfs: float = PRESENT_PEAK_MAX_DBFS) -> Tuple[np.ndarray, float]:
    """提示用の音を、上限と下限の間に収める（2026-12-05）。

    上限を超える音は cap_level と同じに下げる。A 特性が下限に満たない音は、下限まで上げる。
    ただし上げる量は、ピークが peak_max_dbfs を超えない量、RMS・A 特性の上限を超えない量にとどめる。
    無音（A 特性が求まらない音）はそのまま返す。戻り値は (音, かけた量 dB。下げたら負、上げたら正)。
    """
    out, gain = cap_level(audio, sr, rms_cap_dbfs, a_cap_db)
    if gain < 0.0 or a_floor_db is None:
        return out, gain
    a = a_weight_db(audio, sr)
    if not np.isfinite(a) or a >= a_floor_db:
        return audio, 0.0
    up = a_floor_db - a
    up = min(up, peak_max_dbfs - peak_db(audio))
    if rms_cap_dbfs is not None:
        up = min(up, rms_cap_dbfs - rms_db(audio))
    if a_cap_db is not None:
        up = min(up, a_cap_db - a)
    if not np.isfinite(up) or up <= 0.0:
        return audio, 0.0
    out = np.asarray(audio) * (10.0 ** (up / 20.0))
    return out.astype(np.asarray(audio).dtype, copy=False), float(up)
