#!/usr/bin/env python3
"""最初の音と最終音の答えを、試行ごとに1行で出す（インタビュー F の準備用。2026-11-28、survey_v9 で 2026-12-15 に直した）。

survey_v9（本実験）：1 ページ目の Q1・Q2（最終音の近さ・好み）と、2 ページ目の R_first・R_first_pref
（最初の音の近さ・好み）を並べ、伸び（Q1 − R_first）を出す。伸びが 0 以下の試行に「← F で聞く」を付ける。
最終音が最初の音そのもの（2 ページ目なし）は、そのことを出す。
survey_v8 まで（パイロット）：A・B の R2・R3 と ab_pair の first_is を突き合わせて、最初の音と最終音の近さを出す。
読むだけで、データは変えない。出力には P・N の名前が出るので、参加者に見せない。

使い方:
  python scripts/show_ab_answers.py P01                          # output/iec_user_study/P01
  python scripts/show_ab_answers.py PILOT01 --root output/iec_pilot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def line_v9(j: dict) -> str:
    a = j.get("answers", {})
    q1, q2 = a.get("Q1"), a.get("Q2")
    if j.get("final_is_first"):
        return f"Q1={q1} Q2={q2}　最終音＝最初の音（2 ページ目なし）"
    if not j.get("first_pair"):
        return f"Q1={q1} Q2={q2}　2 ページ目なし（{j.get('first_skipped_reason') or '理由の記録なし'}）"
    rf, rp = a.get("R_first"), a.get("R_first_pref")
    if not isinstance(q1, int) or not isinstance(rf, int):
        return f"Q1={q1} Q2={q2}　最初の音 近さ={rf} 好み={rp}"
    gain = q1 - rf
    gp = f"{q2 - rp:+d}" if isinstance(q2, int) and isinstance(rp, int) else "―"
    mark = "　← F で聞く" if gain <= 0 else ""
    return (f"近さ 最初={rf}→最終={q1}（伸び {gain:+d}）　好み 最初={rp}→最終={q2}（{gp}）{mark}")


def line_v8(j: dict) -> str:
    a = j.get("answers", {})
    fi = (j.get("ab_pair") or {}).get("first_is")
    if j.get("ab_skipped_reason"):
        return f"Q1={a.get('Q1')}　聴き比べなし（{j['ab_skipped_reason']}）"
    if fi and a.get("R2") is not None:
        first, final = (a.get("R2"), a.get("R3")) if fi == "A" else (a.get("R3"), a.get("R2"))
        return f"Q1={a.get('Q1')}　近さ 最初={first} 最終={final}"
    return f"Q1={a.get('Q1')}　―（答えがない）"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("participant_id")
    ap.add_argument("--root", type=Path, default=Path("output/iec_user_study"))
    args = ap.parse_args()

    d = args.root / args.participant_id / "survey"
    if not d.is_dir():
        print(f"❌ アンケートのフォルダがありません：{d}")
        return 1
    shown = 0
    for k in range(1, 7):
        f = d / f"trial{k}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        v9 = "first_pair" in j or "final_is_first" in j
        body = line_v9(j) if v9 else line_v8(j)
        print(f"試行{k} 方法{j.get('position')}（{j.get('condition')}）{j.get('task_keyword')}：{body}")
        shown += 1
    if not shown:
        print(f"（試行の後のアンケートがまだありません：{d}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
