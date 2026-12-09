#!/usr/bin/env python3
"""最初の音と最終音の聴き比べの答えを、試行ごとに1行で出す（インタビュー F の準備用。2026-11-28）。

アンケートには「A を選んだ」としか残らず、A・B のどちらが最初の音かは ab_pair に伏せてある。
その2つを突き合わせて、「最初の音／最終音のどちらを選んだか」と、それぞれの近さ（R2・R3）を出す。
読むだけで、データは変えない。出力には P・N の名前が出るので、参加者に見せない。

使い方:
  python scripts/show_ab_answers.py PILOT01                      # output/iec_pilot/PILOT01
  python scripts/show_ab_answers.py SELF_20261127 --root output/iec_self_trial
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("participant_id")
    ap.add_argument("--root", type=Path, default=Path("output/iec_pilot"))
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
        a = j.get("answers", {})
        fi = (j.get("ab_pair") or {}).get("first_is")
        r1 = a.get("R1")
        if j.get("ab_skipped_reason"):
            ab = f"聴き比べなし（{j['ab_skipped_reason']}）"
        elif r1 and fi:
            pick = "最初の音" if r1 == fi else "最終音"
            first, final = (a.get("R2"), a.get("R3")) if fi == "A" else (a.get("R3"), a.get("R2"))
            mark = "　← F で聞く" if pick == "最初の音" else ""
            ab = f"{pick}を選んだ　近さ 最初={first} 最終={final}{mark}"
        else:
            ab = "―（答えがない）"
        print(f"試行{k} 方法{j.get('position')}（{j.get('condition')}）{j.get('task_keyword')}："
              f"Q1={a.get('Q1')}　{ab}")
        shown += 1
    if not shown:
        print(f"（試行の後のアンケートがまだありません：{d}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
