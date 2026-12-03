#!/usr/bin/env python3
"""説明文プールの新旧の差分を、目で確かめるための表に書き出す（2026-12-02）。

プールを作り直したら、増えた説明文と減った説明文を**すべて**人が読み、判定が意図どおりかを確かめる
（docs/caption_pool_procedure.md の手順 4）。この表はそのためのもので、1 本ごとに確かめ欄を付ける。
判定が拾えていない可能性のある語（ハミング・口笛・観客・効果音など）を含む説明文には印を付ける。

使い方:
  # 作り直す前のプールが git の HEAD にあるとき（作り直してまだコミットしていない）
  python scripts/diff_caption_pool.py

  # 作り直す前のプールを別の版・別のファイルから取るとき
  python scripts/diff_caption_pool.py --old-rev HEAD~1
  python scripts/diff_caption_pool.py --old local/pool_backup/20261202/semantic_pool_captions.json

  書き出し先は既定で local/説明文プール_差分.md（git の外）。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POOL_REL = "scripts/outputs/semantic_pool/semantic_pool_captions.json"
OUT_DEFAULT = ROOT / "local" / "説明文プール_差分.md"

# 歌声の判定（build_semantic_pool.VOCAL_RE）でも CAPTION_BLOCK でも落とさないが、
# 声・音楽でない音が主役の説明文に出やすい語。印を付けて、読むときに特に気を付ける
WATCH = {
    "ハミング": r"\bhumm",
    "口笛": r"\bwhistl",
    "観客・歓声": r"\bcrowd|\bcheer|\baudience|\bclapping",
    "うなり声・叫び": r"\bgrunt|\bholler|\bmoan|\bwhoop",
    "息・ささやき": r"\bbreath|\bwhisper",
    "効果音らしい書き方": r"\bsound of\b|\bsounds of\b|\bsfx\b",
    "環境音": r"\bwater\b|\bbirds?\b|\bwind\b|\brain\b|\bcars?\b|\btraffic\b|\bdoor",
    "話し声らしい語": r"\bsays\b|\bsaid\b|\bconversation|\bdialogue|\bannounc",
    "スキャット・ボーカル風": r"\bscat\b|\bvocali[sz]|\bla la\b",
}


def load_terms_from_file(path: Path) -> list[str]:
    return json.load(open(path, encoding="utf-8"))["terms"]


def load_terms_from_rev(rev: str) -> list[str]:
    out = subprocess.check_output(["git", "show", f"{rev}:{POOL_REL}"], cwd=ROOT)
    return json.loads(out)["terms"]


def marks(caption: str) -> str:
    c = caption.lower()
    return "・".join(k for k, pat in WATCH.items() if re.search(pat, c))


def section(title: str, caps: list[str], note: str) -> list[str]:
    L = [f"## {title}（{len(caps)} 本）", "", note, "",
         "| # | 確認 | 印 | 説明文 |", "|---:|:---:|---|---|"]
    for i, c in enumerate(caps, 1):
        L.append(f"| {i} | ☐ | {marks(c)} | {c.replace('|', '／')} |")
    L.append("")
    return L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--old", type=Path, help="作り直す前のプール（JSON）")
    g.add_argument("--old-rev", default="HEAD", help="作り直す前のプールを取る git の版（既定 HEAD）")
    ap.add_argument("--new", type=Path, default=ROOT / POOL_REL, help="作り直した後のプール（既定：今のファイル）")
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()

    old = load_terms_from_file(args.old) if args.old else load_terms_from_rev(args.old_rev)
    old_src = str(args.old) if args.old else f"git {args.old_rev}:{POOL_REL}"
    new = load_terms_from_file(args.new)
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    print(f"旧 {len(old):,} 本（{old_src}）→ 新 {len(new):,} 本：増えた {len(added)} 本、減った {len(removed)} 本")
    if not added and not removed:
        print("差分なし（作り直す前の版を --old か --old-rev で指定したか確かめる）")
        return 1

    n_mark = sum(1 for c in added if marks(c))
    L = [f"# 説明文プールの差分（{date.today().isoformat()}）", "",
         f"- 旧：{old_src}（{len(old):,} 本）",
         f"- 新：{args.new}（{len(new):,} 本）",
         f"- 増えた {len(added)} 本（うち印あり {n_mark} 本）、減った {len(removed)} 本",
         "",
         "作成：`python scripts/diff_caption_pool.py`。確かめ方は docs/caption_pool_procedure.md の手順 4 による。",
         "1 本ずつ読み、判定が意図どおりなら確認欄を ☑ にする。意図と違うものは番号を控え、判定を直してから作り直す。",
         "",
         "印の意味：歌声の判定でも除外リストでも落とさないが、声や音楽でない音が主役の説明文に出やすい語を含む。"
         "印があっても、楽器の音として書かれていれば残してよい（例：「whistle」が楽器のホイッスルを指す場合）。",
         ""]
    L += section("増えた説明文", added,
                 "残してよい条件：楽器の演奏が主役で、歌声・話し声・効果音が主役でないこと。")
    L += section("減った説明文", removed,
                 "落としてよい条件：歌声・話し声（ナレーション、レッスンの説明など）・効果音のどれかが鳴っていると読めること。"
                 "たとえ（「like a chant」など）で落ちたものは誤りとして控える。")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"書き出した：{args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
