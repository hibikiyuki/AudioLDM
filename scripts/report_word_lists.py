#!/usr/bin/env python3
"""言葉のヒントの対応表と、除外リストの確認表を書き出す（人が目で確かめるため。2026-11-26）。

書き出すもの（local/ の下。git に入らない）:
  local/言葉のヒント_対応表.md   分類・まとめ方・訳語・曲の数（scripts/build_text_hints.py の中身）
  local/除外リスト_確認表.md     説明文プール（P・N）と語の除外リストが、実際に何を落としたか

部分一致の除外は、別の単語の一部に当たることがある（例："intro" が "introspective" に当たる）。
そういう当たり方には ⚠ を付ける（前後が英字のとき）。

使い方:  python scripts/report_word_lists.py
"""
from __future__ import annotations

import ast
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_text_hints as bth  # noqa: E402
from build_semantic_pool import (BLOCK_EXACT, BLOCK_SUBSTRINGS, CAPTION_BLOCK,  # noqa: E402
                                 VOCAL_WORDS, caption_has_vocals)

OUT_HINTS = ROOT / "local" / "言葉のヒント_対応表.md"
OUT_EXCL = ROOT / "local" / "除外リスト_確認表.md"
N_EX = 3


def norm(s: str) -> str:
    return " ".join(s.split())


# 語尾の変化（複数形・ing 形など）は同じ語として扱い、⚠ にしない
INFLECTIONS = ("s", "es", "ed", "ing", "ings", "ish", "er", "ers", "ist", "ists", "isation", "ization")


def in_word(text: str, word: str) -> bool:
    """word が text の中で、別の単語の一部として当たっている箇所があるか。
    前が英字（例：rhythmic の "mic"）か、後ろに語尾の変化ではない英字が続く（例：rapid の "rap"）とき。"""
    w = word.strip()
    for m in re.finditer(re.escape(w), text):
        a, b = m.start(), m.end()
        if a > 0 and text[a - 1].isalpha():
            return True
        rest = re.match(r"[a-z]*", text[b:]).group(0)
        if rest and rest not in INFLECTIONS:
            return True
    return False


def snippet(text: str, word: str, width: int = 70) -> str:
    i = text.lower().find(word.lower())
    if i < 0:
        return text[:width * 2]
    a, b = max(0, i - width), min(len(text), i + len(word) + width)
    s = text[a:i] + "**" + text[i:i + len(word)] + "**" + text[i + len(word):b]
    return ("…" if a > 0 else "") + s.replace("|", "／") + ("…" if b < len(text) else "")


# ----------------------------------------------------------------------
def report_hints() -> str:
    sets = bth.tag_sets()
    data, _uncls, excluded, _p = bth.build(sets)
    freq = Counter(t for s in sets for t in s)
    shown = {(c["id"], d["ja"]) for c in data["categories"] for d in c["items"]}
    alias = {t for _cat, (_l, items) in bth.HINTS.items() for _ja, _en, tags in items for t in tags}
    L = []
    L.append("# 言葉のヒント 対応表（T の画面）")
    L.append("")
    L.append(f"`python scripts/report_word_lists.py` で書き出したもの。中身は `scripts/build_text_hints.py` の `HINTS`・`EXCLUDE`。")
    L.append(f"元は MusicCaps のタグ（説明文プールに入っている {len(sets):,} 曲）。曲の数は「そのタグ（まとめた語ならどれか）が付いた曲の数」。")
    L.append("")
    L.append("## 確かめてほしいこと")
    L.append("")
    L.append("- **分類**：その語がその欄でよいか。欄を移すと、境目の語（12位前後）が入れ替わることがある")
    L.append("- **まとめ方**：「数えたタグ」が、本当に同じものを指しているか。まとめると数が増え、順位が上がる")
    L.append("- **訳語**：日本語が自然か。画面に出る語（○）は、本番と同じ翻訳で英語のタグに戻ることを 2026-11-25・26 に確かめた。"
             "出ない語は確かめていない（分類を変えて新しく出る語は、確かめ直す）")
    L.append("- **お題の語**（元気・しっとり・癒やし）は訳語に使わない決まり")
    L.append("")
    L.append("私（Claude）が判断に迷ったところ：")
    L.append("")
    L.append("- 「グルーヴ感のある」(groovy) を雰囲気に入れた。リズムの性質なので「音の感じ」に入れる考え方もある"
             "（移すと、雰囲気の13位「くつろげる」が繰り上がる）")
    L.append("- 「DJ ミックス」をジャンル、「ジャムセッション」を音の感じに入れた。どちらも演奏の形式で、きれいに収まる欄がない")
    L.append("- 「映画音楽」（ジャンル）と「映画のような」（雰囲気）を別の欄にした")
    L.append("- 「ギターソロ」「ギターの伴奏」は、エレキかアコースティックか書かれていないので、別の語「ギター」に数えた")
    L.append("- 楽器名を含むタグ（groovy bass line、piano accompaniment など）を、その楽器に数えた。ベースギターの数が増えている")
    L.append("- （2026-11-27 に解決）「歌なし」（instrumental など）は外した。説明文プールは歌声のある曲を除いてあるので、"
             "ほぼ全部の曲が当てはまり、手がかりにならない。代わりに「シンプル」が音の感じの12位に入った")
    L.append("- 「感情がこもった」(emotional) は、明るい・切ないのどちらにも使われる語")
    L.append("")
    for cat in bth.CATEGORY_ORDER:
        lab, items = bth.HINTS[cat]
        rows = []
        for ja, en, tags in items:
            n = sum(1 for s in sets if s & set(tags))
            rows.append((n, ja, en, tags))
        rows.sort(key=lambda r: -r[0])
        k = len(rows) if cat == "tempo" else bth.TOP_K
        L.append(f"## {lab}（上位 {k} 語が画面に出る）")
        L.append("")
        L.append("| 順位 | 画面 | 日本語（入力欄に入る） | 英語（下に小さく） | 曲の数 | 数えたタグ（タグごとの曲の数） |")
        L.append("|---:|:---:|---|---|---:|---|")
        for i, (n, ja, en, tags) in enumerate(rows, 1):
            mark = "○" if (cat, ja) in shown else ""
            tg = "、".join(f"{t}({freq.get(t, 0)})" for t in tags)
            L.append(f"| {i} | {mark} | {ja} | {en} | {n} | {tg} |")
        L.append("")
    L.append(f"## 除いたタグ（{bth.AUDIT_MIN} 曲以上のもの）")
    L.append("")
    L.append("| タグ | 曲の数 | 理由 |")
    L.append("|---|---:|---|")
    for t, n, why in excluded:
        L.append(f"| {t} | {n} | {why} |")
    L.append("")
    small = [(t, n) for t, n in freq.most_common() if t not in alias and not bth.blocked(t)]
    L.append(f"## どの語にも数えていないタグ（{bth.AUDIT_MIN} 曲未満。多い順に 60 個）")
    L.append("")
    L.append(f"全部で {len(small):,} 種類。{bth.AUDIT_MIN} 曲以上のタグは、必ずどれかの語に数えるか理由を付けて除いている"
             "（スクリプトが確かめる）。ここにあるのは、それより少ないもの。似た語がいくつも集まって1語になりそうなものがないか見る")
    L.append("")
    L.append("、".join(f"{t}({n})" for t, n in small[:60]))
    L.append("")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------
def report_exclusions() -> str:
    rows = list(csv.DictReader(open(bth.CSV_PATH, encoding="utf-8")))
    caps = [norm(r["caption"]) for r in rows]
    caps_nonempty = [c for c in caps if c]
    low = [c.lower() for c in caps_nonempty]
    pool = set(json.load(open(bth.POOL_PATH, encoding="utf-8"))["terms"])

    L = []
    L.append("# 除外リスト 確認表")
    L.append("")
    L.append("`python scripts/report_word_lists.py` で書き出したもの。リストの中身は `scripts/build_semantic_pool.py`（と `build_text_hints.py` の `EXCLUDE`）。")
    L.append("**⚠** は、その語が別の単語の一部として当たっている例があるもの（例：\"rap\" が \"rapid\" に、\"mic \" が \"rhythmic \" に）。"
             "複数形・ing 形などの語尾の変化は ⚠ にしない。意図しない除外の疑いがあるので、例を見て確かめる。")
    L.append("")
    L.append("どこで使っているか：")
    L.append("")
    L.append("| リスト | 使い道 | 実験への効き方 |")
    L.append("|---|---|---|")
    L.append("| `CAPTION_BLOCK` | 説明文プール（MusicCaps の説明文 → 1,555 文） | **P・N の候補の元**（出発点・変異・注入）。落とした文は P・N に出てこない |")
    L.append("| `VOCAL_WORDS`（と例外の言い方） | 同上。歌声のある説明文を落とす | 同上 |")
    L.append("| `BLOCK_SUBSTRINGS`・`BLOCK_EXACT` | 語のプール（以前の版の方向語）と、**T の言葉のヒント** | 今の P・N には効かない（P・N は説明文プールを使う：`run_self_trial.py` の `CAPTION_POOL`）。T のヒントに出る語に効く |")
    L.append("| `EXCLUDE`（build_text_hints.py） | T の言葉のヒントだけ | 2026-11-25 に足した |")
    L.append("")

    # ---- A. 説明文プール
    n_all = len(caps)
    blocked_idx = {i for i, c in enumerate(low) if any(b in c for b in CAPTION_BLOCK)}
    vocal_idx = {i for i, c in enumerate(caps_nonempty) if i not in blocked_idx and caption_has_vocals(c)}
    kept = [c for i, c in enumerate(caps_nonempty) if i not in blocked_idx and i not in vocal_idx]
    L.append("## A. 説明文プール（P・N の候補の元）")
    L.append("")
    L.append(f"MusicCaps の説明文 {n_all:,} 本（空 {n_all - len(caps_nonempty)} 本）→ "
             f"`CAPTION_BLOCK` で −{len(blocked_idx):,} → 歌声で −{len(vocal_idx):,} → "
             f"{len(kept):,} 本 → 同じ文を1つにして {len(set(kept)):,} 文（プールの実物は {len(pool):,} 文）")
    L.append("")
    L.append("判定：説明文を小文字にして、語が**どこかに含まれていれば**落とす（部分一致）。")
    L.append("")
    L.append("### A-1. `CAPTION_BLOCK`（録音の質・音楽でない音）")
    L.append("")
    L.append("「当たった」はその語を含む説明文の数。「この語だけ」は、ほかの語にも歌声にも当たらず、この語がなければ残っていた数。")
    L.append("")
    L.append("| 語 | 当たった | この語だけ | ⚠ | 例 |")
    L.append("|---|---:|---:|:---:|---|")
    for b in CAPTION_BLOCK:
        hit = [i for i, c in enumerate(low) if b in c]
        only = [i for i in hit if not any(o in low[i] for o in CAPTION_BLOCK if o != b)
                and not caption_has_vocals(caps_nonempty[i])]
        partial = [i for i in hit if in_word(low[i], b)]
        ex_idx = (partial[:1] + [i for i in hit if i not in partial][:N_EX - 1]) if partial else hit[:N_EX - 1]
        ex = "<br>".join(snippet(caps_nonempty[i], b) for i in ex_idx)
        L.append(f"| `{b}` | {len(hit)} | {len(only)} | {'⚠ ' + str(len(partial)) if partial else ''} | {ex} |")
    L.append("")
    L.append("### A-2. 歌声（`VOCAL_WORDS`）")
    L.append("")
    L.append("説明文に「no singer」「no vocal」「without vocals」があれば、歌声の語があっても残す（歌がないと書いてあるため）。")
    L.append("")
    exc = sum(1 for c in low if "no singer" in c or "no vocal" in c or "without vocals" in c)
    L.append(f"この例外で残した説明文：{exc} 本（`CAPTION_BLOCK` で落ちたものを含む）")
    L.append("")
    L.append("| 語 | 当たった | ⚠ | 例 |")
    L.append("|---|---:|:---:|---|")
    for w in VOCAL_WORDS:
        hit = [i for i, c in enumerate(low) if w in c and i not in blocked_idx]
        partial = [i for i in hit if in_word(low[i], w)]
        ex_idx = (partial[:1] + [i for i in hit if i not in partial][:N_EX - 1]) if partial else hit[:N_EX - 1]
        ex = "<br>".join(snippet(caps_nonempty[i], w.strip()) for i in ex_idx)
        L.append(f"| `{w}` | {len(hit)} | {'⚠ ' + str(len(partial)) if partial else ''} | {ex} |")
    L.append("")

    # ---- A-3. 歌声の判定で、歌のない曲まで落としている疑い（推定）
    neg = re.compile(r"(no|without( any)?|not any|devoid of|absence of|lacks?|free of)\s+(\w+\s+){0,2}"
                     r"(vocals?|voices?|singers?|singing|lyrics|vocalists?)")
    word = re.compile(r"\b(vocals?|vocalists?|vocali[sz]ations?|vocali[sz]ing|sings?|singers?|singing|rap|raps|"
                      r"rapping|rappers?|choirs?|voices?|lyrics)\b")
    removed = [caps_nonempty[i] for i in sorted(vocal_idx)]
    fp_part = [c for c in removed if not word.search(c.lower())]
    fp_neg = [c for c in removed if word.search(c.lower()) and not word.search(neg.sub(" ", c.lower()))]
    L.append("### A-3. 歌声の判定で、歌のない曲まで落としている疑い（推定）")
    L.append("")
    L.append(f"歌声で落とした {len(vocal_idx):,} 本を、語の単位と否定の言い方で見直した推定（正規表現による。1本ずつは確かめていない）。")
    L.append("")
    L.append(f"- **単語の一部に当たっただけ**：{len(fp_part)} 本。ほとんどが \" rap\" が \"rapid\"・\"rapidly\" に当たったもの")
    L.append(f"- **「歌はない」と書いてあるのに落ちた**：{len(fp_neg)} 本。例外の言い方が「no singer」「no vocal」「without vocals」の3つだけで、"
             "「There are no voices in this song」「without any vocals」などを拾えていない")
    L.append("")
    L.append(f"合わせて約 {len(fp_part) + len(fp_neg)} 本。入れればプールは 1,555 文から 1 割強増える。"
             "P と N は同じプールを使うので、P と N の比較を片方だけ有利にするものではない。"
             "ただ、楽器だけの曲（ハープ・チェロのソロなど）の文がまとまって抜けている可能性がある。")
    L.append("")
    L.append("例（単語の一部）：")
    L.append("")
    for c in fp_part[:3]:
        L.append(f"- {snippet(c, 'rap')}")
    L.append("")
    L.append("例（歌はないと書いてある）：")
    L.append("")
    for c in fp_neg[:5]:
        m = re.search(r"(no|without)[^.]{0,30}(voices?|vocals?|singers?|singing|lyrics)", c, re.I)
        L.append(f"- {snippet(c, m.group(0)) if m else c[:200]}")
    L.append("")

    # ---- B. 語の除外リスト（ヒント）
    tags_all = Counter()
    for r in rows:
        for t in set(x.strip().lower() for x in ast.literal_eval(r["aspect_list"])):
            tags_all[t] += 1
    pool_sets = bth.tag_sets()
    tags_pool = Counter(t for s in pool_sets for t in s)
    L.append("## B. 語の除外リスト（T の言葉のヒントで使う）")
    L.append("")
    L.append(f"判定：タグに語が**含まれていれば**落とす（`BLOCK_SUBSTRINGS`、部分一致）か、タグがその語**そのもの**なら落とす（`BLOCK_EXACT`）。"
             f"曲の数は説明文プールの {len(pool_sets):,} 曲で数えた（ヒントと同じ範囲）。")
    L.append("")
    L.append("### B-1. `BLOCK_SUBSTRINGS`（部分一致）")
    L.append("")
    L.append("| 語 | 落としたタグの種類 | うち 15 曲以上 | ⚠ | 落としたタグ（多い順に最大 8 個、曲の数） |")
    L.append("|---|---:|---:|:---:|---|")
    for b in BLOCK_SUBSTRINGS:
        hit = [(t, n) for t, n in tags_pool.most_common() if b in t]
        big = sum(1 for _t, n in hit if n >= bth.AUDIT_MIN)
        partial = [t for t, _n in hit if in_word(t, b)]
        shown = hit[:8]
        for t in partial[:3]:      # 単語の一部に当たったものは必ず見せる
            if t not in [x for x, _ in shown]:
                shown.append((t, tags_pool[t]))
        lst = "、".join(("⚠" if t in partial else "") + f"{t}({n})" for t, n in shown)
        L.append(f"| `{b}` | {len(hit)} | {big} | {'⚠ ' + str(len(partial)) if partial else ''} | {lst} |")
    L.append("")
    L.append("### B-2. `BLOCK_EXACT`（そのものだけ）")
    L.append("")
    L.append("| 語 | 曲の数 |")
    L.append("|---|---:|")
    for b in BLOCK_EXACT:
        L.append(f"| `{b}` | {tags_pool.get(b, 0)} |")
    L.append("")
    L.append("### B-3. ヒントだけの除外（`build_text_hints.py` の `EXCLUDE` と歌声）")
    L.append("")
    L.append("| タグ | 曲の数 | 理由 |")
    L.append("|---|---:|---|")
    for t, why in bth.EXCLUDE.items():
        L.append(f"| {t} | {tags_pool.get(t, 0)} | {why} |")
    vocal_tags = [(t, n) for t, n in tags_pool.most_common()
                  if t not in bth.EXCLUDE and not (t in BLOCK_EXACT or any(b in t for b in BLOCK_SUBSTRINGS))
                  and bth.blocked(t) == "歌声"]
    L.append("")
    L.append(f"歌声の語（`VOCAL_WORDS` を含み、「no 〜」で始まらないタグ）で落としたもの：{len(vocal_tags)} 種類。多い順に："
             + "、".join(f"{t}({n})" for t, n in vocal_tags[:15]))
    L.append("")
    L.append("（プールは歌声のある説明文を除いてあるが、タグには「male voice」などが残ることがある。説明文には歌のことが書かれていない曲）")
    L.append("")
    return "\n".join(L) + "\n"


def main():
    OUT_HINTS.write_text(report_hints(), encoding="utf-8")
    OUT_EXCL.write_text(report_exclusions(), encoding="utf-8")
    print(f"書き出した：{OUT_HINTS.relative_to(ROOT)}、{OUT_EXCL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
