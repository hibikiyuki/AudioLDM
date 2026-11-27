#!/usr/bin/env python3
"""T（文字で書く方法）の画面に出す「言葉のヒント」を作る（2026-11-25、study_v9）。

なぜ出すか：
  いまの音楽生成の道具は、入力欄だけでなく、スタイルのタグや書き方の手がかりを添えている。
  入力欄だけの T は、実際の使い方より弱い比較相手になる。そこで、普通の道具並みの手がかりを付ける。
  （P・N の比較には関係しない。T の中だけの変更）

語の取り方（論文に書く手順。語の強さを実験者が調整しないよう、機械的に決める）：
  1. 元は MusicCaps の注釈タグ（aspect_list）。説明文プール（P・N が使う 1,555 文）に入っている曲に付いたものだけ数える
  2. 1曲に同じ語が何度付いても1回と数える（その語が付いた曲の数）
  3. 除く語：語のプール（build_semantic_pool.py）と同じ除外リスト（録音の質・録音の場・曲のメタ情報・音楽でない音）、
     歌声の語（MusicLDM は歌声を作れないので、プールでも除いている）、録音の場面の語（ホームビデオなど）、
     プールを作る条件そのものの語（instrumental・no vocals など。プールの全曲に当てはまる。2026-11-27 に追加）
  4. 同じものを指す語は1つにまとめる（綴りの違い・「〜 music」・訳が同じになる語。electric guitar と e-guitar、
     calming と calm など）。
     楽器名を含むタグ（伴奏・ソロ・リードなど）は、その楽器に数える
  5. 5つに分け、各分類で多い順に上位 TOP_K 語を出す（テンポは4語すべて）
  6. 頻度 AUDIT_MIN 以上のタグは、どれかの語に数えるか、理由を付けて除くかのどちらかにする
     （黙って落とすタグがないことを --check で確かめる）
  訳語にお題の語（元気・しっとり・癒やし）は使わない（お題をそのまま渡さない）。
  訳語は、本番と同じ翻訳（GAS）で英語のタグに戻るものを選ぶ（2026-11-25 に確かめた。
  「フォーク」→ fork、「ベース」→ base、「ノリがいい」→ good mood になったので言い換えた）。

使い方:
  python scripts/build_text_hints.py            # audioldm/study_text_hints.json を書き出す
  python scripts/build_text_hints.py --check    # 書き出さず、未分類のタグがないかだけ確かめる
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_semantic_pool import BLOCK_EXACT, BLOCK_SUBSTRINGS, VOCAL_WORDS  # noqa: E402

CSV_PATH = ROOT / "scripts" / "outputs" / "semantic_pool" / "raw" / "musiccaps-public.csv"
POOL_PATH = ROOT / "scripts" / "outputs" / "semantic_pool" / "semantic_pool_captions.json"
OUT_PATH = ROOT / "audioldm" / "study_text_hints.json"
TOP_K = 12
AUDIT_MIN = 15
TASK_WORDS = ("元気", "しっとり", "癒やし", "癒し")
TEMPLATE = "（ジャンル）の曲。（楽器）が鳴っている。テンポは（速さ）。（雰囲気）な感じ。"

# 分類 → [(日本語, 英語の表示, [数えるタグ])]。日本語は入力欄に入る語（翻訳を通る）
HINTS = {
    "genre": ("ジャンル", [
        ("クラシック", "classical", ["classical", "classical music", "western classical music", "western classical"]),
        ("ロック", "rock", ["rock", "rock music"]),
        ("ハードロック", "hard rock", ["hard rock"]),
        ("メタル", "metal", ["heavy metal", "metal"]),
        ("ジャズ", "jazz", ["jazz", "jazz music"]),
        ("ブルース", "blues", ["blues"]),
        ("ポップ", "pop", ["pop"]),
        ("フォーク音楽", "folk", ["folk music", "folk"]),
        ("カントリー", "country", ["country music", "country"]),
        ("電子音楽", "electronic music", ["electronic music", "electronic", "electro"]),
        ("ダンス音楽", "dance music", ["dance", "dance music", "dance rhythm", "club music"]),
        ("EDM", "EDM", ["edm", "electronic dance music"]),
        ("テクノ", "techno", ["techno"]),
        ("トランス", "trance", ["trance"]),
        ("DJ ミックス", "DJ mix", ["dj", "dj mixer"]),
        ("映画音楽", "movie soundtrack", ["movie soundtrack", "movie music", "documentary soundtrack"]),
        ("アンビエント", "ambient", ["ambient"]),
        ("サイケデリック", "psychedelic", ["psychedelic"]),
        ("実験音楽", "experimental", ["experimental"]),
        ("瞑想音楽", "meditation music", ["meditation music"]),
        ("ブラスバンド", "brass band", ["brass band"]),
    ]),
    "instrument": ("楽器", [
        ("エレキギター", "electric guitar", ["electric guitar", "e-guitar", "e-guitars", "amplified guitar",
                                          "electric guitar lead", "electric guitar solo"]),
        ("アコースティックギター", "acoustic guitar", ["acoustic guitar"]),
        ("ギター", "guitar", ["guitar solo", "guitar lead", "guitar accompaniment", "guitar"]),
        ("ピアノ", "piano", ["piano", "acoustic piano", "piano accompaniment"]),
        ("ドラム", "drums", ["acoustic drums", "drums", "steady drumming", "steady drumming rhythm"]),
        ("電子ドラム", "electronic drums", ["electronic drums", "digital drums", "drum machine"]),
        ("ベースギター", "bass", ["bass guitar", "e-bass", "bass", "groovy bass line", "groovy bass"]),
        ("ウッドベース", "upright bass", ["upright bass", "double bass"]),
        ("シンセベース", "synth bass", ["synth bass"]),
        ("打楽器", "percussion", ["percussion"]),
        ("弦楽器", "strings", ["strings", "string section", "string instrument", "stringed instrument",
                             "string instruments", "string section harmony"]),
        ("オーケストラ", "orchestra", ["orchestra", "orchestral", "philharmonic orchestra", "conductor"]),
        ("バイオリン", "violin", ["violin", "violins", "fiddle", "violin harmony"]),
        ("チェロ", "cello", ["cello"]),
        ("フルート", "flute", ["flute", "flutes"]),
        ("クラリネット", "clarinet", ["clarinet"]),
        ("木管楽器", "wind instrument", ["wind instrument"]),
        ("サックス", "saxophone", ["saxophone"]),
        ("トランペット", "trumpet", ["trumpet", "trumpets"]),
        ("トロンボーン", "trombone", ["trombone", "trombones"]),
        ("チューバ", "tuba", ["tuba"]),
        ("金管楽器", "brass", ["brass", "brass section", "horn section"]),
        ("シンセサイザー", "synthesizer", ["synth", "synthesiser arrangement", "synthesiser articulation",
                                          "synth sounds", "synthesiser arrangements"]),
        ("キーボード", "keyboard", ["keyboard", "keyboard harmony", "keyboard accompaniment"]),
        ("オルガン", "organ", ["organ"]),
        ("ハープ", "harp", ["harp"]),
        ("チェンバロ", "harpsichord", ["harpsichord"]),
        ("アコーディオン", "accordion", ["accordion"]),
        ("ハーモニカ", "harmonica", ["harmonica"]),
        ("バンジョー", "banjo", ["banjo"]),
        ("マンドリン", "mandolin", ["mandolin"]),
        ("ディジュリドゥ", "didgeridoo", ["didgeridoo"]),
        ("テルミン", "theremin", ["theremin"]),
        ("タンバリン", "tambourine", ["tambourine", "tambourine beats"]),
        ("シンバル", "cymbals", ["cymbals"]),
        ("ベル", "bells", ["bells"]),
        ("ティンパニ", "timpani", ["timpani"]),
        ("ホルン", "french horn", ["french horn"]),
        ("バスドラム", "bass drum", ["bass drum"]),
    ]),
    "tempo": ("テンポ", [
        ("遅いテンポ", "slow tempo", ["slow tempo"]),
        ("中くらいのテンポ", "medium tempo", ["medium tempo", "moderate tempo"]),
        ("やや速いテンポ", "medium fast tempo", ["medium to uptempo", "medium fast tempo"]),
        ("速いテンポ", "fast tempo", ["fast tempo", "uptempo"]),
    ]),
    "mood": ("雰囲気", [
        ("感情がこもった", "emotional", ["emotional"]),
        ("エネルギッシュ", "energetic", ["energetic"]),
        ("グルーヴ感のある", "groovy", ["groovy", "groovy rhythm", "groovy music"]),
        ("踊れる", "danceable", ["danceable"]),
        ("情熱的", "passionate", ["passionate"]),
        ("威勢のいい", "spirited", ["spirited"]),
        ("にぎやか", "lively", ["lively"]),
        ("生き生きした", "animated", ["animated"]),
        ("活気のある", "vibrant", ["vibrant"]),
        ("アップビート", "upbeat", ["upbeat"]),
        ("陽気", "cheerful", ["cheerful"]),
        ("楽しげ", "happy", ["happy"]),
        ("喜びにあふれた", "joyful", ["joyful"]),
        ("前向き", "positive", ["positive"]),
        ("高揚感のある", "uplifting", ["uplifting energy", "uplifting"]),
        ("わくわくする", "exciting", ["exciting"]),
        ("熱のこもった", "enthusiastic", ["enthusiastic"]),
        ("若々しい", "youthful", ["youthful"]),
        ("遊び心のある", "playful", ["playful"]),
        ("弾むような", "buoyant", ["buoyant"]),
        ("安らぐ", "soothing", ["soothing"]),
        ("落ち着いた", "calm", ["calming", "calm"]),
        ("穏やか", "peaceful", ["tranquil", "peaceful"]),
        ("くつろげる", "relaxing", ["relaxing"]),
        ("まろやか", "mellow", ["mellow"]),
        ("のんびりした", "easygoing", ["easygoing"]),
        ("優しい", "gentle", ["gentle"]),
        ("心地よい", "pleasant", ["pleasant"]),
        ("瞑想的", "meditative", ["meditative"]),
        ("夢見るような", "dreamy", ["dreamy"]),
        ("幽玄", "ethereal", ["ethereal"]),
        ("物悲しい", "melancholic", ["melancholic"]),
        ("悲しい", "sad", ["sad"]),
        ("感傷的", "sentimental", ["sentimental"]),
        ("胸を打つ", "poignant", ["poignant"]),
        ("懐かしい", "nostalgic", ["nostalgic"]),
        ("物思いにふける", "pensive", ["pensive"]),
        ("ロマンチック", "romantic", ["romantic"]),
        ("激しい", "intense", ["intense"]),
        ("攻撃的", "aggressive", ["aggressive"]),
        ("力強い", "powerful", ["powerful", "vigorous"]),
        ("壮大", "epic", ["epic"]),
        ("劇的", "dramatic", ["dramatic"]),
        ("映画のような", "cinematic", ["cinematic"]),
        ("神秘的", "mysterious", ["mysterious"]),
        ("催眠的", "hypnotic", ["hypnotic"]),
        ("幻覚的", "trippy", ["trippy"]),
        ("緊迫した", "suspenseful", ["suspense", "suspenseful"]),
        ("不気味", "eerie", ["eerie"]),
        ("怖い", "scary", ["spooky", "scary"]),
        ("邪悪", "sinister", ["sinister"]),
        ("引き込まれる", "engaging", ["engaging"]),
        ("魅力的", "captivating", ["captivating"]),
        ("覚えやすい", "catchy", ["catchy"]),
        ("風変わり", "eccentric", ["eccentric"]),
        ("個性的", "unique", ["unique"]),
        ("未来的", "futuristic", ["futuristic"]),
        ("空気感のある", "atmospheric", ["atmospheric"]),
        ("暗い", "dark", ["dark", "grim"]),
        ("鼓舞する", "inspiring", ["inspiring"]),
    ]),
    "sound": ("音の感じ", [
        ("楽器ひとつだけ", "single instrument", ["single instrument", "no other instruments",
                                                "no other instrumentation"]),
        ("ソロ演奏", "solo", ["solo", "soloist"]),
        ("残響が多い", "reverb", ["reverb", "echoes"]),
        ("柔らかい音", "soft", ["soft"]),
        ("大きい音", "loud", ["loud"]),
        ("迫力のある音", "sonic power", ["sonic power"]),
        ("豊かな音", "rich", ["rich"]),
        ("メロディアス", "melodic", ["melodic", "melodious"]),
        ("シンプル", "simple", ["simple"]),
        ("ミニマル", "minimalist", ["minimalist"]),
        ("打楽器なし", "no percussion", ["no percussion"]),
        ("同じ旋律のくり返し", "repeated theme", ["repeated theme"]),
        ("ビブラート", "vibrato", ["vibrato"]),
        ("ジャムセッション", "jam session", ["jam"]),
        ("脈打つような", "pulsating", ["pulsating"]),
        ("歯切れのいい", "punchy", ["punchy"]),
    ]),
}

# 頻度 AUDIT_MIN 以上で、除外リストに当たらないが除くもの（理由つき）
EXCLUDE = {
    "home video": "録音の場面（音の中身ではない）",
    "youtube music video": "録音の場面",
    "home music video": "録音の場面",
    "live audience": "録音の場面（観客の音）",
    "vibrations": "意味が定まらない（何の振動か書かれていない）",
    "male voice": "歌声",
    "female voice": "歌声",
}
# プールを作る条件そのものを表すタグ（2026-11-27）。プールは歌のない曲だけを集めたので、ほぼ全曲に当てはまり、
# 選ぶ手がかりにならない（instrumental は 735 曲）。MusicLDM は歌を作れないので、書いても何も変わらない
POOL_CONDITION = "プールを作る条件そのもの（歌のない曲だけを集めた）"
for _t in ("instrumental", "instrumental music", "no singer", "no voices", "no voice", "no vocals"):
    EXCLUDE[_t] = POOL_CONDITION
CATEGORY_ORDER = ("genre", "instrument", "tempo", "mood", "sound")


def blocked(tag: str) -> str:
    """除く理由（除かないなら空）。"""
    if tag in EXCLUDE:
        return EXCLUDE[tag]
    if tag in BLOCK_EXACT or any(b in tag for b in BLOCK_SUBSTRINGS):
        return "語のプールと同じ除外リスト"
    # 歌声：語として含むときだけ（"rap" が vibraphone・trap・therapeutic に当たらないように。語尾の s・ing などは許す）
    if not tag.startswith("no ") and any(
            re.search(r"\b" + re.escape(v.strip()) + r"(s|es|ing|ings|er|ers|ist|ists|isation|ization)?\b", tag) for v in VOCAL_WORDS):
        return "歌声"
    return ""


def tag_sets():
    pool = set(json.load(open(POOL_PATH, encoding="utf-8"))["terms"])
    # プールの説明文は空白を整えてある（build_semantic_pool.extract_captions）。同じように整えてから照らす
    rows = [r for r in csv.DictReader(open(CSV_PATH, encoding="utf-8")) if " ".join(r["caption"].split()) in pool]
    return [set(t.strip().lower() for t in ast.literal_eval(r["aspect_list"])) for r in rows]


def build(sets):
    freq = Counter(t for s in sets for t in s)
    alias_of = {}
    problems = []
    for cat, (_lab, items) in HINTS.items():
        for ja, en, tags in items:
            if any(w in ja for w in TASK_WORDS):
                problems.append(f"訳語にお題の語：{ja}")
            for t in tags:
                if t in alias_of:
                    problems.append(f"タグが2つの語に数えられている：{t}（{alias_of[t]} と {ja}）")
                alias_of[t] = ja
                if t not in freq:
                    problems.append(f"プールに無いタグ（綴りの誤り？）：{t}")
                elif blocked(t):
                    problems.append(f"除くはずのタグを数えている：{t}（{blocked(t)}）")
    unclassified = [(t, n) for t, n in freq.most_common() if n >= AUDIT_MIN and t not in alias_of and not blocked(t)]
    excluded = [(t, n, blocked(t)) for t, n in freq.most_common() if n >= AUDIT_MIN and t not in alias_of and blocked(t)]

    cats = []
    for cat in CATEGORY_ORDER:
        lab, items = HINTS[cat]
        scored = []
        for order, (ja, en, tags) in enumerate(items):
            n = sum(1 for s in sets if s & set(tags))
            scored.append({"ja": ja, "en": en, "count": n, "tags": tags, "_order": order})
        k = len(scored) if cat == "tempo" else TOP_K
        top = sorted(scored, key=lambda d: (-d["count"], d["_order"]))[:k]
        if cat == "tempo":
            top = sorted(top, key=lambda d: d["_order"])   # テンポは遅い→速いの順に並べる
        for d in top:
            d.pop("_order")
        cats.append({"id": cat, "label": lab, "items": top,
                     "dropped": [d["ja"] for d in scored if d["ja"] not in {x["ja"] for x in top}]})
    return {
        "version": "text_hints_v1",
        "source": "google/MusicCaps aspect_list（説明文プールに入っている曲だけ）",
        "source_license": "CC BY-SA 4.0",
        "n_songs": len(sets),
        "top_k": TOP_K,
        "audit_min": AUDIT_MIN,
        "template": TEMPLATE,
        "categories": cats,
    }, unclassified, excluded, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="書き出さずに確かめるだけ")
    args = ap.parse_args()
    sets = tag_sets()
    data, unclassified, excluded, problems = build(sets)
    print(f"曲 {len(sets)} 曲。頻度 {AUDIT_MIN} 以上のタグのうち、除いたもの {len(excluded)}・未分類 {len(unclassified)}")
    for t, n, why in excluded:
        print(f"  除く  {t}:{n}（{why}）")
    for c in data["categories"]:
        print(f"{c['label']}：" + "  ".join(f"{d['ja']}({d['count']})" for d in c["items"]))
        if c["dropped"]:
            print(f"    （上位に入らなかった：{'・'.join(c['dropped'])}）")
    for p in problems:
        print("  ❌ " + p)
    for t, n in unclassified:
        print(f"  ❌ 未分類 {t}:{n}")
    if problems or unclassified:
        sys.exit(1)
    if not args.check:
        OUT_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"書き出した：{OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
