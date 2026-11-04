"""意味方向プールをコーパスから構築する。

現行の意味方向プール（`audioldm/prompt_pool.py` の PROMPT_POOL, 99語）は人手構成であり、
(a) カテゴリ構成の恣意性が残る (b) 到達範囲がその99方向に制約される、という問題がある。
本スクリプトは既存の音楽キャプションコーパスから方向語彙を構築し、これを置き換える。

**なぜ MusicCaps か**
  - AudioCaps / Clotho は環境音・音声中心（例:「A woman talks nearby as water pours」）で、
    音楽を対象とする本研究には不適。注入方向として使うと対象ジャンルからの逸脱を助長する。
  - MusicCaps は AudioSet 由来の音楽 5,521 クリップに人手で付けた記述で、
    `aspect_list` に短い音楽記述語（例: 'mellow piano melody', 'sustained strings melody'）
    が入っている。現行プールと同じ「短い方向語」の形式で、桁違いに広い。
  - 人手で書かれた実音楽の記述なので、「その方向が実在する音に対応する」ことが
    データセット側で担保される（現行の CLAP 自己整合スコアによる足切りの代替）。

**残る限界**: コーパスに変えても到達範囲が有限のプールに縛られること自体は解消しない。
ただし 99 語と数千語では質が異なり、「実データの分布からサンプルしている」という
正当化が立つ。

使用例:
    # 語彙の構築だけ（モデル不要・数秒）
    python scripts/build_semantic_pool.py --min-freq 5

    # CLAP 埋め込みまで事前計算（要モデル。ワークステーションで実行）
    python scripts/build_semantic_pool.py --min-freq 5 --embed
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import json
import os
import sys
import urllib.request

import numpy as np
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent))

MUSICCAPS_URL = (
    "https://huggingface.co/datasets/google/MusicCaps/resolve/main/musiccaps-public.csv"
)
DEFAULT_OUT = Path("scripts/outputs/semantic_pool")

# ── 除外する語 ────────────────────────────────────────────────────
# 方向として引いても「好みの音を探す」助けにならない語を落とす。
# 2026-10-12 追記：パイロットで `cover` のような語が出てきたため、
# 録音品質語だけでなく楽曲のメタ情報・非音楽音も対象にした。

# 部分一致で落とす語。どの組み合わせでも方向として不適なもの。
BLOCK_SUBSTRINGS = (
    # 録音品質・制作環境（MusicCaps の最高頻度帯を占める）
    "low quality", "poor quality", "bad quality", "high quality", "audio quality",
    "noisy", "noise", "amateur", "recording", "recorded", "mono", "stereo",
    "muffled", "distorted audio", "clipping", "compressed", "bitrate",
    "live performance", "studio", "microphone", "mic ", "reverb heavy",
    "background hum", "hiss", "static",
    # 楽曲のメタ情報・出自（音響的な方向ではない）
    "cover", "intro", "outro", "remix", "karaoke", "playback", "demo", "medley",
    # 音楽でない音（音声・環境音）
    "applause", "announcement", "narration", "talking", "footsteps",
    "scuffling", "hollering", "beeping",
)

# 完全一致でのみ落とす語。単体では方向を持たないが、
# 複合語では正当な方向になるもの。
#   例: "music" を部分一致で落とすと `ambient music` `baroque music` など
#       84 件の正当な方向を巻き込む
#       "soundtrack" も `video game soundtrack` などは正当
BLOCK_EXACT = (
    "music", "song", "track", "tune", "sound", "sounds", "audio",
    "soundtrack", "advertisement", "piece", "performance",
)


# ── 説明文プール用 ─────────────────────────────────────────────────
# 説明文は文章なので、短い語のブロックリスト（"recording" "studio" など）は使えない
# （"This is a recording of …" のような普通の説明文まで消える）。説明文用に別に持つ。
CAPTION_BLOCK = (
    # 録音品質の悪さ（音楽の中身ではなく録音の話）
    "low quality", "poor quality", "bad quality", "poor audio", "low-quality",
    "noisy", "amateur", "muffled", "distorted audio",
    # 音楽でない音が主役のもの
    "applause", "announcement", "narration", "speech", "talking", "crowd noise",
    # 効果音・生活音（MusicCaps には効果音主体のクリップが混ざる。MusicLDM では雑音になる）
    # "video game" は大半がチップチューン（音楽）なので残す
    "sound effect", "explosion", "gunshot", "baby", "cries", "groan", "barking", "dog bark",
    "engine", "laugh", "footstep", "beep", "alarm", "tv static",
)
# 歌声を含む説明文の判定。MusicLDM は歌声をうまく作れず雑音になるので、既定で除く
VOCAL_WORDS = ("vocal", "sings", "singer", "singing", " rap", "rapper", "choir", "voice", "lyrics")


def caption_has_vocals(caption: str) -> bool:
    c = caption.lower()
    if "no singer" in c or "no vocal" in c or "without vocals" in c:
        return False
    return any(w in c for w in VOCAL_WORDS)


def extract_captions(csv_path: Path, keep_vocals: bool) -> list:
    """MusicCaps の説明文を、品質・非音楽・（既定で）歌声の判定で絞って返す。"""
    out, n_all, n_block, n_vocal = [], 0, 0, 0
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_all += 1
            cap = " ".join(row.get("caption", "").split())
            if not cap:
                continue
            if any(b in cap.lower() for b in CAPTION_BLOCK):
                n_block += 1
                continue
            if not keep_vocals and caption_has_vocals(cap):
                n_vocal += 1
                continue
            out.append(cap)
    print(f"  説明文 {n_all:,} 本 → 品質・非音楽で除外 -{n_block:,}"
          + ("" if keep_vocals else f" / 歌声で除外 -{n_vocal:,}") + f" → {len(out):,} 本")
    return sorted(set(out))


def suggest_band(word_emb_path: Path, cap_emb_path: Path, band=(0.50, 0.80),
                 n_ref: int = 200, seed: int = 0) -> None:
    """語のプールで使っている注入帯と同じ「意味」になる、説明文プールの帯を提案する。

    注入帯は「c* と関連はあるが違う方向」だけを引くためのもの。説明文は文の形が共通なので
    cos が全体に高く、語のプールの値 [0.50, 0.80] をそのまま使うと意味が変わる。
    そこで、語のプールで帯の上下端が c* ごとの近さの分布の何パーセント点に当たるかを測り、
    説明文プールで同じパーセント点に当たる値を帯にする（分位を揃える）。
    """
    import torch
    import torch.nn.functional as F

    def load(path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        return F.normalize(d["embeddings"].reshape(len(d["terms"]), -1).float(), dim=-1)

    W, C = load(word_emb_path), load(cap_emb_path)
    g = torch.Generator().manual_seed(seed)

    def sims_from_refs(M):
        idx = torch.randperm(len(M), generator=g)[:n_ref]
        S = M[idx] @ M.T
        S[torch.arange(len(idx)), idx] = float("nan")       # 自分自身は除く
        return S

    Sw = sims_from_refs(W)
    lo, hi = band
    q_lo = float(torch.nanmean((Sw < lo).float().nan_to_num(0).sum(1) / (~Sw.isnan()).sum(1)))
    q_hi = float(torch.nanmean((Sw <= hi).float().nan_to_num(0).sum(1) / (~Sw.isnan()).sum(1)))
    frac_w = q_hi - q_lo

    Sc = sims_from_refs(C)
    vals_lo, vals_hi = [], []
    for row in Sc:
        r = row[~row.isnan()]
        vals_lo.append(float(torch.quantile(r, q_lo)))
        vals_hi.append(float(torch.quantile(r, min(q_hi, 1.0))))
    c_lo, c_hi = float(np.median(vals_lo)), float(np.median(vals_hi))
    inband = ((Sc >= c_lo) & (Sc <= c_hi)).float().sum(1) / (~Sc.isnan()).sum(1)

    print("\n--- 注入帯の提案（分位を語のプールに揃える）---")
    print(f"  語のプール: 帯 [{lo:.2f}, {hi:.2f}] は、c* ごとの近さの分布の "
          f"{q_lo * 100:.1f}〜{q_hi * 100:.1f} パーセント点（帯に入る割合 平均 {frac_w * 100:.1f}%）")
    print(f"  説明文プール: 同じパーセント点 → **[{c_lo:.2f}, {c_hi:.2f}]**"
          f"（帯に入る割合 平均 {float(inband.mean()) * 100:.1f}%、"
          f"1本あたり 平均 {float(inband.mean()) * len(C):.0f} 本）")
    print(f"  起動時: --injection_band {c_lo:.2f},{c_hi:.2f}")


def download(url: str, dest: Path) -> Path:
    """未取得ならダウンロードする。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  キャッシュを使用: {dest}")
        return dest
    print(f"  ダウンロード中: {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"  保存: {dest} ({dest.stat().st_size / 1024:.0f} KB)")
    return dest


def is_blocked(term: str) -> bool:
    """除外すべき語か。部分一致と完全一致の2段で判定する。"""
    if term in BLOCK_EXACT:
        return True
    return any(b in term for b in BLOCK_SUBSTRINGS)


def extract_aspects(csv_path: Path) -> collections.Counter:
    """MusicCaps の aspect_list から方向語を集計する。"""
    cnt: collections.Counter = collections.Counter()
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                aspects = ast.literal_eval(row.get("aspect_list", "[]"))
            except (ValueError, SyntaxError):
                continue
            for a in aspects:
                term = str(a).strip().lower()
                if term:
                    cnt[term] += 1
    return cnt


def main() -> int:
    ap = argparse.ArgumentParser(description="意味方向プールをコーパスから構築する")
    ap.add_argument("--min-freq", type=int, default=5,
                    help="この回数以上出現した方向語だけを採用する (既定: 5)")
    ap.add_argument("--max-words", type=int, default=6,
                    help="方向語の最大単語数。長すぎる記述は方向として過剰に特定的 (既定: 6)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--keep-legacy", action="store_true",
                    help="現行の99語プールを必ず含める（比較・後方互換用）")
    ap.add_argument("--embed", action="store_true",
                    help="CLAP テキスト埋め込みを事前計算して保存する（要モデル）")
    ap.add_argument("--backend", type=str, default="audioldm",
                    choices=["audioldm", "musicldm"],
                    help="埋め込みを計算するバックエンド。CLAP はモデルごとに別物なので、\n"
                         "使用するバックエンドごとに計算する必要がある")
    ap.add_argument("--model", type=str, default=None,
                    help="モデル名。未指定ならバックエンドの既定")
    ap.add_argument("--no-block", action="store_true",
                    help="録音品質語のブロックリストを適用しない")
    ap.add_argument("--source", choices=["aspects", "captions"], default="aspects",
                    help="aspects: aspect_list の短い語（従来）/ captions: 音楽家が書いた説明文そのもの。\n"
                         "短い語は素朴なプロンプトと同じ種類で、いくつ混ぜても作り込んだ文章の条件に届かない\n"
                         "（CLAP 上で5語混ぜて 0.75〜0.81、説明文なら 0.85〜0.90）。説明文プールなら、\n"
                         "利用者は何も書かずに作り込みの水準の条件から探索できる")
    ap.add_argument("--keep-vocals", action="store_true",
                    help="（captions のみ）歌声を含む説明文も残す。既定は除く（MusicLDM は歌声を作れない）")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "raw"

    print("=" * 64)
    print(" 意味方向プールの構築（MusicCaps）")
    print("=" * 64)

    csv_path = download(MUSICCAPS_URL, cache_dir / "musiccaps-public.csv")
    if args.source == "captions":
        return build_caption_pool(args, csv_path)
    cnt = extract_aspects(csv_path)
    print(f"\n異なり方向語: {len(cnt):,}")

    terms = [t for t, c in cnt.items() if c >= args.min_freq]
    print(f"  出現 {args.min_freq} 回以上: {len(terms):,}")

    terms = [t for t in terms if len(t.split()) <= args.max_words]
    print(f"  {args.max_words} 単語以内: {len(terms):,}")

    if not args.no_block:
        blocked = [t for t in terms if is_blocked(t)]
        terms = [t for t in terms if not is_blocked(t)]
        print(f"  録音品質・メタ語を除外: -{len(blocked)} → {len(terms):,}")
        if blocked:
            print(f"    除外例: {blocked[:8]}")

    terms = sorted(set(terms))

    if args.keep_legacy:
        from audioldm.prompt_pool import PROMPT_POOL
        before = len(terms)
        terms = sorted(set(terms) | set(p.lower() for p in PROMPT_POOL))
        print(f"  既存99語を統合: +{len(terms) - before} → {len(terms):,}")

    pool_path = args.out_dir / "semantic_pool.json"
    meta = {
        "source": "google/MusicCaps (aspect_list)",
        "source_url": MUSICCAPS_URL,
        # 派生物なので出典とライセンスをファイル自身に埋めておく（CC BY-SA 4.0 は継承義務あり）
        "source_license": "CC BY-SA 4.0",
        "source_citation": (
            "Agostinelli et al., MusicLM: Generating Music From Text, arXiv:2301.11325 (2023)"
        ),
        "derived_work_license": "CC BY-SA 4.0 (inherited from MusicCaps)",
        "min_freq": args.min_freq,
        "max_words": args.max_words,
        "blocklist_applied": not args.no_block,
        "keep_legacy": args.keep_legacy,
        "size": len(terms),
        "terms": terms,
    }
    with open(pool_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n✅ プールを保存: {pool_path}（{len(terms):,} 方向）")

    print("\n--- 採用例（頻度順 上位20）---")
    for t, c in sorted(((t, cnt[t]) for t in terms), key=lambda x: -x[1])[:20]:
        print(f"  {c:5d}  {t}")

    if not args.embed:
        print("\n埋め込みの事前計算は --embed --backend {audioldm,musicldm} で行う")
        return 0

    embed_pool(args, pool_path, terms)
    return 0


def embed_pool(args, pool_path: Path, terms: list) -> Path:
    """プールの CLAP テキスト埋め込みを、モデル名つきで保存する。"""
    # ------------------------------------------------------------------
    print("\n" + "=" * 64)
    print(" CLAP 埋め込みの事前計算")
    print("=" * 64)
    import torch

    from audioldm.backends import build_backend

    model = args.model or (
        "audioldm-m-full" if args.backend == "audioldm" else "ucsd-reach/musicldm")
    be = build_backend(backend=args.backend, model_name=model,
                       device="cuda" if torch.cuda.is_available() else "cpu",
                       duration=None, guidance_scale=2.5, ddim_steps=200)
    embs = []
    for i, t in enumerate(terms, 1):
        embs.append(be.encode_text(t).cpu())
        if i % 200 == 0 or i == len(terms):
            print(f"  {i:,}/{len(terms):,}")

    from audioldm.prompt_pool import pool_embeddings_path

    emb_path = Path(pool_embeddings_path(str(pool_path), args.backend))
    # model_name と backend を必ず記録する。これが無いと読み込み側で拒否される
    # （別モデルの埋め込みを使うと注入帯の判定が静かに壊れるため fail-closed）
    torch.save({
        "terms": terms,
        "embeddings": torch.cat(embs, dim=0),
        "model_name": be.model_name,
        "backend": args.backend,
    }, emb_path)
    size_mb = emb_path.stat().st_size / 1024 ** 2
    print(f"\n✅ 埋め込みを保存: {emb_path}（{size_mb:.1f} MB）")
    print(f"   backend={args.backend} / model={be.model_name}")
    return emb_path




def build_caption_pool(args, csv_path: Path) -> int:
    """説明文プール（semantic_pool_captions.json）を作る。"""
    print("\n説明文プール（音楽家が書いた説明文そのもの）")
    caps = extract_captions(csv_path, keep_vocals=args.keep_vocals)
    pool_path = args.out_dir / "semantic_pool_captions.json"
    meta = {
        "source": "google/MusicCaps (caption)",
        "source_url": MUSICCAPS_URL,
        "source_license": "CC BY-SA 4.0",
        "source_citation": (
            "Agostinelli et al., MusicLM: Generating Music From Text, arXiv:2301.11325 (2023)"
        ),
        "derived_work_license": "CC BY-SA 4.0 (inherited from MusicCaps)",
        "kind": "captions",
        "caption_block": list(CAPTION_BLOCK),
        "keep_vocals": args.keep_vocals,
        "size": len(caps),
        "terms": caps,
    }
    with open(pool_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 説明文プールを保存: {pool_path}（{len(caps):,} 本）")
    for c in caps[:3]:
        print(f"    例: {c[:110]}…")
    if not args.embed:
        print("\n埋め込みと注入帯の提案は --embed --backend {audioldm,musicldm} で行う")
        return 0
    emb_path = embed_pool(args, pool_path, caps)
    from audioldm.prompt_pool import pool_embeddings_path
    word_emb = Path(pool_embeddings_path(str(args.out_dir / "semantic_pool.json"), args.backend))
    if word_emb.exists():
        suggest_band(word_emb, emb_path)
    else:
        print(f"\n（語のプールの埋め込み {word_emb} が無いので、注入帯の提案は省略）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
