"""キーワード課題の下見：素朴な書き方と作り込んだ書き方で、それなりの曲ができるか。

指導教員の提言（2026-10-20）：「元気の出る曲」「しっとりする曲」「癒やされる曲」などの
キーワードを用意し、どれくらい近づいたかを評価する。先に自分で試し、
**そのキーワードでそれなりの曲ができることを確認してから進める**。

「それなりの曲ができない」には原因が2つありうるので、それを切り分ける。

  A. MusicLDM がそもそも作れない（どう書いてもその気分にならない）
     → 提案条件も同じモデルなので両条件とも届かない（床効果）。そのキーワードは外す
  B. 書き方が難しい（モデルは作れるが、素朴なプロンプトでは引き出せない）
     → 限界②そのもの。課題として使える

キーワードごとに、**同じ6個のノイズ（x_T）**で書き方だけを変えて生成する。
音の差はプロンプトの差だけになる。

  naive1 / naive2  一般の人が書きそうな素朴な英語
  ja               日本語のキーワードを、手打ち条件と同じ翻訳（GAS）で英訳したもの
                   （翻訳が使えないときは省略。品質の低いローカル翻訳には落とさない）
  crafted          MusicCaps の説明文のように、ジャンル・楽器・テンポ・調・気分まで書いたもの
  cap1..capK       MusicCaps の実際の説明文（音楽家が書いたもの）K 本（--captions K）。選び方は2通り:
                   --caption_mode crafted（既定）: crafted に CLAP 上で最も近いもの
                   --caption_mode mood: キーワードの**意味**で選ぶ。MusicCaps の気分タグ（cheerful, happy …）が
                     合い、歌声のない（器楽の）説明文の中から、気分の問い合わせ文に近いものを候補にして、
                     ジャンルが散らばるように選ぶ。作り込みプロンプト（＝実験者の想像）に引っ張られずに、
                     「モデルがそのキーワードの曲を作れるか」を確かめるため

説明文の行を足した理由（2026-10-22）:
  提案手法の候補は「出発点＋プールの短い語」でできていて、短い語は素朴なプロンプトと同じ種類のもの。
  短い語をいくつ混ぜても作り込んだ文章の条件には届かない（CLAP 上で5語混ぜて 0.75〜0.81）が、
  MusicCaps の説明文には作り込みに近いものがある（0.85〜0.90）。説明文をそのままプロンプトにして
  「それなりの曲」になるなら、(1) MusicLDM はそのキーワードの曲を作れる、
  (2) 説明文を提案手法の材料にすれば、利用者が何も書かずにそこへ届く見込みがある、の2つが分かる。

聴き方:
  - crafted で「それなりの曲」になる → モデルは作れる（B）。キーワードとして使える
  - crafted でもならない → 作れない（A）。外す
  - naive / ja と crafted の差が、書き方の難しさ（手打ち条件の不利の大きさ）

設定は本番と同じ（MusicLDM・10.24秒生成・50ステップ・guidance 2.5・先頭 5.12秒を提示）。

使用方法:
    NUMBA_CACHE_DIR=/tmp/numba_cache HF_HOME=/tmp/huggingface_cache \\
    python scripts/check_keyword_feasibility.py [--gas_url URL] [--prompts my_prompts.json]

    # 聴く（ブラウザで index.html を開く。別の PC からも開ける）
    python -m http.server 8090 --directory output/keyword_feasibility

プロンプトを変えたいときは、出力先の prompts.json を編集して --prompts で渡す。
既存の出力先を --out で指定すると、すでにある音声は作り直さず、足りない行だけを生成する
（MusicLDM は同じ条件・同じノイズなら同じ音になるので、作り直しても結果は変わらない）。
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from audioldm.backends import build_backend  # noqa: E402

OUT_ROOT = Path("output/keyword_feasibility")
MUSICCAPS_CSV = Path("scripts/outputs/semantic_pool/raw/musiccaps-public.csv")
# 録音品質の悪さを述べた説明文は、音楽の中身ではなく録音の話なので除く
CAPTION_BLOCK = ("low quality", "poor quality", "bad quality", "poor audio", "low-quality",
                 "noisy", "amateur", "muffled")
N_PER_PROMPT = 6        # 本番の1世代・1回の生成と同じ個数
PRESENT_SECONDS = 5.12  # 本番の提示長
NOISE_SEED = 20261022   # キーワードごとに seed + k（k=0..5）。全キーワード・全書き方で共通

# 指導教員の例の3語。必要なら --prompts で差し替え・追加する
DEFAULT_PROMPTS = {
    "genki": {
        "keyword_ja": "元気の出る曲",
        "naive1": "uplifting song",
        "naive2": "a song that cheers you up",
        "mood_tags": ["cheerful", "happy", "upbeat", "energetic", "uplifting", "joyful", "joyous",
                      "fun", "positive", "bright", "festive", "playful", "lively", "bouncy", "peppy",
                      "optimistic", "celebratory"],
        "mood_query": "cheerful, happy, upbeat, energetic and uplifting music",
        "crafted": ("An upbeat pop song in a major key with bright synth chords, "
                    "punchy kick and snare, a driving bass line and a catchy lead melody. "
                    "Fast tempo, energetic, happy and uplifting mood."),
    },
    "shittori": {
        "keyword_ja": "しっとりする曲",
        "naive1": "calm emotional song",
        "naive2": "a gentle and moving song",
        "mood_tags": ["calm", "gentle", "tender", "emotional", "sentimental", "melancholic", "soft",
                      "mellow", "romantic", "nostalgic", "reflective", "intimate", "sad"],
        "mood_query": "calm, gentle, tender and emotional music",
        "crafted": ("A slow, gentle piano ballad with soft strings in the background, "
                    "warm and intimate sound, quiet dynamics, expressive melody. "
                    "Tender, sentimental and emotional mood."),
    },
    "iyasare": {
        "keyword_ja": "癒やされる曲",
        "naive1": "relaxing music",
        "naive2": "healing song",
        "mood_tags": ["relaxing", "calming", "calm", "soothing", "peaceful", "healing", "meditative",
                      "serene", "tranquil", "chill", "dreamy", "ambient"],
        "mood_query": "relaxing, soothing, peaceful and calming music",
        "crafted": ("Soft ambient music with warm synth pads, gentle acoustic guitar arpeggios "
                    "and light reverb, slow tempo, no drums. "
                    "Peaceful, calm, soothing and relaxing atmosphere."),
    },
    # 2026-12-15 ゼミ (11) で本実験のお題を「楽しい曲」「悲しい曲」に変えた（円環モデルの第一象限 対 第三象限）
    "tanoshii": {
        "keyword_ja": "楽しい曲",
        "naive1": "happy song",
        "naive2": "a fun and cheerful song",
        "mood_tags": ["happy", "cheerful", "joyful", "joyous", "fun", "playful", "upbeat", "bright",
                      "festive", "bouncy", "lively", "positive", "celebratory", "uplifting"],
        "mood_query": "happy, cheerful, joyful and fun music",
        "crafted": ("A cheerful, bouncy pop tune in a major key with bright ukulele strumming, glockenspiel, "
                    "handclaps and a walking bass line, and a playful piano lead melody. "
                    "Medium-fast tempo, happy, joyful and fun mood."),
    },
    "kanashii": {
        "keyword_ja": "悲しい曲",
        "naive1": "sad song",
        "naive2": "a sad and melancholic song",
        "mood_tags": ["sad", "melancholic", "melancholy", "sorrowful", "mournful", "depressing", "gloomy",
                      "somber", "sombre", "heartbreaking", "tragic", "lonely", "grief"],
        "mood_query": "sad, melancholic, sorrowful and mournful music",
        "crafted": ("A slow, sad piano piece in a minor key with a mournful cello melody and soft strings, "
                    "sparse arrangement, quiet dynamics and long reverb. "
                    "Melancholic, sorrowful and lonely mood."),
    },
}
MAX_CAPTIONS = 10
VARIANT_ORDER = ("naive1", "naive2", "ja", "crafted") + tuple(f"cap{i}" for i in range(1, MAX_CAPTIONS + 1))
VARIANT_LABEL = {
    "naive1": "素朴（英語1）",
    "naive2": "素朴（英語2）",
    "ja": "日本語のキーワードを翻訳",
    "crafted": "作り込み",
    **{f"cap{i}": f"MusicCaps の説明文{i}" for i in range(1, MAX_CAPTIONS + 1)},
}


def load_captions(backend):
    """MusicCaps の説明文と、その CLAP 埋め込み（正規化済み）を返す。"""
    import csv
    import torch.nn.functional as F
    rows = [r for r in csv.DictReader(open(MUSICCAPS_CSV, encoding="utf-8"))
            if not any(b in r["caption"].lower() for b in CAPTION_BLOCK)]
    caps = [r["caption"].strip() for r in rows]
    tok, enc = backend.pipe.tokenizer, backend.clap   # 文章の符号化はいつも fp32（backends.DEFAULT_PRECISION）
    embs = []
    with torch.no_grad():
        for i in range(0, len(caps), 64):
            t = tok(caps[i:i + 64], padding=True, truncation=True, return_tensors="pt").to(backend.device)
            embs.append(F.normalize(enc.get_text_features(**t), dim=-1))
    return rows, torch.cat(embs)


def _aspects(row) -> list:
    import ast
    try:
        return [a.strip().lower() for a in ast.literal_eval(row["aspect_list"])]
    except (ValueError, SyntaxError):
        return []


def _is_instrumental(row) -> bool:
    """歌声のない説明文か。MusicLDM は歌声をうまく作れないので、気分の判定を歌声で濁さない。"""
    c = row["caption"].lower()
    sung = (any(w in c for w in ("vocal", "sings", "singer", "singing", " rap", "choir", "voice"))
            and "no singer" not in c and "no vocal" not in c)
    return (("instrumental" in _aspects(row) or "instrumental" in c
             or "no singer" in c or "no vocal" in c) and not sung)


def mood_captions(backend, rows, C, tags, query: str, k: int, pool_size: int = 60):
    """気分タグで絞った器楽の説明文から、ジャンルが散らばるように k 本選ぶ。

    1. 気分タグのどれかを aspect_list に持ち、歌声のない説明文に絞る
    2. 気分の問い合わせ文に CLAP 上で近い上位 pool_size 本を候補にする
    3. 最も近い1本から始め、選んだものから最も遠い候補を順に足す（似た曲ばかりにしない）
    """
    import torch.nn.functional as F
    tags = set(tags)
    idx = [i for i, r in enumerate(rows)
           if _is_instrumental(r) and any(t == a or t in a.split() for a in _aspects(r) for t in tags)]
    if not idx:
        return [], 0
    q = F.normalize(backend.encode_text(query).flatten().float(), dim=0)
    sims = C[idx] @ q
    order = torch.argsort(sims, descending=True)[:pool_size].tolist()
    cand = [idx[j] for j in order]
    rel = {idx[j]: float(sims[j]) for j in order}
    picked = [cand[0]]
    while len(picked) < min(k, len(cand)):
        rest = [i for i in cand if i not in picked]
        nearest_sim = (C[rest] @ C[picked].T).max(dim=1).values      # 選んだものへの最大の近さ
        picked.append(rest[int(torch.argmin(nearest_sim))])
    return [(rel[i], rows[i]["ytid"], rows[i]["caption"].strip(), _aspects(rows[i])) for i in picked], len(idx)


def nearest_captions(backend, rows, C, text: str, k: int):
    """text に CLAP 上で最も近い説明文 k 本を (cos, ytid, caption) で返す。"""
    import torch.nn.functional as F
    t = F.normalize(backend.encode_text(text).flatten().float(), dim=0)
    sims = C @ t
    top = torch.topk(sims, k)
    return [(float(v), rows[int(i)]["ytid"], rows[int(i)]["caption"].strip())
            for v, i in zip(top.values, top.indices)]


def get_translation(text_ja: str, gas_url: str | None):
    """手打ち条件と同じ翻訳（GAS、次に Google）を試す。使えなければ None。

    ローカルの Marian には落とさない。誤訳の実例があり、素朴な書き方を不当に悪く見せるため。
    """
    from audioldm.translate import GASTranslator, GoogleTranslator
    for tr in (GASTranslator(url=gas_url), GoogleTranslator()):
        if not tr.available:
            continue
        try:
            # translate は (訳文, 情報) を返す（2026-12-15 に合わせた。訳せなかったときは原文が返るので次を試す）
            en, info = tr.translate(text_ja)
            if info.get("translated"):
                return en.strip(), tr.name
            print(f"  [翻訳] {tr.name} で訳せませんでした: {info.get('error', '')}")
        except Exception as e:
            print(f"  [翻訳] {tr.name} で失敗: {e}")
    return None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, default=None, help="プロンプト定義の JSON（prompts.json と同じ形）")
    ap.add_argument("--gas_url", type=str, default=os.environ.get("GAS_TRANSLATE_URL"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ddim_steps", type=int, default=50)
    ap.add_argument("--guidance_scale", type=float, default=2.5)
    ap.add_argument("--caption_mode", choices=["crafted", "mood"], default="crafted",
                    help="説明文の選び方。crafted: 作り込みに近いもの / mood: キーワードの気分タグで選び、ジャンルを散らす")
    ap.add_argument("--keywords", type=str, default=None,
                    help="対象のキーワード ID をカンマ区切りで（例: genki）。既定は全部")
    ap.add_argument("--captions", type=int, default=3,
                    help=f"作り込みに最も近い MusicCaps の説明文を何本足すか（0〜{MAX_CAPTIONS}。既定 3）")
    args = ap.parse_args()
    if not (0 <= args.captions <= MAX_CAPTIONS):
        ap.error(f"--captions は 0〜{MAX_CAPTIONS}")

    prompts = (json.load(open(args.prompts, encoding="utf-8"))
               if args.prompts else DEFAULT_PROMPTS)
    if args.keywords:
        keep = [k.strip() for k in args.keywords.split(",")]
        prompts = {k: v for k, v in prompts.items() if k in keep}
    out = args.out or OUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = build_backend("musicldm", "musicldm", device, None,
                            args.guidance_scale, args.ddim_steps)
    sr = backend.sampling_rate
    n_present = int(PRESENT_SECONDS * sr)
    print(f"設定: MusicLDM / {backend.duration} 秒生成 / {args.ddim_steps} ステップ / "
          f"guidance {args.guidance_scale} / 先頭 {PRESENT_SECONDS} 秒を提示")

    # 同じ6個のノイズを全キーワード・全書き方で使う
    noises = []
    for k in range(N_PER_PROMPT):
        g = torch.Generator(device=device).manual_seed(NOISE_SEED + k)
        noises.append(torch.randn((1,) + backend.latent_shape, device=device, generator=g))
    x_T = torch.cat(noises, dim=0)

    cap_rows, cap_C = (load_captions(backend) if args.captions else (None, None))
    if args.captions:
        print(f"MusicCaps の説明文 {len(cap_rows)} 本（録音品質の悪さを述べたものを除く）")

    used = {}
    for kid, p in prompts.items():
        print(f"\n[{kid}] {p['keyword_ja']}")
        variants = {v: p[v] for v in ("naive1", "naive2", "crafted") if p.get(v)}
        en, tr_name = get_translation(p["keyword_ja"], args.gas_url)
        if en:
            variants["ja"] = en
            print(f"  ja: 「{p['keyword_ja']}」→ \"{en}\"（{tr_name}）")
        else:
            print("  ja: 翻訳が使えないので省略（--gas_url か GAS_TRANSLATE_URL を設定すると試せる）")
        cap_info = {}
        if args.captions and args.caption_mode == "crafted" and p.get("crafted"):
            for i, (cos, ytid, cap) in enumerate(
                    nearest_captions(backend, cap_rows, cap_C, p["crafted"], args.captions), start=1):
                variants[f"cap{i}"] = cap
                cap_info[f"cap{i}"] = {"cos_to_crafted": round(cos, 3), "ytid": ytid}
                print(f"  cap{i}: 作り込みとの近さ {cos:.3f}  (MusicCaps {ytid})")
        elif args.captions and args.caption_mode == "mood" and p.get("mood_tags"):
            picked, n_match = mood_captions(backend, cap_rows, cap_C, p["mood_tags"],
                                            p.get("mood_query", p["keyword_ja"]), args.captions)
            print(f"  気分タグが合う器楽の説明文: {n_match} 本 → ジャンルを散らして {len(picked)} 本")
            for i, (cos, ytid, cap, asp) in enumerate(picked, start=1):
                variants[f"cap{i}"] = cap
                cap_info[f"cap{i}"] = {"cos_to_mood": round(cos, 3), "ytid": ytid, "tags": asp}
                print(f"  cap{i}: 気分との近さ {cos:.3f}  {', '.join(asp[:6])}")
        used[kid] = {"keyword_ja": p["keyword_ja"], **variants,
                     "translator": tr_name, "captions": cap_info}

        for v in VARIANT_ORDER:
            if v not in variants:
                continue
            if all((out / f"{kid}_{v}_{k}_present.wav").exists() for k in range(N_PER_PROMPT)):
                print(f"  {v:8s} 既存のため省略")
                continue
            c = backend.encode_text(variants[v])
            t0 = time.perf_counter()
            waves, _ = backend.generate(c.repeat(N_PER_PROMPT, 1, 1), x_T)
            dt = time.perf_counter() - t0
            for k, w in enumerate(waves):
                w = np.asarray(w).reshape(-1)
                sf.write(out / f"{kid}_{v}_{k}.wav", w, sr)
                sf.write(out / f"{kid}_{v}_{k}_present.wav", w[:n_present], sr)
            print(f"  {v:8s} {dt:5.1f} 秒  \"{variants[v][:70]}\"")

    json.dump(used, open(out / "prompts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump({"backend": "musicldm", "model": backend.model_name, "duration": backend.duration,
               "present_seconds": PRESENT_SECONDS, "ddim_steps": args.ddim_steps,
               "guidance_scale": args.guidance_scale, "noise_seed": NOISE_SEED,
               "n_per_prompt": N_PER_PROMPT},
              open(out / "settings.json", "w", encoding="utf-8"), indent=2)
    write_index(out, used)
    print(f"\n✅ 完了: {out}")
    print(f"   聴く: python -m http.server 8090 --directory {out.parent}  → "
          f"http://<ホストのIP>:8090/{out.name}/index.html")
    return 0


def write_index(out: Path, used: dict) -> None:
    """キーワードごとに、書き方を縦に並べた試聴ページ（排他再生つき）。"""
    rows = []
    for kid, p in used.items():
        rows.append(f"<h2>{html.escape(p['keyword_ja'])} <small>({kid})</small></h2>")
        for v in VARIANT_ORDER:
            if v not in p:
                continue
            cells = "".join(
                f'<div class="cell"><div class="n">#{k}</div>'
                f'<audio controls preload="none" src="{kid}_{v}_{k}_present.wav"></audio></div>'
                for k in range(N_PER_PROMPT))
            meta = ""
            ci = (p.get("captions") or {}).get(v)
            if ci:
                near = (f'作り込みとの近さ {ci["cos_to_crafted"]:.3f}' if "cos_to_crafted" in ci
                        else f'気分との近さ {ci["cos_to_mood"]:.3f}')
                tags = (f'<br>タグ: {html.escape(", ".join(ci["tags"][:8]))}' if ci.get("tags") else "")
                meta = (f'<div class="p">{near} ／ MusicCaps {html.escape(ci["ytid"])}{tags}</div>')
            rows.append(
                f'<div class="row"><div class="lab"><b>{VARIANT_LABEL[v]}</b>'
                f'<div class="p">{html.escape(p[v])}</div>{meta}</div>'
                f'<div class="grid">{cells}</div></div>')
    page = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>キーワード下見</title>
<style>
body{{font-family:sans-serif;margin:16px;max-width:1200px;background:#fff;color:#222}}
h2{{border-bottom:2px solid #ccc;padding-bottom:4px;margin-top:28px}}
.row{{display:flex;gap:12px;margin:10px 0;align-items:flex-start;flex-wrap:wrap}}
.lab{{width:260px;flex:none}} .p{{font-size:12px;color:#555;margin-top:4px}}
.grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;flex:1;min-width:300px}}
.cell{{border:1px solid #ddd;border-radius:6px;padding:4px}} .n{{font-size:11px;color:#888}}
audio{{width:100%}}
.note{{background:#f6f6f6;padding:8px 12px;border-radius:6px;font-size:14px}}
</style></head><body>
<h1>キーワード下見：書き方による違い</h1>
<div class="note">同じ列（#0〜#5）は同じノイズ（x_T）。違いはプロンプトだけ。<br>
作り込みで「それなりの曲」になれば、モデルは作れる（課題に使える）。作り込みでもならなければ外す。<br>
素朴・翻訳と作り込みの差が、手打ち条件での書き方の難しさ。<br>
MusicCaps の説明文（音楽家が書いたもの）で「それなりの曲」になれば、モデルはそのキーワードの曲を作れる。
説明文の出典：MusicCaps（Agostinelli et al., 2023, CC BY-SA 4.0）。</div>
{''.join(rows)}
<script>
document.addEventListener('play', function(e){{
  document.querySelectorAll('audio').forEach(function(a){{ if(a!==e.target) a.pause(); }});
}}, true);
</script></body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
