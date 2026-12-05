#!/usr/bin/env python3
"""注入帯の下端を、人が聴いて確かめる（2026-12-04）。

背景（scripts/measure_injection_band.py の結果、local/注入帯_測定.md）：
  上端 0.7 は音の変化量で根拠が付いた。下端は、CLAP のジャンル判定が同じ説明文の 2 音でも 42% しか
  一致せず、物差しとして働かなかった（規則どおりなら 0.0 だが、線 0.34 に対して 0.33 の僅差）。
  そこで「遠い説明文を注入するとジャンルが変わるか」だけを、人の耳で確かめる。

下端で決めたいこと：注入で音が変わること自体は狙いである（上端は「変化が小さすぎる」ことで置いた）。
  困るのは、別の種類の曲になり、利用者が選んで絞り込んできた範囲から外れることである。そこで下端は
  「同じ種類の曲にとどまったまま、どこまで遠くへ動かしてよいか」として決める。

聴く人に答えてもらうこと：2 つの音は、ジャンルとしてどのくらい違うか（5 段階）
  1 違わない（同じジャンル）／2 少し違う（近いジャンル）／3 ある程度違う／4 かなり違う／5 まったく違う（別の種類の曲）
  楽器・テンポ・雰囲気・音質の違いは数えず、曲の種類としての違いだけを答えてもらう。
  「音がどれだけ変わったか」は問わない（変化が大きいことは狙いどおりであり、それを遠すぎるとは判定しない）。
  尺度の経緯（どちらも聴く前）：2026-12-04 に 2 択から 5 段階（明らかに違うジャンル〜明らかに同じジャンル）に変えた。
  2026-12-05、実験者の指摘で「ジャンルとしての違いの程度」に変えた。前の尺度は「同じジャンルか否か」への確信の強さを
  問うもので、真ん中に「分からない」と「近いジャンル」が混ざり、ジャンルの近い・遠いの程度を問えなかったため

対（どの対も、2 つの音の x_T は異なる。違いが「注入したかどうか」だけになるようにするため）
  基準   ：c* の音（x0）と c* の音（x1）。同じ説明文の別の演奏
  遠い   ：c* との cos が 0 未満の説明文を注入した音と、c* の音（x_T を入れ違え）
  やや遠い：cos 0.0〜0.2 の説明文を注入した音と、c* の音（x_T を入れ違え）
  中間   ：cos 0.2〜0.4 の説明文を注入した音と、c* の音（x_T を入れ違え）
  今の帯 ：cos 0.4〜0.6 の説明文を注入した音と、c* の音（x_T を入れ違え）
  確認   ：同じ音を 2 回（注意して聴いているかの確認。2 問）
  音は measure_injection_band.py --generate で作ったもの（output/band_measure/）を使う。

1 人分：各 10 対 × 5 種類 ＋ 確認 2 ＝ 52 問。聴く人 A と B は別の c* 20 本ずつを聴く（c* 1 本は、続き番号の
2〜3 種類の対に使う。同じ c* の対は続けて出さない）。
並び順は無作為。左右は、種類ごとにちょうど半数の対で入れ替える（どの対を入れ替えるかは無作為）。画面にもファイル名にも、対の種類は出さない（サーバー側だけが知っている）。

経緯（2026-12-04）：はじめは「中間」を置かず 42 問だった。実験者本人が試しに 1 周したところ（集計には入れない。
output/band_listen/try_42問/）、下端の候補が 0.2〜0.4 にありそうなのに、その区間を聴く対がなかった。
そこで、研究室の 2 人が聴く前に「中間」を足した。判定の規則（何と比べ、何をもって遠すぎるとするか）は変えず、
たどる段階を 1 つ増やしただけである。

決める規則（聴く前に決めた。2026-12-04 に書き、12-05 に尺度を変えたとき向きを書き直した）
  - 確認の 2 問のどちらかで 3 以上を付けた人と、最後まで答えなかった人の回答は使わない（結果には書く）
  - 聴く人を合わせ、種類ごとに評定の平均を出す
  - 比べる相手は「今の帯」：これまでの実験で使い、受け入れてきた程度の変わり方なので、
    「遠い説明文は、今の帯より明らかにジャンルを変えるか」を問う。基準（引き直し）は、聴く人が
    違いを聞き分けているかを見るために並べるだけで、判定には使わない
  - 遠すぎる：（その種類の平均 − 今の帯の平均）の 95% 区間が、まるごと 0 より上
    （対を単位にしたブートストラップ。種類ごとに別々に復元抽出する。係数のような約束事の数を置かない）
  - 下端：遠い側から順にたどる。遠いが遠すぎなければ、下端なし。遠いだけが遠すぎれば 0.0。
    やや遠いも遠すぎれば 0.2。中間も遠すぎれば 0.4
  - 1 種類 20 対ほどなので、大きな逸脱しか見えない。「遠すぎない」は「大きな逸脱は聴かれなかった」の意味にとどめる
  - 参考（判定には使わない）：1・2（同じ・近いジャンル）を付けた割合、評定の分布、基準との差

使い方:
  python scripts/listen_band_lower.py --make              # 問題を作る（output/band_listen/plan_A.json・plan_B.json）
  python scripts/listen_band_lower.py --serve --port 8090  # 画面。聴く人 A は http://localhost:8090/?id=A
                                                          # 試し（集計に入らない）は ?id=TRY。やり直すなら answers_TRY.jsonl を消す
  python scripts/listen_band_lower.py --summary           # 集計して規則を当てる（local/注入帯_聴取.md）
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "output" / "band_measure"
OUT = ROOT / "output" / "band_listen"
REPORT = ROOT / "local" / "注入帯_聴取.md"
LISTENERS = ("A", "B")
TYPES = {"基準": None, "遠い": ("-1.0〜0.0",), "やや遠い": ("0.0〜0.1", "0.1〜0.2"),
         "中間": ("0.2〜0.3", "0.3〜0.4"), "今の帯": ("0.4〜0.5", "0.5〜0.6")}
TYPE_ORDER = list(TYPES)
PER_TYPE = 10
FACTOR = 0.8


# ---------------------------------------------------------------- 問題を作る
def make(seed: int) -> None:
    man = json.loads((SRC / "manifest.json").read_text(encoding="utf-8"))
    items = man["items"]
    ref_wav = {(it["ref"], it["x"]): it["path"] for it in items if it["kind"] == "ref"}
    children = {}
    for it in items:
        if it["kind"] == "child":
            children.setdefault((it["ref"], it["bin"]), []).append(it)
    rng = random.Random(seed)
    refs = list(range(man["n_ref"]))
    rng.shuffle(refs)
    half = len(refs) // len(LISTENERS)
    OUT.mkdir(parents=True, exist_ok=True)
    for li, lid in enumerate(LISTENERS):
        mine = refs[li * half:(li + 1) * half]
        pairs = []
        n_slot = PER_TYPE * len(TYPE_ORDER)
        for i in range(n_slot):
            # 枠 i の種類は順に巡らせ、c* は続き番号の 2〜3 枠に割り当てる。1 本の c* の中で種類が重ならない
            t = TYPE_ORDER[i % len(TYPE_ORDER)]
            r = mine[i * len(mine) // n_slot]
            if t == "基準":
                a, b = ref_wav[(r, 0)], ref_wav[(r, 1)]
                info = {}
            else:
                cands = [c for bn in TYPES[t] for c in children.get((r, bn), [])]
                c = rng.choice(cands)
                a, b = c["path"], ref_wav[(r, 1 - c["x"])]      # x_T を入れ違える
                info = {"cos": c["cos"], "bin": c["bin"], "dir_caption": c["dir_caption"]}
            pairs.append({"type": t, "ref": r, "ref_caption": man["refs"][r]["caption"], "wav": [a, b], **info})
        assert all(sum(p["type"] == t for p in pairs) == PER_TYPE for t in TYPE_ORDER), "種類ごとの数がずれた"
        for r in set(p["ref"] for p in pairs):
            ts = [p["type"] for p in pairs if p["ref"] == r]
            assert len(ts) == len(set(ts)), "1 本の c* に同じ種類が重なった"
        # 確認：同じ音を 2 回。対の少ない c* から 2 本選ぶ（同じ c* の音を聴く回数を偏らせない）
        few = sorted(mine, key=lambda r: (sum(p["ref"] == r for p in pairs), mine.index(r)))[:2]
        for k, r in enumerate(few):
            pairs.append({"type": "確認", "ref": r, "ref_caption": man["refs"][r]["caption"],
                          "wav": [ref_wav[(r, k)], ref_wav[(r, k)]]})
        # 同じ c* の対が続かないように並べる
        for _ in range(10000):
            rng.shuffle(pairs)
            if all(pairs[j]["ref"] != pairs[j + 1]["ref"] for j in range(len(pairs) - 1)):
                break
        else:
            sys.exit("同じ c* の対が続かない並べ方が見つからなかった")
        # 左右：種類ごとに、ちょうど半分の対を入れ替える（2026-12-05、聴く前に。1 問ずつ無作為にしたら
        # 「今の帯」で注入した音が左に 1/10 しか来ないなどの偏りが出たため）
        for t in TYPE_ORDER + ["確認"]:
            idx = [j for j, p in enumerate(pairs) if p["type"] == t]
            rng.shuffle(idx)
            for j in idx[:len(idx) // 2]:
                pairs[j]["wav"] = pairs[j]["wav"][::-1]
        plan = {"listener": lid, "created": datetime.now().isoformat(timespec="seconds"), "seed": seed,
                "source": str((SRC / "manifest.json").relative_to(ROOT)), "questions": pairs}
        path = OUT / f"plan_{lid}.json"
        if path.exists():
            sys.exit(f"{path} がすでにある。作り直すなら消してから（回答が始まっていないか確かめる）")
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"書き出した：{path}（{len(pairs)} 問）")


# ---------------------------------------------------------------- 画面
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
  所要時間は 15 分ほどです。途中でページを閉じても、同じ URL を開くと続きから再開できます。</p>
  <button class="go" onclick="next()">始める</button>`;
}

function render() {
  if (st.done >= st.total) {
    app.innerHTML = `<h1>終わりました</h1><p>ご協力ありがとうございました。このページを閉じてください。</p>`;
    return;
  }
  const n = st.done;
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

async function next() { render(); }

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
    # 試し用（実験者が画面を確かめる）。A と同じ問を出し、answers_TRY.jsonl に書く。集計には入らない
    plans["TRY"] = plans["A"]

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

    print(f"聴き比べの画面：" + "、".join(f"http://localhost:{port}/?id={l}" for l in LISTENERS), flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()


# ---------------------------------------------------------------- 集計
def boot_diff(x: list, y: list, n: int = 5000, seed: int = 0):
    """平均の差（x − y）の 95% 区間。x と y を別々に、対を単位に復元抽出する。"""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        bx = [rng.choice(x) for _ in x]
        by = [rng.choice(y) for _ in y]
        out.append(sum(bx) / len(bx) - sum(by) / len(by))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n) - 1]


def summary() -> None:
    ratings = {t: [] for t in TYPE_ORDER}
    L = [f"# 注入帯の下端：聴取の結果（{datetime.now().strftime('%Y-%m-%d %H:%M')}）", "",
         "作成：`python scripts/listen_band_lower.py --summary`。規則はスクリプト冒頭（聴く前に決めたもの）。",
         "評定：ジャンルとしての違い。1 違わない（同じジャンル）〜5 まったく違う（別の種類の曲）。大きいほど違う。", "",
         "## 聴く人", "", "| 聴く人 | 回答 | 確認の 2 問 | 使うか | 1 問の時間（中央値） |", "|---|---:|---|---|---:|"]
    for lid in LISTENERS:
        plan = json.loads((OUT / f"plan_{lid}.json").read_text(encoding="utf-8"))["questions"]
        ans = read_answers(lid)
        catch = [a["answer"] for a in ans if plan[a["q"]]["type"] == "確認"]
        use = len(ans) == len(plan) and all(c <= 2 for c in catch)
        secs = sorted(a["seconds"] for a in ans if a.get("seconds") is not None)
        med = secs[len(secs) // 2] if secs else float("nan")
        L.append(f"| {lid} | {len(ans)}/{len(plan)} | {'・'.join(map(str, catch)) or '—'} "
                 f"| {'使う' if use else '使わない'} | {med:.0f} 秒 |")
        if use:
            for a in ans:
                t = plan[a["q"]]["type"]
                if t in ratings:
                    ratings[t].append(a["answer"])
    ref = ratings["今の帯"]
    L += ["", "## 種類ごと", "",
          "| 種類 | c* との cos | 対の数 | 平均 | 今の帯との差（95% 区間） | 1・2 の割合（参考） | 評定 1〜5 の数（参考） | 判定 |",
          "|---|---|---:|---:|---|---:|---|---|"]
    far = {}
    for t in TYPE_ORDER:
        r = ratings[t]
        if not r:
            L.append(f"| {t} | | 0 | | | | | |")
            far[t] = False
            continue
        mean = sum(r) / len(r)
        if t == "今の帯" or not ref:
            diff, far[t] = "（比べる相手）" if t == "今の帯" else "", False
        else:
            lo, hi = boot_diff(r, ref)
            d = mean - sum(ref) / len(ref)
            far[t] = (t != "基準") and lo > 0                 # 今の帯より明らかにジャンルが違う
            diff = f"{d:+.2f}（{lo:+.2f}〜{hi:+.2f}）"
        cos = "同じ説明文（x_T だけ違う）" if t == "基準" else " / ".join(TYPES[t])
        dist = "・".join(str(r.count(v)) for v in range(1, 6))
        judge = "遠すぎる" if far[t] else ("（判定に使わない）" if t == "基準" else "—")
        L.append(f"| {t} | {cos} | {len(r)} | {mean:.2f} | {diff} | {sum(v <= 2 for v in r) / len(r):.2f} | {dist} | {judge} |")
    if not ref:
        decision = "回答がないので決められない"
    elif not far["遠い"]:
        decision = "下端なし（cos 0 未満の説明文を注入しても、今の帯より明らかにジャンルが変わったとは聴かれなかった）"
    elif not far["やや遠い"]:
        decision = "下端 0.0"
    elif not far["中間"]:
        decision = "下端 0.2"
    else:
        decision = "下端 0.4"
    L += ["", "## 規則を当てた結果", "", f"**{decision}**", "",
          "1 種類 20 対ほどなので、大きな逸脱しか見えない。「遠すぎない」は「大きな逸脱は聴かれなかった」の意味にとどめる。", ""]
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"書き出した：{REPORT}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.make:
        make(args.seed)
    if args.summary:
        summary()
    if args.serve:
        serve(args.port)
    if not (args.make or args.serve or args.summary):
        ap.error("--make・--serve・--summary のどれかを指定する")
    return 0


if __name__ == "__main__":
    sys.exit(main())
