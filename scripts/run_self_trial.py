#!/usr/bin/env python3
"""P・N・T の3条件を、本番と同じ設定で1周する（自己試行・パイロット用）。

1条件ずつ launch_iec_demo.py を起動し、ブラウザで探してもらう。終わったら Enter で次へ。
条件ごとに次を自動で行う:
  - 本番どおりの起動オプション（3条件案 §8）で起動し、方法名とお題を提示順に割り当てる
  - サーバーが立ち上がってからの経過時間を測る（5分・10分で知らせる。打ち切りはしない）
  - 終了後に check_session_log.py で保存データを点検する
  - 気づいたことを数問だけ聞き、最後に trial_summary.md にまとめる

使用例:
  export GAS_TRANSLATE_URL=...   # T 条件の翻訳に必要
  NUMBA_CACHE_DIR=/tmp/numba_cache HF_HOME=/tmp/huggingface_cache \\
    python scripts/run_self_trial.py

  # 提示順とお題を変える（お題は提示順に割り当てる）
  python scripts/run_self_trial.py --order NTP --keywords 癒やされる曲,元気の出る曲,しっとりする曲

  # 1条件だけ / 起動コマンドの確認だけ
  python scripts/run_self_trial.py --only T
  python scripts/run_self_trial.py --dry_run

保存先は本番（output/iec_user_study）と分けて output/iec_self_trial/<participant_id>/ に置く。
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "scripts" / "launch_iec_demo.py"
CHECKER = ROOT / "scripts" / "check_session_log.py"
CAPTION_POOL = "scripts/outputs/semantic_pool/semantic_pool_captions.json"

COND_NAME = {"P": "提案", "N": "選択非反映", "T": "テキスト手打ち"}

# 条件ごとのふりかえりの問い（ToDo ★直近 2）
QUESTIONS = {
    "common": [
        ("reached", "お題に届いたか（1〜7、7=とても近い）"),
        ("time_note", "時間について（10分で足りたか、どこで時間を使ったか）"),
        ("issues", "気づいた問題（操作・表示・音・教示など）"),
    ],
    "P": [("feel", "選んだ方向へ進んでいる手応えはあったか")],
    "N": [("noticed", "「選択が効いていない」と気づいたか、どの時点で")],
    "T": [("prompts", "どんなプロンプトを書いたか、翻訳は意図どおりだったか")],
}


def build_command(cond: str, keyword: str, label: str, args) -> list[str]:
    cmd = [sys.executable, str(LAUNCHER), "--backend", "musicldm",
           "--port", str(args.port), "--present_seconds", "5.12",
           "--task_keyword", keyword, "--method_label", label,
           "--participant_id", args.participant_id, "--condition", cond,
           "--order", args.order, "--output_dir", args.output_dir]
    if cond in ("P", "N"):
        cmd += ["--mode", "two_axis", "--semantic_pool", CAPTION_POOL,
                "--injection_band", "0.39,0.63", "--anchor_follow", str(args.anchor_follow)]
        if cond == "N":
            cmd += ["--no_feedback"]
    else:
        cmd += ["--mode", "text_baseline", "--translate_backend", "gas"]
        if args.gas_url:
            cmd += ["--gas_translate_url", args.gas_url]
    return cmd


def wait_for_port(port: int, proc: subprocess.Popen, timeout: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        with socket.socket() as s:
            s.settimeout(1.0)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(1.0)
    return False


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def start_timer(done: threading.Event, minutes: float) -> None:
    def run():
        marks = [(5 * 60, "⏱  5分経過"), (minutes * 60, f"⏱  {minutes:g}分経過（本番ならここで打ち切り）")]
        t0 = time.time()
        for sec, msg in sorted(marks):
            if done.wait(max(0.0, sec - (time.time() - t0))):
                return
            print(f"\n{msg}  — 終わったら Enter", flush=True)
    threading.Thread(target=run, daemon=True).start()


def latest_session(cond_dir: Path) -> Path | None:
    sessions = [p for p in cond_dir.glob("session_*") if p.is_dir()]
    return max(sessions, key=lambda p: p.stat().st_mtime) if sessions else None


def ask(questions) -> dict:
    out = {}
    for key, q in questions:
        try:
            out[key] = input(f"  {q}: ").strip()
        except EOFError:
            out[key] = ""
    return out


def write_summary(path: Path, args, records: list[dict]) -> None:
    lines = [f"# 自己試行の記録（{args.participant_id}）", "",
             f"- 日時：{datetime.now():%Y-%m-%d %H:%M}",
             f"- 提示順：{args.order}　追随：{args.anchor_follow}　目安：{args.minutes:g}分", "",
             "| 方法名 | 条件 | お題 | 探した時間 | 届いたか | 点検 | セッション |",
             "|---|---|---|---|---|---|---|"]
    for r in records:
        chk = {0: "✅", None: "―"}.get(r["check_exit"], "❌ あり")
        lines.append(f"| {r['label']} | {r['cond']} {COND_NAME[r['cond']]} | {r['keyword']} | "
                     f"{r['minutes']:.1f}分 | {r['notes'].get('reached', '')} | {chk} | {r['session_dir'] or '―'} |")
    for r in records:
        lines += ["", f"## {r['label']}（{r['cond']} {COND_NAME[r['cond']]}・{r['keyword']}）"]
        for key, q in QUESTIONS["common"] + QUESTIONS[r["cond"]]:
            lines.append(f"- {q}：{r['notes'].get(key, '')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="P・N・T を本番と同じ設定で1周する")
    ap.add_argument("--order", default="PNT", help="提示順（P/N/T の並べ替え。既定 PNT）")
    ap.add_argument("--keywords", default="元気の出る曲,しっとりする曲,癒やされる曲",
                    help="お題。提示順に1つずつ割り当てる（カンマ区切り3つ）")
    ap.add_argument("--only", choices=["P", "N", "T"], help="この条件だけ行う")
    ap.add_argument("--participant_id", default=f"SELF_{datetime.now():%Y%m%d_%H%M}")
    ap.add_argument("--output_dir", default="./output/iec_self_trial")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--anchor_follow", type=float, default=0.6)
    ap.add_argument("--minutes", type=float, default=10.0, help="本番の打ち切り時間（知らせるだけ）")
    ap.add_argument("--gas_url", default=os.environ.get("GAS_TRANSLATE_URL"))
    ap.add_argument("--startup_timeout", type=float, default=600.0, help="モデル読み込みの待ち時間（秒）")
    ap.add_argument("--dry_run", action="store_true", help="起動コマンドを表示するだけ")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # 点検スクリプトの出力と順番が入れ替わらないように

    order = args.order.upper()
    if sorted(order) != ["N", "P", "T"]:
        ap.error("--order は P・N・T を1回ずつ並べてください（例: PNT, NTP）")
    args.order = order
    keywords = [k.strip() for k in args.keywords.split(",")]
    if len(keywords) != 3 or not all(keywords):
        ap.error("--keywords は3つ、カンマ区切りで")

    plan = [(c, keywords[i], f"方法{i + 1}") for i, c in enumerate(order)]
    if args.only:
        plan = [p for p in plan if p[0] == args.only]

    print(f"参加者ID：{args.participant_id}　保存先：{args.output_dir}/{args.participant_id}/")
    for cond, kw, label in plan:
        print(f"  {label}：{cond}（{COND_NAME[cond]}）　お題「{kw}」")
    print()

    if args.dry_run:
        for cond, kw, label in plan:
            print(f"[{label} / {cond}]\n  " + " ".join(build_command(cond, kw, label, args)) + "\n")
        return 0

    if any(c == "T" for c, _, _ in plan) and not args.gas_url:
        print("❌ T 条件の翻訳に GAS の URL が要ります。export GAS_TRANSLATE_URL=... か --gas_url で渡してください。")
        print("   （品質の低いローカル翻訳には切り替えません。T を飛ばすなら --only P / --only N）")
        return 1
    if port_in_use(args.port):
        print(f"❌ ポート {args.port} が使用中です。前のサーバーを止めるか --port で変えてください。")
        return 1

    env = dict(os.environ)
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    env.setdefault("HF_HOME", "/tmp/huggingface_cache")

    summary = Path(args.output_dir) / args.participant_id / "trial_summary.md"
    summary.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    for i, (cond, kw, label) in enumerate(plan):
        print("=" * 64)
        print(f"{label}（{cond}：{COND_NAME[cond]}）　お題「{kw}」　[{i + 1}/{len(plan)}]")
        print("=" * 64)
        try:
            input("準備ができたら Enter で起動（モデルの読み込みに少しかかります）")
        except EOFError:
            pass
        log_path = summary.parent / f"server_{cond}.log"
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(build_command(cond, kw, label, args), cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_for_port(args.port, proc, args.startup_timeout):
                print(f"❌ サーバーが立ち上がりませんでした。ログ：{log_path}")
                stop(proc)
                return 1
            print(f"\n▶ 起動しました：http://localhost:{args.port}/ （VS Code のポート転送経由でも可）")
            print(f"  お題「{kw}」で探し、「これに決定」で最終音を確定したら、ここで Enter")
            done = threading.Event()
            start_timer(done, args.minutes)
            t0 = time.time()
            try:
                input()
            except EOFError:
                pass
            done.set()
            elapsed = (time.time() - t0) / 60
        finally:
            stop(proc)
        print(f"■ 終了：探した時間 {elapsed:.1f} 分\n")

        sdir = latest_session(Path(args.output_dir) / args.participant_id / cond)
        check_exit = None
        if sdir is not None:
            check_exit = subprocess.run([sys.executable, str(CHECKER), str(sdir)], cwd=ROOT).returncode
        else:
            print("⚠️  セッションのフォルダが見つかりません（何も生成しなかった？）")

        print("\nふりかえり（空欄のまま Enter でも可）")
        notes = ask(QUESTIONS["common"] + QUESTIONS[cond])
        records.append(dict(cond=cond, keyword=kw, label=label, minutes=round(elapsed, 2),
                            session_dir=str(sdir) if sdir else None, check_exit=check_exit,
                            notes=notes))
        write_summary(summary, args, records)  # 途中で止めても残るよう毎回書く
        print()

    print(f"記録：{summary}")
    print("P と N の最終音を聴き比べるなら、各セッションの最終音声を並べて聴いてください。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
