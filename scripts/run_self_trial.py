#!/usr/bin/env python3
"""P・N・T の3方法を、本番と同じ設定・同じ流れで行う（自己試行・パイロット用）。

実験の流れ（2026-11-17 ゼミで変更）：お題ごとに3方法を行う。方法の順番（--order）はどのお題でも同じ。
  事前アンケート
  お題1：試行1（方法1）→ アンケート → 試行2（方法2）→ アンケート → 試行3（方法3）→ アンケート → 3つの音の聴き比べ
  お題2：試行4〜6 → 同上
  全体のアンケート
お題を1つにすれば（--keywords 元気の出る曲）、1人3試行の形になる。

試行ごとに launch_iec_demo.py を起動し、終わったら Enter で止める。アンケート（study_survey.py）は
試行の合間に**同じポート**で起動するので、参加者は同じタブを再読み込みするだけでよい。
試行ごとに次を自動で行う:
  - 本番どおりの起動オプション（3条件案 §8）で起動し、方法名とお題を割り当てる
  - サーバーが立ち上がってからの経過時間を測る（上限の 1 分前と上限で知らせる。打ち切りはしない）
  - 終了後に check_session_log.py で保存データを点検する
  - 実験者のメモを数問だけ聞き、trial_summary.md にまとめる
始める前に、GPU が見えるか・モデル・翻訳・ポート・空き容量を点検する（❌ があれば始めない）。
--practice を付けると、本番の前に練習（文字で書く方法 → 選ぶ方法）をする。練習のログは
<参加者ID>_practice/ に分けて保存し、本番の集計に混ぜない。

使用例:
  export GAS_TRANSLATE_URL=...   # T 条件の翻訳に必要
  NUMBA_CACHE_DIR=/tmp/numba_cache HF_HOME=/tmp/huggingface_cache \\
    python scripts/run_self_trial.py --order NTP

  # 本番と同じ形（点検 → 事前アンケート → 練習 → 6試行）
  python scripts/run_self_trial.py --order NTP --participant_id PILOT01 --output_dir ./output/iec_pilot --practice

  # 点検だけ（GPU・モデル・翻訳・ポート・空き容量）
  python scripts/run_self_trial.py --check

  # お題を1つだけ（1人3試行） / アンケートなし / 1方法だけ / 起動コマンドの確認だけ
  python scripts/run_self_trial.py --keywords しっとりする曲
  python scripts/run_self_trial.py --no_survey
  python scripts/run_self_trial.py --only T --no_survey
  python scripts/run_self_trial.py --dry_run

保存先は本番（output/iec_user_study）と分けて output/iec_self_trial/<participant_id>/ に置く。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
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
SURVEY = ROOT / "scripts" / "study_survey.py"
CAPTION_POOL = "scripts/outputs/semantic_pool/semantic_pool_captions.json"

COND_NAME = {"P": "提案", "N": "選択非反映", "T": "テキスト手打ち"}

# 条件ごとのふりかえりの問い（ToDo ★直近 2）
QUESTIONS = {
    "common": [
        ("reached", "お題に届いたか（1〜7、7=とても近い）"),
        ("time_note", "時間について（上限で足りたか、どこで時間を使ったか）"),
        ("issues", "気づいた問題（操作・表示・音・教示など）"),
    ],
    "P": [("feel", "選んだ方向へ進んでいる手応えはあったか")],
    "N": [("noticed", "「選択が効いていない」と気づいたか、どの時点で")],
    "T": [("prompts", "どんなプロンプトを書いたか、翻訳は意図どおりだったか")],
}


def build_command(cond: str, keyword: str, label: str, args, pid: str | None = None) -> list[str]:
    cmd = [sys.executable, str(LAUNCHER), "--backend", "musicldm",
           "--port", str(args.port), "--present_seconds", "5.12",
           "--task_keyword", keyword, "--method_label", label,
           "--participant_id", pid or args.participant_id, "--condition", cond,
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
        marks = [(max(0.0, minutes - 1) * 60, f"⏱  {max(0.0, minutes - 1):g}分経過（残り1分）"),
                 (minutes * 60, f"⏱  {minutes:g}分経過（本番ならここで打ち切り）")]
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
    lines = [f"# 試行の記録（{args.participant_id}）", "",
             f"- 日時：{datetime.now():%Y-%m-%d %H:%M}",
             f"- 方法の順番：{args.order}　お題：{'・'.join(args.keywords)}　追随：{args.anchor_follow}"
             f"　上限：{args.minutes:g}分", "",
             "| 試行 | 方法名 | 条件 | お題 | 探した時間 | 届いたか | 点検 | アンケート | セッション |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        chk = {0: "✅", None: "―"}.get(r["check_exit"], "❌ あり")
        sv = {True: "✅", False: "❌ 未保存", None: "―"}[r.get("survey_saved")]
        lines.append(f"| {r['trial']} | {r['label']} | {r['cond']} {COND_NAME[r['cond']]} | {r['keyword']} | "
                     f"{r['minutes']:.1f}分 | {r['notes'].get('reached', '')} | {chk} | {sv} | {r['session_dir'] or '―'} |")
    for r in records:
        lines += ["", f"## 試行{r['trial']}：{r['label']}（{r['cond']} {COND_NAME[r['cond']]}・{r['keyword']}）"]
        for key, q in QUESTIONS["common"] + QUESTIONS[r["cond"]]:
            lines.append(f"- {q}：{r['notes'].get(key, '')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def preflight(args, plan: list[tuple], survey: bool, env: dict) -> bool:
    """試行の前に、GPU・モデル・翻訳・ポート・空き容量などを確かめる。❌ が1つでもあれば False。"""
    print("点検")
    bad = False

    def say(mark: str, msg: str) -> None:
        nonlocal bad
        bad |= mark == "❌"
        print(f"  {mark} {msg}")

    code = ("import torch\n"
            "if not torch.cuda.is_available(): print('NG'); raise SystemExit\n"
            "f, t = torch.cuda.mem_get_info(0)\n"
            "print('OK', torch.cuda.get_device_name(0), round(f / 2**30, 1), round(t / 2**30, 1))")
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180,
                             env=env).stdout.strip().splitlines()
        last = out[-1].split() if out else ["NG"]
    except subprocess.TimeoutExpired:
        last = ["NG"]
    if last[0] != "OK":
        say("❌", "GPU が見えません（torch.cuda.is_available() が False）。コンテナの再起動・GPU の割り当てを確認")
    else:
        free, total = float(last[-2]), float(last[-1])
        name = " ".join(last[1:-2])
        say("✅" if free >= 10 else "⚠", f"GPU：{name}　空き {free:g} / {total:g} GB"
            + ("" if free >= 10 else "（ほかのプロセスが GPU を使っていないか確認）"))

    hub = Path(env.get("HF_HOME", "")) / "hub" / "models--ucsd-reach--musicldm"
    say("✅" if hub.exists() else "⚠", f"MusicLDM のモデル：{hub}"
        + ("" if hub.exists() else " がありません。初回の起動でダウンロードします（ネット接続が必要、数分）"))
    say("✅" if (ROOT / CAPTION_POOL).exists() else "❌", f"説明文のプール：{CAPTION_POOL}")

    if any(p[4] == "T" for p in plan):
        if not args.gas_url:
            say("❌", "T の翻訳：GAS の URL がありません（export GAS_TRANSLATE_URL=... か --gas_url）")
        else:
            sys.path.insert(0, str(ROOT))
            try:
                from audioldm.translate import GASTranslator
                en = GASTranslator(args.gas_url)._call("明るい曲", "ja", "en")
                say("✅", f"T の翻訳：「明るい曲」→ \"{en}\"")
            except Exception as e:  # noqa: BLE001
                say("❌", f"T の翻訳が動きません：{e}")

    say("❌" if port_in_use(args.port) else "✅",
        f"ポート {args.port}" + ("：使用中。前のサーバーを止めるか --port で変える" if port_in_use(args.port) else "：空き"))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(out_dir).free / 2 ** 30
    say("✅" if free_gb >= 5 else "⚠", f"保存先の空き容量：{free_gb:.0f} GB")
    pdir = out_dir / args.participant_id
    if any(pdir.glob("*/session_*")):
        say("⚠", f"参加者ID {args.participant_id} のデータがすでにあります。別の人なら ID を変える")
    if survey:
        try:
            import yaml
            yaml.safe_load(open(SURVEY.parent / "survey_items.yaml", encoding="utf-8"))
            say("✅", "アンケートの質問（survey_items.yaml）")
        except Exception as e:  # noqa: BLE001
            say("❌", f"アンケートの質問が読めません：{e}")
    print()
    return not bad


def run_trial(cond: str, kw: str, label: str, args, env: dict, log_path: Path, minutes: float,
              pid: str) -> tuple[float | None, Path | None, int | None]:
    """画面を起動し、終わったら Enter で止める。戻り値：(探した分, セッション, 点検の終了コード)。"""
    try:
        input("準備ができたら Enter で起動（モデルの読み込みに少しかかります）")
    except EOFError:
        pass
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(build_command(cond, kw, label, args, pid), cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    try:
        if not wait_for_port(args.port, proc, args.startup_timeout):
            print(f"❌ サーバーが立ち上がりませんでした。ログ：{log_path}")
            return None, None, None
        print(f"\n▶ 起動しました：http://localhost:{args.port}/ （参加者のタブを再読み込み）")
        print(f"  お題「{kw}」で探し、「これに決める」で最終音を確定したら、ここで Enter")
        done = threading.Event()
        start_timer(done, minutes)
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
    sdir = latest_session(Path(args.output_dir) / pid / cond)
    check_exit = None
    if sdir is not None:
        check_exit = subprocess.run([sys.executable, str(CHECKER), str(sdir)], cwd=ROOT).returncode
    else:
        print("⚠️  セッションのフォルダが見つかりません（何も生成しなかった？）")
    return elapsed, sdir, check_exit


def make_plan(order: str, keywords: list[str], only: str | None) -> list[tuple]:
    """(試行番号, お題番号, お題, 方法名, 条件) の並び。方法名はどのお題でも同じ（方法1＝order[0]）。"""
    plan = []
    for b, kw in enumerate(keywords, 1):
        for i, cond in enumerate(order, 1):
            plan.append((len(plan) + 1, b, kw, f"方法{i}", cond))
    return [p for p in plan if only is None or p[4] == only]


def survey_command(stage: str, args) -> list[str]:
    return [sys.executable, str(SURVEY), "--pid_dir", str(Path(args.output_dir) / args.participant_id),
            "--order", args.order, "--keywords", ",".join(args.keywords), "--stage", stage,
            "--port", str(args.port)]


def run_survey(stage: str, title: str, args, env, log_dir: Path) -> bool | None:
    """アンケートの1段階を同じポートで開き、保存されるまで待つ。戻り値：保存できたか（飛ばしたら False）。"""
    saved = Path(args.output_dir) / args.participant_id / "survey" / f"{stage}.json"
    while True:
        t0 = time.time()
        with open(log_dir / f"survey_{stage}.log", "w", encoding="utf-8") as log:
            proc = subprocess.Popen(survey_command(stage, args), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_for_port(args.port, proc, 120):
                print(f"❌ アンケートの画面が立ち上がりませんでした。ログ：{log_dir / f'survey_{stage}.log'}")
                return False
            print(f"\n📝 アンケート「{title}」を開きました。参加者のタブを再読み込みしてください"
                  f"（http://localhost:{args.port}/）")
            print("   参加者が「回答を保存する」を押したら、ここで Enter")
            try:
                input()
            except EOFError:
                pass
        finally:
            stop(proc)
        if saved.exists() and saved.stat().st_mtime >= t0:
            print("   ✅ 保存を確認しました")
            return True
        try:
            ans = input("   ⚠ 回答が保存されていません。もう一度開く [Enter] / 飛ばす [s]: ").strip().lower()
        except EOFError:
            ans = "s"
        if ans == "s":
            return False


def main() -> int:
    ap = argparse.ArgumentParser(description="P・N・T を本番と同じ設定・同じ流れで行う")
    ap.add_argument("--order", default="PNT", help="方法の順番（P/N/T の並べ替え。既定 PNT）。どのお題でも同じ")
    ap.add_argument("--keywords", default="元気の出る曲,しっとりする曲",
                    help="お題（実施順、カンマ区切り）。1つにすると 1 人 3 試行の形")
    ap.add_argument("--only", choices=["P", "N", "T"], help="この方法だけ行う（確認用）")
    ap.add_argument("--participant_id", default=f"SELF_{datetime.now():%Y%m%d_%H%M}")
    ap.add_argument("--output_dir", default="./output/iec_self_trial")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--anchor_follow", type=float, default=0.6)
    ap.add_argument("--minutes", type=float, default=5.0, help="1 試行の上限（知らせるだけ。打ち切りは実験者）")
    ap.add_argument("--no_survey", action="store_true", help="アンケートを開かない")
    ap.add_argument("--practice", action="store_true",
                    help="本番の前に練習をする（文字で書く方法 → 選ぶ方法。参加者ID_practice に保存）")
    ap.add_argument("--practice_keyword", default="かっこいい曲", help="練習のお題（本番に出ないもの）")
    ap.add_argument("--practice_minutes", type=float, default=3.0, help="練習 1 回の目安（知らせるだけ）")
    ap.add_argument("--practice_cond", choices=["P", "N"], default="P",
                    help="選ぶ方法の練習に使う条件（画面は P・N で同じ）")
    ap.add_argument("--check", action="store_true", help="点検だけして終わる")
    ap.add_argument("--gas_url", default=os.environ.get("GAS_TRANSLATE_URL"))
    ap.add_argument("--startup_timeout", type=float, default=600.0, help="モデル読み込みの待ち時間（秒）")
    ap.add_argument("--dry_run", action="store_true", help="起動コマンドを表示するだけ")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # 点検スクリプトの出力と順番が入れ替わらないように

    order = args.order.upper()
    if sorted(order) != ["N", "P", "T"]:
        ap.error("--order は P・N・T を1回ずつ並べてください（例: PNT, NTP）")
    args.order = order
    args.keywords = [k.strip() for k in args.keywords.split(",") if k.strip()]
    if not args.keywords or len(set(args.keywords)) != len(args.keywords):
        ap.error("--keywords は1つ以上、重複なしで")

    plan = make_plan(order, args.keywords, args.only)
    survey = not args.no_survey
    full = args.only is None   # 全試行を行うときだけ、事前・聴き比べ・全体を開く

    print(f"参加者ID：{args.participant_id}　保存先：{args.output_dir}/{args.participant_id}/")
    print(f"方法の順番：{order}（方法1＝{order[0]}、方法2＝{order[1]}、方法3＝{order[2]}）　上限 {args.minutes:g} 分")
    for k, b, kw, label, cond in plan:
        print(f"  試行{k}：{label}（{cond} {COND_NAME[cond]}）　お題「{kw}」")
    print(f"  アンケート：{'あり（試行の合間に同じポートで開く）' if survey else 'なし'}")

    if args.practice:
        print(f"  練習：文字で書く方法（T）→ 選ぶ方法（{args.practice_cond}）　お題「{args.practice_keyword}」"
              f"　各 {args.practice_minutes:g} 分目安　保存先 {args.participant_id}_practice/")
    print()

    if args.dry_run:
        for k, b, kw, label, cond in plan:
            print(f"[試行{k} / {label} / {cond}]\n  " + " ".join(build_command(cond, kw, label, args)) + "\n")
        if survey:
            print("[アンケート（例：試行1の後）]\n  " + " ".join(survey_command("trial1", args)) + "\n")
        return 0

    env = dict(os.environ)
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    env.setdefault("HF_HOME", "/tmp/huggingface_cache")

    check_plan = plan + ([(0, 0, args.practice_keyword, "練習", "T")] if args.practice else [])
    if not preflight(args, check_plan, survey, env):
        print("❌ 点検で問題が見つかりました。直してから始めてください。")
        print("   （T を飛ばすなら --only P / --only N。品質の低いローカル翻訳には切り替えません）")
        return 1
    if args.check:
        print("✅ 点検は通りました（--check のため、ここで終わります）")
        return 0

    summary = Path(args.output_dir) / args.participant_id / "trial_summary.md"
    summary.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []

    if survey and full:
        run_survey("pre", "事前アンケート", args, env, summary.parent)

    if args.practice:
        ppid = f"{args.participant_id}_practice"
        (Path(args.output_dir) / ppid).mkdir(parents=True, exist_ok=True)
        for cond, what in (("T", "文字で書く方法"), (args.practice_cond, "選ぶ方法")):
            print("=" * 64)
            print(f"練習：{what}（{cond}）　お題「{args.practice_keyword}」")
            print("=" * 64)
            run_trial(cond, args.practice_keyword, "練習", args, env,
                      summary.parent / f"server_practice_{cond}.log", args.practice_minutes, ppid)

    for idx, (k, b, kw, label, cond) in enumerate(plan):
        print("=" * 64)
        print(f"試行{k}：{label}（{cond}：{COND_NAME[cond]}）　お題「{kw}」　[{idx + 1}/{len(plan)}]")
        print("=" * 64)
        elapsed, sdir, check_exit = run_trial(cond, kw, label, args, env,
                                              summary.parent / f"server_trial{k}_{cond}.log", args.minutes,
                                              args.participant_id)
        if elapsed is None:
            return 1

        saved = None
        if survey:
            saved = run_survey(f"trial{k}", f"試行{k}の後", args, env, summary.parent)

        print("\n実験者のメモ（空欄のまま Enter でも可）")
        notes = ask(QUESTIONS["common"] + QUESTIONS[cond])
        records.append(dict(trial=k, block=b, cond=cond, keyword=kw, label=label, minutes=round(elapsed, 2),
                            session_dir=str(sdir) if sdir else None, check_exit=check_exit,
                            survey_saved=saved, notes=notes))
        write_summary(summary, args, records)  # 途中で止めても残るよう毎回書く

        last_of_block = idx + 1 == len(plan) or plan[idx + 1][1] != b
        if survey and full and last_of_block:
            run_survey(f"block{b}", f"「{kw}」の3つの音の聴き比べ", args, env, summary.parent)
        print()

    if survey and full:
        run_survey("overall", "全体", args, env, summary.parent)
    print(f"記録：{summary}")
    if survey:
        print(f"アンケート：{summary.parent / 'survey'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
