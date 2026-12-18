#!/usr/bin/env python3
"""P・N・T の3方法を、本番と同じ設定・同じ流れで行う（自己試行・パイロット用）。

実験の流れ（2026-11-17 ゼミで変更）：お題ごとに3方法を行う。方法の順番（--order）はどのお題でも同じ。
  事前アンケート →（練習）
  お題1：試行1（方法1）→ アンケート → 試行2（方法2）→ アンケート → 試行3（方法3）→ アンケート → 3つの音の聴き比べ
  お題2：試行4〜6 → 同上
  全体のアンケート → 終わりの画面
お題を1つにすれば（--keywords 楽しい曲）、1人3試行の形になる。

進行は自動（2026-11-21）：
  - 実験用の画面とアンケートを、**同じポート**で1つずつ起動し直す。参加者のタブは自分で
    次の画面に切り替わる（audioldm/stage_follow.py。再読み込みを頼まなくてよい）
  - 参加者が「これに決める」を押したら試行を終え、アンケートで「回答を保存する」を押したら次へ進む
  - 実験者は Enter を押さない（押しても何も起きない）。ターミナルで使うのは次の2つだけ：
      next  … いまの段階を打ち切って次へ（決められないまま時間が過ぎた、アンケートを飛ばす など）
      quit  … 中断する（Ctrl+C でも同じ）。続きは --resume で再開できる
  - どこまで終わったかを <参加者>/progress.json に残す。途中で落ちても --resume で続きから
  - 最低時間（--min_minutes、既定 0.5 分＝30 秒）までは、画面が「これに決める」を受け付けない（3方法で同じ）。
    6 個を一通り聴かずに決めるのを防ぐだけ（2026-11-23：3 分では、余った時間が引き直しに使われるだけだった）
  - 上限（--minutes）を過ぎたら、画面の下に「時間になりました」の帯を出す（打ち切りはしない）。
    ターミナルにも、上限の 1 分前と上限で知らせる（時間は参加者が最初に操作したときから測る）
  - 試行の後に check_session_log.py で保存データを点検する
  - 次の段階の画面は、いまの段階の間に前もって起動しておく（2026-12-18。--defer_launch）。
    モデルの読み込みまで済ませてポートを開けずに待たせ、いまの画面を止めたら合図で開ける。
    切り替えは試行の画面で約 8 秒 → 1 秒、アンケートで約 3 秒 → 1 秒になる。ポートは同じ 1 つのまま
始める前に、GPU が見えるか・モデル・翻訳・ポート・空き容量を点検する（❌ があれば始めない）。
--practice を付けると、本番の前に練習（文字で書く方法 → 選ぶ方法）をする。練習のログは
<参加者ID>_practice/ に分けて保存し、本番の集計に混ぜない。
--notes を付けると、試行ごとに実験者のふりかえりの問いを聞く（自己試行用。参加者がいるときは付けない）。

使用例:
  # T 条件の翻訳に GAS の URL が要る。local/gas_url.txt に1行で書いておけば毎回の export は要らない
  # （export GAS_TRANSLATE_URL=... や --gas_url を渡せば、そちらが優先）

  # 本番と同じ形（点検 → 事前アンケート → 練習 → 6試行 → 全体）
  python scripts/run_self_trial.py --order NTP --participant_id PILOT01 --output_dir ./output/iec_pilot --practice
  # 途中で止まったとき：同じ指定に --resume を足す
  python scripts/run_self_trial.py --order NTP --participant_id PILOT01 --output_dir ./output/iec_pilot --practice --resume

  # 点検だけ（GPU・モデル・翻訳・ポート・空き容量）
  python scripts/run_self_trial.py --check

  # お題を1つだけ（1人3試行） / アンケートなし / 1方法だけ / 起動コマンドの確認だけ
  python scripts/run_self_trial.py --keywords 悲しい曲
  python scripts/run_self_trial.py --no_survey
  python scripts/run_self_trial.py --only T --no_survey
  python scripts/run_self_trial.py --dry_run

保存先は本番（output/iec_user_study）と分けて output/iec_self_trial/<participant_id>/ に置く。
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# 点検で audioldm（→ librosa → numba）を読み込むので、この処理自身にも設定しておく。
# 未設定だと numba が site-packages にキャッシュを書こうとして失敗する。
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("HF_HOME", "/tmp/huggingface_cache")

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "scripts" / "launch_iec_demo.py"
CHECKER = ROOT / "scripts" / "check_session_log.py"
SURVEY = ROOT / "scripts" / "study_survey.py"
CAPTION_POOL = "scripts/outputs/semantic_pool/semantic_pool_captions.json"

COND_NAME = {"P": "提案", "N": "選択非反映", "T": "テキスト手打ち"}
FINAL_ACTIONS = ("iec_final", "text_baseline_final")
# 決めた・保存した後、画面の「そのままお待ちください」を見せてから止める
# （2026-12-18 に 2.5 → 1.0 秒。本実験を 45 分に縮めるため。次の画面は前もって用意してあるので、すぐ切り替わる）
LINGER_SEC = 1.0

# 条件ごとのふりかえりの問い（--notes のときだけ聞く。自己試行用）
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


class Quit(Exception):
    """実験者が quit / Ctrl+C で中断した。"""


# ---------------------------------------------------------------- ターミナルの入力

class Commands:
    """ターミナルの入力を別スレッドで読み、next / quit だけを拾う。

    空の行（Enter の押しすぎ）や知らない語は無視する。input() で止まって待つ場所をなくし、
    うっかり押した Enter が次の段階に持ち越されて飛ばしてしまう、ということを起こさない。
    """

    def __init__(self) -> None:
        self.q: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in sys.stdin:
            self.q.put(line.strip())
        self.q.put("__eof__")

    def drain(self) -> None:
        """前の段階で打たれたものを捨てる（quit だけは生かす）。"""
        while True:
            try:
                c = self.q.get_nowait()
            except queue.Empty:
                return
            if c.lower() in ("quit", "q"):
                raise Quit

    def poll(self) -> str | None:
        """next / quit が来ていれば返す。それ以外は捨てる。"""
        while True:
            try:
                c = self.q.get_nowait().lower()
            except queue.Empty:
                return None
            if c in ("quit", "q"):
                raise Quit
            if c == "next":
                return "next"
            if c and c != "__eof__":
                print("   （使える入力は next［次へ］と quit［中断］だけです）", flush=True)

    def line(self, prompt: str) -> str:
        """1行読む（--notes の問い用）。"""
        print(prompt, end="", flush=True)
        c = self.q.get()
        if c.lower() in ("quit", "q"):
            raise Quit
        return "" if c == "__eof__" else c


# ---------------------------------------------------------------- 起動・停止

def fmt_minutes(m: float) -> str:
    """0.5 → 「30秒」、3 → 「3分」、1.5 → 「1分30秒」。"""
    sec = int(round(m * 60))
    mm, ss = divmod(sec, 60)
    return (f"{mm}分" if mm else "") + (f"{ss}秒" if ss or not mm else "")


def read_gas_url_file() -> str | None:
    """local/gas_url.txt（git に入らない）の最初の行を読む。audioldm.translate.read_gas_url_file と同じ。
    ここで audioldm を import すると起動が重くなるので、同じことを書いておく。"""
    try:
        for line in (ROOT / "local" / "gas_url.txt").read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                return line.strip()
    except OSError:
        pass
    return None

# P・N で、右へ進むたびに続けて「次の候補を出す」を押す回数の下限（audioldm/study_ui.py の MIN_RIGHT_STEPS と同じ。
# ここで audioldm を import すると起動が重くなるので、値を書いて画面に渡す）
MIN_RIGHT_STEPS = 2


def right_steps_reached(log: list[dict], need: int = MIN_RIGHT_STEPS) -> bool:
    """右へ進んでから続けて need 回「次の候補を出す」を押した区間があるか（画面が決めるのを許すか）。"""
    run = None
    for e in log:
        act = e.get("action")
        if act == "seed_selection_choice":
            run = 0
        elif act == "evolve" and run is not None:
            run += 1
            if run >= need:
                return True
        # study_v15 から「← 初期値を引き直す」では区間を切らない（左で選ばずに右を続けられる。画面の数え方と同じ）
        elif act in ("initialization", "seed_selection"):
            run = None
    return False


def build_command(cond: str, keyword: str, label: str, args, pid: str | None = None,
                  min_minutes: float | None = None, limit_minutes: float | None = None,
                  trial_label: str | None = None) -> list[str]:
    min_minutes = args.min_minutes if min_minutes is None else min_minutes
    limit_minutes = args.minutes if limit_minutes is None else limit_minutes
    cmd = [sys.executable, str(LAUNCHER), "--backend", "musicldm",
           "--port", str(args.port), "--present_seconds", "5.12",
           "--min_search_seconds", f"{min_minutes * 60:g}",
           "--limit_seconds", f"{limit_minutes * 60:g}",
           "--task_keyword", keyword, "--method_label", label,
           "--participant_id", pid or args.participant_id, "--condition", cond,
           "--order", args.order, "--output_dir", args.output_dir]
    if trial_label:
        cmd += ["--trial_label", trial_label]
    if cond in ("P", "N"):
        cmd += ["--mode", "two_axis", "--semantic_pool", CAPTION_POOL, "--min_right_steps", str(MIN_RIGHT_STEPS),
                "--injection_band=0.2,0.7",  # 帯は付録 A.8（2026-12-14）。下端が負になるときは = で書く
                "--anchor_follow", str(args.anchor_follow)]
        if cond == "N":
            cmd += ["--no_feedback"]
    else:
        cmd += ["--mode", "text_baseline", "--translate_backend", "gas"]
        if args.gas_url:
            cmd += ["--gas_translate_url", args.gas_url]
    return cmd


def survey_command(stage: str, args) -> list[str]:
    return [sys.executable, str(SURVEY), "--pid_dir", str(Path(args.output_dir) / args.participant_id),
            "--order", args.order, "--keywords", ",".join(args.keywords), "--stage", stage,
            "--port", str(args.port)]


def wait_for_port(port: int, proc: subprocess.Popen, timeout: float, cmds: Commands | None = None) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        if cmds is not None:
            cmds.poll()   # 読み込み中でも quit は効く
        with socket.socket() as s:
            s.settimeout(1.0)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.2)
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


def start_server(cmd: list[str], log_path: Path, env: dict, defer: bool = False) -> subprocess.Popen:
    """画面を起動する。defer=True なら --defer_launch を付け、合図（Spare.go）までポートを開けさせない。"""
    with open(log_path, "w", encoding="utf-8") as log:
        # start_new_session：ターミナルの Ctrl+C を子に直接届かせない（止めるのはこちらで行う）
        return subprocess.Popen(cmd + (["--defer_launch"] if defer else []), cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                stdin=subprocess.PIPE if defer else None, text=defer or None)


class Spare:
    """次の段階のために前もって起動し、ポートを開けずに合図を待たせている画面（2026-12-18）。

    試行の画面はモデルの読み込みと画面づくりまで、アンケートは読み込みまで済ませておく
    （アンケートの画面は合図の後に作るので、直前の試行の結果も読める）。
    試行の画面は起動の時点でセッションのフォルダを作るので、その前のフォルダの一覧を before に控える。
    """

    def __init__(self, name: str, cmd: list[str], log_path: Path, env: dict, cond_dir: Path | None = None):
        self.name, self.log_path, self.cond_dir = name, log_path, cond_dir
        self.before = sessions(cond_dir) if cond_dir is not None else set()
        self.proc = start_server(cmd, log_path, env, defer=True)
        self.sent = False

    def go(self) -> bool:
        """ポートを開けさせる。前もって起動した画面が落ちていたら False（呼んだ側が起動し直す）。"""
        if self.proc.poll() is not None:
            return False
        try:
            self.proc.stdin.write("go\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return False
        self.sent = True
        return True

    def discard(self) -> None:
        """使わずに捨てる（中断したとき・落ちていたとき）。合図を送る前なら参加者は一度も見ていないので、
        この画面が作った空のセッションのフォルダ（操作の記録がないもの）も消す。"""
        if self.proc.poll() is None and not self.sent:
            try:
                self.proc.stdin.close()      # 合図を待っている画面は、標準入力が閉じると自分で終わる
                self.proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        stop(self.proc)
        if self.sent or self.cond_dir is None:
            return
        for d in sessions(self.cond_dir) - self.before:
            if not read_log(d):
                shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- セッションのログ

def sessions(cond_dir: Path) -> set[Path]:
    return {p for p in cond_dir.glob("session_*") if p.is_dir()}


def read_log(sdir: Path | None) -> list[dict]:
    if sdir is None:
        return []
    try:
        data = json.loads((sdir / "interaction_log.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):   # 書いている途中に読んだ場合も含む
        return []
    return data if isinstance(data, list) else []


def first_action_time(log: list[dict]) -> datetime | None:
    """参加者が最初に操作した時刻（候補を出す・生成）。再生は生成の後にしか起きない。"""
    for e in log:
        if e.get("action") != "play" and e.get("timestamp"):
            try:
                return datetime.fromisoformat(e["timestamp"])
            except ValueError:
                return None
    return None


def decided(log: list[dict]) -> bool:
    return any(e.get("action") in FINAL_ACTIONS for e in log)


# ---------------------------------------------------------------- 記録

def write_summary(path: Path, args, records: list[dict]) -> None:
    lines = [f"# 試行の記録（{args.participant_id}）", "",
             f"- 日時：{datetime.now():%Y-%m-%d %H:%M}",
             f"- 方法の順番：{args.order}　お題：{'・'.join(args.keywords)}　追随：{args.anchor_follow}"
             f"　上限：{args.minutes:g}分", "",
             "| 試行 | 方法名 | 条件 | お題 | 探した時間 | 決めたか | 点検 | アンケート | セッション |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        chk = {0: "✅", None: "―"}.get(r["check_exit"], "❌ あり")
        sv = {True: "✅", False: "❌ 未保存", None: "―"}[r.get("survey_saved")]
        mins = f"{r['minutes']:.1f}分" if r.get("minutes") is not None else "―"
        dec = "✅" if r.get("decided") else "❌ 打ち切り"
        lines.append(f"| {r['trial']} | {r['label']} | {r['cond']} {COND_NAME[r['cond']]} | {r['keyword']} | "
                     f"{mins} | {dec} | {chk} | {sv} | {r['session_dir'] or '―'} |")
    if any(r.get("notes") for r in records):
        for r in records:
            lines += ["", f"## 試行{r['trial']}：{r['label']}（{r['cond']} {COND_NAME[r['cond']]}・{r['keyword']}）"]
            for key, q in QUESTIONS["common"] + QUESTIONS[r["cond"]]:
                lines.append(f"- {q}：{(r.get('notes') or {}).get(key, '')}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


class Progress:
    """どの段階まで終わったか（<参加者>/progress.json）。--resume で続きから始めるのに使う。"""

    def __init__(self, path: Path, args):
        self.path = path
        self.data = {"participant_id": args.participant_id, "order": args.order, "keywords": args.keywords,
                     "practice": bool(args.practice), "only": args.only, "survey": not args.no_survey,
                     "done": [], "records": [], "updated": None}

    def load(self) -> list[str]:
        """保存されたものを読む。今回の指定と食い違う点があれば、その説明を返す。"""
        old = json.loads(self.path.read_text(encoding="utf-8"))
        diff = [f"{k}：前回 {old.get(k)!r} ／ 今回 {self.data[k]!r}"
                for k in ("order", "keywords", "practice", "only", "survey") if old.get(k) != self.data[k]]
        self.data["done"], self.data["records"] = old.get("done", []), old.get("records", [])
        return diff

    def is_done(self, step: str) -> bool:
        return step in self.data["done"]

    def mark(self, step: str) -> None:
        if step not in self.data["done"]:
            self.data["done"].append(step)
        self.save()

    def save(self) -> None:
        self.data["updated"] = datetime.now().isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- 点検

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
            say("❌", "T の翻訳：GAS の URL がありません（local/gas_url.txt に書くか、export GAS_TRANSLATE_URL=...）")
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
    prog = pdir / "progress.json"
    if args.resume:
        say("✅" if prog.exists() else "❌",
            f"続きから：{prog}" + ("" if prog.exists() else " がありません（--resume を外して最初から）"))
    elif prog.exists():
        say("❌", f"参加者ID {args.participant_id} の進み具合がすでにあります。続きからなら --resume、別の人なら ID を変える")
    elif any(pdir.glob("*/session_*")):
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


# ---------------------------------------------------------------- 試行・アンケート

def trial_command(cond: str, kw: str, label: str, args, pid: str, min_minutes: float, minutes: float,
                  show_limit: bool, trial_label: str | None) -> list[str]:
    return build_command(cond, kw, label, args, pid, min_minutes, minutes if show_limit else 0.0, trial_label)


def open_stage(spare: Spare | None, cmd: list[str], log_path: Path, env: dict,
               cond_dir: Path | None = None) -> tuple[subprocess.Popen, set]:
    """前もって用意した画面があれば合図で開け、なければ（落ちていたら）その場で起動する。
    戻り値：(プロセス, 起動前のセッションのフォルダの一覧)"""
    if spare is not None:
        if spare.go():
            print("  前もって用意した画面を開きます（参加者のタブは自動で切り替わります）")
            return spare.proc, spare.before
        print(f"  ⚠ 前もって用意した画面が落ちていました（ログ：{spare.log_path}）。起動し直します")
        spare.discard()
    print("  画面を起動しています（読み込みに少しかかります。参加者のタブは自動で切り替わります）")
    before = sessions(cond_dir) if cond_dir is not None else set()
    return start_server(cmd, log_path, env), before


def practice_marks(minutes: float) -> list[tuple[float, str]]:
    """練習でターミナルに出す知らせ（台本 §3.3）。目安を過ぎたら、手引きで残りの行を指す。
    その 1 分後に、練習を終えてもらう文の時刻を知らせる。「残り1分です」は練習では読まないので出さない（2026-12-18）。"""
    return [(minutes * 60, f"{minutes:g}分たちました（練習の目安）。手引きの「操作の流れ」で終わっていない行があれば、"
                           "その行を指す（台本 §3.3）"),
            ((minutes + 1) * 60, f"{minutes + 1:g}分たちました（台本 §3.3 の、練習を終えてもらう文）")]


def run_trial(cond: str, kw: str, label: str, args, env: dict, log_path: Path, minutes: float,
              pid: str, cmds: Commands, min_minutes: float = 0.0, show_limit: bool = True,
              trial_label: str | None = None, spare: Spare | None = None,
              on_ready=None, practice: bool = False) -> dict:
    """画面を開き、参加者が「これに決める」を押すまで待って止める。

    spare：前もって起動しておいた、この試行の画面（なければその場で起動する）。
    on_ready：画面が開いた後に 1 回呼ぶ（次の段階の画面を前もって起動するのに使う）。
    practice：練習。ターミナルの知らせを練習のもの（practice_marks）にする。
    戻り値：{ok, decided, minutes, session_dir, check_exit}。ok=False は画面が落ちた・立ち上がらなかった。
    """
    cond_dir = Path(args.output_dir) / pid / cond
    cmds.drain()
    proc, before = open_stage(spare, trial_command(cond, kw, label, args, pid, min_minutes, minutes,
                                                   show_limit, trial_label), log_path, env, cond_dir)
    res = {"ok": False, "decided": False, "minutes": None, "session_dir": None, "check_exit": None}
    try:
        if not wait_for_port(args.port, proc, args.startup_timeout, cmds):
            print(f"❌ 画面が立ち上がりませんでした。ログ：{log_path}")
            return res
        print(f"▶ 起動しました（http://localhost:{args.port}/）。教示を読んでください。")
        print("  参加者が「これに決める」を押すと、自動でアンケートに進みます。"
              "（打ち切るときは next、中断は quit）")
        sdir, t_first, warned = None, None, 0
        # セッションのフォルダは画面を作った時点でできている。次の段階を前もって起動する前に、この試行のものを決めておく
        # （--only などで次も同じ条件のとき、次の画面が作るフォルダと取り違えないため）
        new = sessions(cond_dir) - before
        sdir = max(new, key=lambda p: p.stat().st_mtime) if new else None
        if on_ready is not None:
            on_ready()
        steps_told = cond not in ("P", "N")
        if practice:
            marks = practice_marks(minutes)
        else:
            marks = [(max(0.0, minutes - 1) * 60, f"残り1分です（{max(0.0, minutes - 1):g}分経過）"),
                     (minutes * 60, f"時間になりました（{minutes:g}分）。"
                      + ("画面の下に知らせを出しました。決まらなければ声をかける" if show_limit
                         else "「残した音」から1つ決めてもらう"))]
        if 0 < min_minutes < minutes:
            marks.append((min_minutes * 60, f"{fmt_minutes(min_minutes)}たちました（時間の上では決められます"
                                             + ("。右で2回進めるまでは決められない）" if cond in ("P", "N") else "）")))
        marks.sort()
        while True:
            if proc.poll() is not None:
                print(f"\n❌ 画面が止まりました（終了コード {proc.returncode}）。ログ：{log_path}")
                return res
            if sdir is None:
                new = sessions(cond_dir) - before
                sdir = max(new, key=lambda p: p.stat().st_mtime) if new else None
            log = read_log(sdir)
            if t_first is None:
                t_first = first_action_time(log)
                if t_first is not None:
                    print(f"  ⏱ 探し始めました（{t_first:%H:%M:%S}）", flush=True)
            if t_first is not None:
                el = (datetime.now() - t_first).total_seconds()
                while warned < len(marks) and el >= marks[warned][0]:
                    print(f"\n⏱  {marks[warned][1]}", flush=True)
                    if marks[warned][0] == minutes * 60 and not steps_told and not practice:
                        print(f"   ⚠ まだ右で{MIN_RIGHT_STEPS}回続けて進めていないので、決められません。"
                              "台本 §4.2 の文を読む", flush=True)
                    warned += 1
            if not steps_told and right_steps_reached(log):
                steps_told = True
                print(f"  ⏱ 右で{MIN_RIGHT_STEPS}回続けて進めました（ここから「初期値を引き直す」と「決める」が使えます）",
                      flush=True)
            if decided(log):
                res["decided"] = True
                break
            if cmds.poll() == "next":
                print("  ⏭ 実験者が打ち切りました（最終音は決まっていません）")
                break
            time.sleep(0.5)
        t_end = datetime.now()
        if t_first is not None:
            res["minutes"] = round((t_end - t_first).total_seconds() / 60, 2)
        res["ok"] = True
        time.sleep(LINGER_SEC if res["decided"] else 0)
    finally:
        stop(proc)
    sdir = sdir or (max(sessions(cond_dir) - before, key=lambda p: p.stat().st_mtime, default=None))
    res["session_dir"] = str(sdir) if sdir else None
    print(f"■ 終了：探した時間 {res['minutes'] if res['minutes'] is not None else '―'} 分\n")
    if sdir is not None:
        res["check_exit"] = subprocess.run([sys.executable, str(CHECKER), str(sdir)], cwd=ROOT).returncode
    else:
        print("⚠️  セッションのフォルダが見つかりません（何も生成しなかった？）")
    return res


def run_survey(stage: str, title: str, args, env, log_dir: Path, cmds: Commands,
               spare: Spare | None = None, on_ready=None) -> bool:
    """アンケートの1段階を同じポートで開き、保存されたら閉じる。戻り値：保存できたか（next で飛ばしたら False）。

    spare・on_ready は run_trial と同じ（前もって起動した画面と、開いた後に 1 回呼ぶもの）。
    """
    saved = Path(args.output_dir) / args.participant_id / "survey" / f"{stage}.json"
    cmds.drain()
    for attempt in range(1, 4):
        t0 = time.time()
        log_path = log_dir / f"survey_{stage}.log"
        proc, _ = open_stage(spare if attempt == 1 else None, survey_command(stage, args), log_path, env)
        try:
            if not wait_for_port(args.port, proc, 120, cmds):
                print(f"❌ アンケートの画面が立ち上がりませんでした。ログ：{log_path}")
                continue
            print(f"📝 アンケート「{title}」を出しました。保存されると自動で次へ進みます（飛ばすときは next）")
            if on_ready is not None:
                on_ready()
                on_ready = None
            while True:
                if saved.exists() and saved.stat().st_mtime >= t0:
                    print("   ✅ 保存を確認しました")
                    time.sleep(LINGER_SEC)
                    return True
                if proc.poll() is not None:
                    print(f"   ❌ アンケートの画面が止まりました。もう一度開きます（{attempt}/3）。ログ：{log_path}")
                    break
                if cmds.poll() == "next":
                    print("   ⏭ 飛ばしました（保存なし）")
                    return False
                time.sleep(0.5)
        finally:
            stop(proc)
    print("   ❌ 3回開き直しても保存できませんでした。飛ばして先へ進みます")
    return False


def show_end(args, env, log_dir: Path, cmds: Commands, spare: Spare | None = None) -> None:
    """終わりの画面を出しておく（タブが「準備しています」のまま残らないように）。quit / Ctrl+C で閉じる。"""
    proc, _ = open_stage(spare, survey_command("done", args), log_dir / "survey_done.log", env)
    try:
        if wait_for_port(args.port, proc, 60, cmds):
            print("🏁 終わりの画面を出しました。インタビューが終わったら quit（または Ctrl+C）で閉じます")
            while proc.poll() is None:
                cmds.poll()   # quit で Quit が飛ぶ
                time.sleep(0.5)
    except (Quit, KeyboardInterrupt):
        pass
    finally:
        stop(proc)
        print("閉じました。")


def trial_label(k: int, args) -> str:
    """画面の見出しに出す試行の番号（例「試行 1/6」）。--only で一部だけ行うときも、全体の何番目かで数える。"""
    return f"試行 {k}/{len(args.order) * len(args.keywords)}"


def make_plan(order: str, keywords: list[str], only: str | None) -> list[tuple]:
    """(試行番号, お題番号, お題, 方法名, 条件) の並び。方法名はどのお題でも同じ（方法1＝order[0]）。"""
    plan = []
    for b, kw in enumerate(keywords, 1):
        for i, cond in enumerate(order, 1):
            plan.append((len(plan) + 1, b, kw, f"方法{i}", cond))
    return [p for p in plan if only is None or p[4] == only]


# ---------------------------------------------------------------- 本体

def main() -> int:
    ap = argparse.ArgumentParser(description="P・N・T を本番と同じ設定・同じ流れで行う")
    ap.add_argument("--order", default="PNT", help="方法の順番（P/N/T の並べ替え。既定 PNT）。どのお題でも同じ")
    ap.add_argument("--keywords", default="楽しい曲,悲しい曲",   # 2026-12-15 ゼミ (11) で本実験のお題を変えた
                    help="お題（実施順、カンマ区切り）。1つにすると 1 人 3 試行の形")
    ap.add_argument("--only", choices=["P", "N", "T"], help="この方法だけ行う（確認用）")
    ap.add_argument("--participant_id", default=f"SELF_{datetime.now():%Y%m%d_%H%M}")
    ap.add_argument("--output_dir", default="./output/iec_self_trial")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--anchor_follow", type=float, default=0.6)
    ap.add_argument("--minutes", type=float, default=5.0, help="1 試行の上限（知らせるだけ。打ち切りは実験者）")
    ap.add_argument("--min_minutes", type=float, default=0.5,
                    help="最低時間。最初の操作からこの時間までは「これに決める」を受け付けない（練習にはかけない）")
    ap.add_argument("--no_survey", action="store_true", help="アンケートを開かない")
    ap.add_argument("--practice", action="store_true",
                    help="本番の前に練習をする（文字で書く方法 → 選ぶ方法。参加者ID_practice に保存）")
    ap.add_argument("--practice_keyword", default="かっこいい曲", help="練習のお題（本番に出ないもの）")
    # 2026-12-18：3 → 2 分（本人の決定。全体を 45 分に近づける。手引きは前もって Slack で送る）
    ap.add_argument("--practice_minutes", type=float, default=2.0, help="練習 1 回の目安（知らせるだけ）")
    ap.add_argument("--practice_cond", choices=["P", "N"], default="P",
                    help="選ぶ方法の練習に使う条件（画面は P・N で同じ）")
    ap.add_argument("--resume", action="store_true", help="前回止まったところから続ける（progress.json を読む）")
    ap.add_argument("--notes", action="store_true", help="試行ごとに実験者のふりかえりを聞く（自己試行用）")
    ap.add_argument("--check", action="store_true", help="点検だけして終わる")
    ap.add_argument("--gas_url", default=os.environ.get("GAS_TRANSLATE_URL") or read_gas_url_file(),
                    help="未指定なら環境変数 GAS_TRANSLATE_URL、それも無ければ local/gas_url.txt")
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
    print(f"方法の順番：{order}（方法1＝{order[0]}、方法2＝{order[1]}、方法3＝{order[2]}）"
          f"　最低 {fmt_minutes(args.min_minutes)}・上限 {fmt_minutes(args.minutes)}")
    for k, b, kw, label, cond in plan:
        print(f"  試行{k}：{label}（{cond} {COND_NAME[cond]}）　お題「{kw}」")
    print(f"  アンケート：{'あり（試行の合間に同じポートで開く）' if survey else 'なし'}")
    if args.practice:
        print(f"  練習：文字で書く方法（T）→ 選ぶ方法（{args.practice_cond}）　お題「{args.practice_keyword}」"
              f"　各 {args.practice_minutes:g} 分目安　保存先 {args.participant_id}_practice/")
    print()

    if not 0 <= args.min_minutes <= args.minutes:
        ap.error("--min_minutes は 0 以上、--minutes 以下で")
    if args.dry_run:
        for k, b, kw, label, cond in plan:
            print(f"[試行{k} / {label} / {cond}]\n  "
                  + " ".join(build_command(cond, kw, label, args, trial_label=trial_label(k, args))) + "\n")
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

    pdir = Path(args.output_dir) / args.participant_id
    summary = pdir / "trial_summary.md"
    pdir.mkdir(parents=True, exist_ok=True)
    prog = Progress(pdir / "progress.json", args)
    if args.resume:
        diff = prog.load()
        if diff:
            print("❌ 前回と指定が違います。前回と同じ指定で --resume してください：\n   " + "\n   ".join(diff))
            return 1
        print(f"続きから始めます（終わっているもの：{'、'.join(prog.data['done']) or 'なし'}）\n")
    prog.save()
    records: list[dict] = prog.data["records"]
    cmds = Commands()

    print(f"参加者のブラウザで http://localhost:{args.port}/ を1回だけ開いてください（あとは自動で切り替わります）。")
    print("ターミナルで使うのは next（いまの段階を打ち切って次へ）と quit（中断）だけです。Enter は押さなくてよい。\n")

    def banner(text: str) -> None:
        print("=" * 64 + f"\n{text}\n" + "=" * 64)

    def remind_recording(when: str) -> None:
        """録画を始めたかを実験者に確かめさせる（2026-12-05。パイロット 1 人目で録画を忘れそうになり、
        しかも 4 分 53 秒で切れていた）。止めて待つことはしない（Commands の方針どおり）。"""
        print("\n" + "!" * 64)
        print(f"● 画面録画が動いているか確かめてください（{when}）")
        print("  パイロット 1 人目は、試行1の終わりで画面が切り替わったところで録画が止まっていた。")
        print("  OBS で、タブやウィンドウ単位ではなく、画面全体を録画する（台本 §1）")
        print("!" * 64 + "\n", flush=True)

    # 段階の並び（名前は progress.json の done と同じ）。各段階の画面は、1 つ前の段階が開いた後に前もって起動する
    stages: list[dict] = []
    spares: dict[str, Spare] = {}

    def add_survey(name: str, stage: str, title: str, after=None) -> None:
        stages.append(dict(
            name=name,
            prepare=lambda: Spare(name, survey_command(stage, args), pdir / f"survey_{stage}.log", env),
            run=lambda spare, on_ready: run_survey(stage, title, args, env, pdir, cmds, spare=spare,
                                                   on_ready=on_ready),
            after=after))

    def add_trial(name: str, cond: str, kw: str, label: str, pid: str, log_path: Path, minutes: float,
                  min_minutes: float, show_limit: bool, tlabel: str | None, run) -> None:
        stages.append(dict(
            name=name,
            prepare=lambda: Spare(name, trial_command(cond, kw, label, args, pid, min_minutes, minutes,
                                                      show_limit, tlabel),
                                  log_path, env, cond_dir=Path(args.output_dir) / pid / cond),
            run=run, after=None))

    def ask_notes(k: int, cond: str) -> None:
        rec = next((x for x in records if x["trial"] == k), None)
        if rec is None or rec.get("notes"):
            return
        print("\n実験者のふりかえり（空欄のまま Enter でも可）")
        rec["notes"] = {key: cmds.line(f"  {q}: ").strip() for key, q in QUESTIONS["common"] + QUESTIONS[cond]}
        prog.save()
        write_summary(summary, args, records)

    if survey and full:
        add_survey("pre", "pre", "事前アンケート")

    if args.practice:
        ppid = f"{args.participant_id}_practice"
        (Path(args.output_dir) / ppid).mkdir(parents=True, exist_ok=True)
        for cond, what in (("T", "文字で書く方法"), (args.practice_cond, "選ぶ方法")):
            log_path = pdir / f"server_practice_{cond}.log"

            def practice(spare, on_ready, cond=cond, what=what, log_path=log_path):
                banner(f"練習：{what}（{cond}）　お題「{args.practice_keyword}」")
                r = run_trial(cond, args.practice_keyword, "練習", args, env, log_path, args.practice_minutes,
                              ppid, cmds, min_minutes=0.0, show_limit=False, spare=spare, on_ready=on_ready,
                              practice=True)
                if not r["ok"]:
                    raise RuntimeError("練習の画面が止まりました")
            add_trial(f"practice_{cond}", cond, args.practice_keyword, "練習", ppid, log_path,
                      args.practice_minutes, 0.0, False, None, practice)

    for idx, (k, b, kw, label, cond) in enumerate(plan):
        log_path = pdir / f"server_trial{k}_{cond}.log"

        def trial(spare, on_ready, k=k, b=b, kw=kw, label=label, cond=cond, idx=idx, log_path=log_path):
            if idx == 0:
                remind_recording("試行1の前")
            banner(f"試行{k}：{label}（{cond}：{COND_NAME[cond]}）　お題「{kw}」　[{idx + 1}/{len(plan)}]")
            r = run_trial(cond, kw, label, args, env, log_path, args.minutes, args.participant_id, cmds,
                          min_minutes=args.min_minutes, trial_label=trial_label(k, args),
                          spare=spare, on_ready=on_ready)
            if not r["ok"]:
                raise RuntimeError(f"試行{k}の画面が止まりました")
            records[:] = [x for x in records if x["trial"] != k]   # やり直した試行は新しいほうを残す
            records.append(dict(trial=k, block=b, cond=cond, keyword=kw, label=label,
                                minutes=r["minutes"], decided=r["decided"], session_dir=r["session_dir"],
                                check_exit=r["check_exit"], survey_saved=None, notes={}))
            records.sort(key=lambda x: x["trial"])
            prog.save()
            write_summary(summary, args, records)
        add_trial(f"trial{k}", cond, kw, label, args.participant_id, log_path, args.minutes,
                  args.min_minutes, True, trial_label(k, args), trial)
        notes = (lambda k=k, cond=cond: ask_notes(k, cond)) if args.notes else None
        if survey:
            def survey_after(k=k, notes=notes):
                if notes:
                    notes()
            add_survey(f"survey_trial{k}", f"trial{k}", f"試行{k}の後", after=survey_after)
        elif notes:
            stages[-1]["after"] = notes

        last_of_block = idx + 1 == len(plan) or plan[idx + 1][1] != b
        if survey and full and last_of_block:
            add_survey(f"block{b}", f"block{b}", f"「{kw}」の3つの音の聴き比べ")

    if survey and full:
        add_survey("overall", "overall", "全体")
    stages.append(dict(name="done", prepare=lambda: Spare("done", survey_command("done", args),
                                                          pdir / "survey_done.log", env),
                       run=None, after=None))

    def prepare_after(i: int) -> None:
        """i 番目の段階が開いた後に、次にまだ終わっていない段階の画面を前もって起動する。"""
        for s in stages[i + 1:]:
            if s["name"] != "done" and prog.is_done(s["name"]):
                continue
            if s["name"] not in spares:
                spares[s["name"]] = s["prepare"]()
            return

    def discard_spares() -> None:
        for sp in spares.values():
            sp.discard()
        spares.clear()

    try:
        remind_recording("始める前")
        for i, s in enumerate(stages):
            if s["name"] == "done":
                break
            if prog.is_done(s["name"]):
                continue
            result = s["run"](spares.pop(s["name"], None), lambda i=i: prepare_after(i))
            if s["name"].startswith("survey_trial"):
                k = int(s["name"][len("survey_trial"):])
                rec = next((x for x in records if x["trial"] == k), None)
                if rec is not None:
                    rec["survey_saved"] = result
                    write_summary(summary, args, records)
            prog.mark(s["name"])
            if s["after"] is not None:
                s["after"]()
            if s["name"].startswith(("survey_trial", "block")) or (not survey and s["name"].startswith("trial")):
                print()
    except (Quit, KeyboardInterrupt, RuntimeError) as e:
        discard_spares()
        prog.save()
        why = "中断しました" if not isinstance(e, RuntimeError) else f"❌ {e}"
        print(f"\n{why}。続きから始めるには、同じ指定に --resume を足して実行してください：")
        print("   python " + " ".join([Path(sys.argv[0]).as_posix()] + sys.argv[1:]
                                       + ([] if args.resume else ["--resume"])))
        return 1

    write_summary(summary, args, records)
    print(f"記録：{summary}")
    if survey:
        print(f"アンケート：{pdir / 'survey'}")
    show_end(args, env, pdir, cmds, spare=spares.pop("done", None))
    discard_spares()
    return 0


if __name__ == "__main__":
    sys.exit(main())
