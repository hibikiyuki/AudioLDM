#!/usr/bin/env python3
"""ユーザスタディのログを参加者×条件ごとに集計する（最終音の出どころ・効率の指標）。

使用方法:
    python scripts/summarize_study_logs.py                               # output/iec_user_study
    python scripts/summarize_study_logs.py --root output/iec_self_trial
    python scripts/summarize_study_logs.py --pair <session_dir>          # 最初の音と最終音を A/B で出す

出力（--out_dir、既定 <root>/_summary/）:
    sessions.csv   1セッション1行。全指標
    summary.md     条件ごとの中央値、最終音の出どころの内訳、セッションごとの表

■ 最終音の出どころ（final_class）
    P・N 条件の最終音を、選択の影響を受けたかで分ける。
      A1 初回ガチャの音        最初に選んだ出発点そのもの、または初回ガチャの候補
      A2 選択の影響なし        出発点 c* のまわりの注入・ガチャの選び直し（c* は動いていない）
      B1 交叉・変異の子        選んだ音から外挿・変異で作られた
      B2 動いた c* のまわり    注入・出発点・ガチャだが、c* が選択で動いた後に生まれた
                              （追随、または選んだ音をガチャへ持ち帰って c* が置き換わった）
    選択の影響は provenance.carries_selection で判定し、2026-11-13 より前のログ（持ち帰りによる
    置き換えを記録していない）は、ガチャへ持ち帰った音の出自からログ上で復元する。
    N 条件は 2026-11-13 の修正以降、A1/A2 しか出ない。それより前の N は持ち帰りで c* が
    置き換わっていた（選択が返っていた）ので、B2 が出たら警告する。
    T 条件は T（何回目の生成か）。

■ 効率の指標
    探索時間       最初の候補が出た時刻 → 最終決定。T は最初のプロンプトを書く時間を含まない
                  （ログに開始の記録がないため。実験者の計時と並べて使う）
    提示数         提示した候補の数（6個×回数）。実際に再生した数は下の「再生」を見る
    発見までの時間・提示数  最終音が提示された時刻・それまでの提示数
    確認時間       最終音が提示されてから決定するまで
    待ち時間       生成にかかった時間の合計（compute_seconds）
    選ぶ時間       1回の提示ごとの選ぶ時間の中央値（selection_seconds）

■ 操作の流れ（P・N。最初の傾向で固定されたかを見る）
    n_init_before_right   最初に右へ進むまでに「候補を出す」を押した回数（1 なら引き直しなし）
    n_restart             右へ進んだ後に「候補を出す」を押した回数（＝やり直し。左に戻った後を含む）
    final_lineage_init    最終音が、何回目の「候補を出す」から始まった系統か
                          （「← 初期値を引き直す」（v14 まで「← 左に戻る」）は系統を切らない。最終音が提示された時点より前の、
                          最後の「候補を出す」を数える）
    final_from_first_line 最終音が、最初に右へ進んだ系統のままか
                          （final_lineage_init == n_init_before_right。やり直さずに決めた）
    n_restart_cancel      右へ進んだ後に「候補を出す」を押し、確認で「やめる」を選んだ回数
                          （うっかり押した回数の目安。2026-11-16 以降の実験用画面のみ）
    right_run_evolves     右へ進むたびに、続けて「次の候補を出す」を押した回数（例 "2+3"。
                          「この音で探す」（v14 まで「この音で右へ」）から、次に右へ進む・やり直す・決めるまでを 1 区間とする。
                          study_v15 から、左に戻っても右は残り、左で選ばずに右を続けられるので、
                          「← 初期値を引き直す」では区間を切らない。v14 までのログは、戻った後に必ず
                          「この音で右へ」か「候補を出す」が来るので、値は前と同じ）
    max_run_evolve        right_run_evolves の最大（study_v11 以降は 2 以上になるはず）
    n_back_too_early      下限に届く前に「← 初期値を引き直す」（v14 まで「← 左に戻る」）を押そうとした回数（study_v11 以降。画面では押せない）
    n_decide_before_steps 下限に届いた区間がないうちに「これに決める」を押した回数（study_v11 以降）
    n_redraw_left         左に戻った後、左で選ばずにもう一度「← 初期値を引き直す」を押した回数（左の出し直し。study_v15 以降）
    n_resume_right        左に戻った後、左で選ばずに右で「次の候補を出す」を押した回数（study_v15 以降）

■ 再生（2026-11-16 以降の実験用画面のみ。それより前のログは空欄）
    n_play          再生を始めた回数（一時停止からの再開も1回）。残した音の試聴は含まない
    n_played_unique 一度でも再生した候補の数
    played_ratio    n_played_unique / 提示数（提示した候補のうち聴いたものの割合）
    n_play_complete 最後まで再生した回数
    n_play_history  残した音の試聴を始めた回数

■ T の言葉のヒント（2026-11-25、study_v9 以降の T のみ。それより前と P・N は空欄）
    n_hint_click    ヒントの語を押した回数
    n_hint_words    押した語の種類の数
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 候補を提示する操作（1回で population_size 個）
BATCH_ACTIONS = ("initialization", "seed_selection", "seed_selection_choice", "return_to_gacha",
                 "variation_gacha", "evolve", "rollback", "text_baseline_generate")
GACHA_ACTIONS = ("initialization", "seed_selection", "return_to_gacha", "variation_gacha")
FINAL_ACTIONS = ("iec_final", "text_baseline_final")

CLASS_LABEL = {"A1": "初回ガチャの音", "A2": "選択の影響なし", "B1": "交叉・変異の子",
               "B2": "動いた c* のまわり", "T": "手打ち", "-": "未確定"}

COLUMNS = [
    "participant_id", "condition", "order", "position", "task_keyword", "session",
    "final_class", "final_class_label", "final_source", "final_label", "final_origin",
    "final_elite", "final_born_generation", "carries_selection", "anchor_follows", "anchor_returns",
    "anchor_replaced", "n_return_replaced",
    "search_min", "discover_min", "confirm_min", "wait_min",
    "n_presented", "n_presented_to_discover", "n_batches", "n_evolve", "n_gacha", "n_return",
    "n_variation", "n_rollback", "n_text_rounds", "n_history", "n_history_removed", "n_star",
    "selection_sec_median", "anchor_cos_min",
    "n_init_before_right", "n_restart", "n_restart_cancel", "final_lineage_init",
    "final_from_first_line",
    "right_run_evolves", "max_run_evolve", "n_back_too_early", "n_decide_before_steps",
    "n_redraw_left", "n_resume_right",
    "n_play", "n_played_unique", "played_ratio", "n_play_complete", "n_play_history",
    "n_hint_click", "n_hint_words",
    "first_audio", "final_audio", "final_is_first", "first_audio_overwritten", "warnings",
]
INIT_ACTIONS = ("initialization", "seed_selection")   # 「候補を出す」（旧版は seed_selection）


def ts(e: dict) -> datetime:
    return datetime.fromisoformat(e["timestamp"])


def resolve(p: str | None) -> Path | None:
    """ログのパスはリポジトリ直下からの相対パスで書かれている。"""
    if not p:
        return None
    q = Path(p)
    return q if q.is_absolute() else (ROOT / q).resolve()


def classify(final: dict | None, cond: str, replaced_before_final: bool = False) -> str:
    """replaced_before_final: 最終音より前（最後の初期化以降）に、持ち帰りで c* が
    置き換わったか。provenance に anchor_replaced が無い古いログのために使う。"""
    if final is None:
        return "-"
    if final.get("action") == "text_baseline_final" or cond == "T":
        return "T"
    prov = final.get("provenance") or {}
    if final.get("source") == "gacha" and final.get("gacha_round") == 1:
        return "A1"
    origin = prov.get("origin")
    if origin in ("start_point", "gacha_init") and not prov.get("anchor_returns") \
            and not prov.get("anchor_evolved"):
        return "A1"
    if origin == "evolved":
        return "B1"
    if prov.get("carries_selection") or prov.get("anchor_replaced") or replaced_before_final:
        return "B2"
    return "A2"


def batch_key(e: dict) -> tuple | None:
    """この操作で提示された候補群を識別する。最終音がどの提示で出たかを照合するのに使う。"""
    a = e.get("action")
    if a == "initialization" or a == "seed_selection":
        return ("gacha", e.get("gacha_round", 1))
    if a in ("return_to_gacha", "variation_gacha"):
        return ("gacha", e.get("gacha_round"))
    if a in ("seed_selection_choice", "evolve", "rollback"):
        return ("iec", e.get("generation"))
    if a == "text_baseline_generate":
        return ("text", e.get("round"))
    return None


def final_key(f: dict) -> tuple | None:
    if f.get("action") == "text_baseline_final":
        return ("text", f.get("round"))
    if f.get("source") == "gacha":
        return ("gacha", f.get("gacha_round"))
    return ("iec", f.get("generation"))


def first_pick(log: list[dict]) -> tuple[str | None, str]:
    """最初に選んだ音（提示用）。P・N は最初に選んだ出発点、T は text_first_pick の音。

    T は 2026-11-21（study_v3）から text_first_pick を残す。それより前の T は返さない。
    T の text_first_pick は、study_v3〜v13 は参加者が最初の生成の6個から ★ を付けた音、
    study_v14（2026-12-08）からは最初の生成の6個から無作為に選んだ音（how="random"）。

    右へ進む前に「候補を出す」を何度か押していれば、選んだのは 2 回目以降の候補になる。
    そのため候補の回数（gacha_round）では絞らず、最初の選択を使う（2026-11-17 修正）。
    study_v14 から、左の音は「この音にする」を押した時点で履歴に入り、選び直すと外れる（history_remove）。
    外れた音は飛ばす。
    """
    for e in log:
        if e.get("action") == "text_first_pick":
            return e.get("audio_path"), e.get("label", "")
    for i, e in enumerate(log):
        if e.get("action") == "seed_selection_choice":
            removed = {h.get("history_no") for h in log[:i] if h.get("action") == "history_remove"}
            for h in reversed(log[:i]):
                if (h.get("action") == "history_add" and h.get("source") == "gacha"
                        and h.get("history_no") not in removed):
                    return h.get("audio_path"), h.get("label", "")
            return None, f"ガチャ1回目 候補{e.get('winner_index')}"
    return None, ""


def returns_replacing(log: list[dict], until: int) -> int:
    """log[:until] のうち、最後の初期化以降に、持ち帰りで c* が置き換わった回数。

    新しいログは return_to_gacha の c_star_changed を使う。古いログは、持ち帰った音
    （直前の history_add reason=returned、重複で無ければ）の出自が出発点以外なら置き換わった
    とみなす。持ち帰った音が履歴に重複して入らなかった場合は判定できないので数えない。

    study_v15 から、左に戻っても左で選ばずに右を続けられる（resume_right）。そのときの持ち帰りは
    右に使われていないので数えない。左で選ばずにもう一度戻った（redraw）ときは、後の持ち帰りだけを数える。
    v14 までのログは、戻った後に必ず右へ進むか・やり直すか・決めるので、値は前と同じ。
    """
    n, pending = 0, 0
    for i, e in enumerate(log[:until]):
        a = e.get("action")
        if a == "initialization":
            n, pending = 0, 0
        elif a == "seed_selection_choice":
            n, pending = n + pending, 0
        elif a == "resume_right":
            pending = 0
        elif a == "return_to_gacha":
            if "c_star_changed" in e:
                pending = int(bool(e["c_star_changed"]))
                continue
            prov = e.get("source_provenance")
            if prov is None:
                prev = log[i - 1] if i > 0 else {}
                if prev.get("action") == "history_add" and prev.get("reason") == "returned":
                    prov = prev.get("provenance") or {}
            pending = int(bool(prov and prov.get("origin") not in ("start_point", None)))
    return n + pending


def same_audio(a: str | None, b: str | None) -> bool:
    pa, pb = resolve(a), resolve(b)
    return pa is not None and pb is not None and pa.resolve() == pb.resolve()


def first_overwritten(log: list[dict], path: str | None) -> bool | None:
    """初回ガチャの音声が、選んだ後に書き換えられていないか（ファイルの更新時刻で判定）。"""
    p = resolve(path)
    if p is None or not p.exists():
        return None
    choice = next((e for e in log if e.get("action") == "seed_selection_choice"), None)
    if choice is None:
        return None
    return p.stat().st_mtime > ts(choice).timestamp() + 1.0


def operation_flow(log: list[dict], disc_event: dict | None) -> dict:
    """「候補を出す」を押した回数と、最終音がどの系統から来たか（P・N）。

    disc_event: 最終音が提示された操作（ログの1件）。分からなければ系統は空欄。
    """
    init_idx = [i for i, e in enumerate(log) if e.get("action") in INIT_ACTIONS]
    first_right = next((i for i, e in enumerate(log)
                        if e.get("action") == "seed_selection_choice"), None)
    if first_right is None:
        before, restart = len(init_idx), None
    else:
        before = sum(1 for i in init_idx if i < first_right)
        restart = sum(1 for i in init_idx if i > first_right)
    lineage = None
    if disc_event is not None:
        d = next(i for i, e in enumerate(log) if e is disc_event)
        lineage = sum(1 for i in init_idx if i <= d) or None
    runs: list[int] = []
    cur = None
    for e in log:
        act = e.get("action")
        if act == "seed_selection_choice":
            if cur is not None:
                runs.append(cur)
            cur = 0
        elif act == "evolve" and cur is not None:
            cur += 1
        elif cur is not None and (act in INIT_ACTIONS or act in FINAL_ACTIONS):
            runs.append(cur)
            cur = None
    if cur is not None:
        runs.append(cur)
    return {
        "right_run_evolves": "+".join(map(str, runs)) if runs else None,
        "max_run_evolve": max(runs) if runs else None,
        "n_back_too_early": sum(1 for e in log if e.get("action") == "back_left_too_early"),
        "n_decide_before_steps": sum(1 for e in log if e.get("action") == "decide_before_steps"),
        "n_redraw_left": sum(1 for e in log if e.get("action") == "return_to_gacha" and e.get("redraw")),
        "n_resume_right": sum(1 for e in log if e.get("action") == "resume_right"),
        "n_init_before_right": before,
        "n_restart": restart,
        "n_restart_cancel": sum(1 for e in log if e.get("action") == "restart_confirm"
                                and e.get("answer") == "no"),
        "final_lineage_init": lineage,
        "final_from_first_line": (lineage == before) if lineage and before else None,
    }


def play_stats(log: list[dict], meta: dict, n_presented: int) -> dict:
    """再生の記録の集計。記録していない版のログは空欄（0 と区別する）。"""
    keys = ("n_play", "n_played_unique", "played_ratio", "n_play_complete", "n_play_history")
    if not meta.get("play_logged"):
        return dict.fromkeys(keys)
    plays = [e for e in log if e.get("action") == "play"]
    cand = [e for e in plays if e.get("side") in ("left", "right", "text")]
    starts = [e for e in cand if e.get("event") == "play"]
    uniq = {e.get("audio_path") for e in starts if e.get("audio_path")}
    return {
        "n_play": len(starts),
        "n_played_unique": len(uniq),
        "played_ratio": round(len(uniq) / n_presented, 3) if n_presented else None,
        "n_play_complete": sum(1 for e in cand if e.get("event") == "stop"),
        "n_play_history": sum(1 for e in plays
                              if e.get("side") == "history" and e.get("event") == "play"),
    }


def summarize_session(sdir: Path) -> dict:
    log = json.load(open(sdir / "interaction_log.json", encoding="utf-8"))
    meta = json.load(open(sdir / "session_meta.json", encoding="utf-8"))
    cond = meta.get("condition") or "NA"
    order = meta.get("order") or ""
    pop = meta.get("population_size") or 6
    warns: list[str] = []

    acts = Counter(e.get("action") for e in log)
    batches = [e for e in log if e.get("action") in BATCH_ACTIONS]
    finals = [e for e in log if e.get("action") in FINAL_ACTIONS]
    if len(finals) > 1:
        warns.append(f"確定 {len(finals)} 回（最後を使用）")
    final = finals[-1] if finals else None
    if final is None:
        warns.append("最終音が未確定")

    t0 = ts(batches[0]) if batches else (ts(log[0]) if log else None)
    t_final = ts(final) if final else None

    # 最終音が提示された時刻と、それまでの提示数
    discover_t, n_to_disc, disc_event = None, None, None
    if final is not None:
        fk = final_key(final)
        before = [e for e in batches if ts(e) <= t_final]
        for j in range(len(before) - 1, -1, -1):
            if batch_key(before[j]) == fk:
                discover_t, n_to_disc, disc_event = ts(before[j]), (j + 1) * pop, before[j]
                break
        if discover_t is None:
            warns.append(f"最終音の提示を特定できない {fk}")

    def minutes(a, b):
        return round((b - a).total_seconds() / 60, 2) if a and b else None

    sel = [e["selection_seconds"] for e in log
           if e.get("action") in ("evolve", "text_baseline_generate") and e.get("selection_seconds")]
    anchor = [e["anchor_cos_to_start"] for e in log
              if e.get("action") == "evolve" and e.get("anchor_cos_to_start") is not None]
    wait = sum(e.get("compute_seconds") or 0 for e in log)

    hints = [e for e in log if e.get("action") == "hint_click"]
    shown = bool(meta.get("text_hints"))   # ヒントを出した版か（出していなければ 0 ではなく空欄）
    hint_counts = {"n_hint_click": len(hints) if shown else None,
                   "n_hint_words": len({e.get("ja") for e in hints}) if shown else None}

    prov = (final or {}).get("provenance") or {}
    n_replaced = returns_replacing(log, log.index(final) if final else len(log))
    cls = classify(final, cond, replaced_before_final=n_replaced > 0)
    first_audio, _first_label = first_pick(log)
    # 2026-11-13 より前は、第0世代からガチャへ戻ると初回ガチャの音声が上書きされていた
    overwritten = first_overwritten(log, first_audio) if first_audio else None
    if overwritten:
        warns.append("初回ガチャの音声が後から上書きされている（旧版）")
    n_ret_replaced = returns_replacing(log, len(log))
    if cond == "N" and n_ret_replaced:
        warns.append(f"N なのに持ち帰りで c* が {n_ret_replaced} 回置き換わった（2026-11-13 より前の版）")
    final_audio = (final or {}).get("final_audio_path")
    if cond == "N" and cls in ("B1", "B2"):
        warns.append("N なのに選択の影響を受けた最終音")
    flow = operation_flow(log, disc_event) if cond in ("P", "N") else {}
    plays = play_stats(log, meta, len(batches) * pop)

    return {
        "participant_id": meta.get("participant_id"),
        "condition": cond,
        "order": order,
        "position": order.index(cond) + 1 if cond in order else None,
        "task_keyword": meta.get("task_keyword"),
        "session": str(sdir),
        "final_class": cls,
        "final_class_label": CLASS_LABEL[cls],
        "final_source": (final or {}).get("source"),
        "final_label": (final or {}).get("label"),
        "final_origin": prov.get("origin"),
        "final_elite": prov.get("elite"),
        "final_born_generation": prov.get("born_generation"),
        "carries_selection": prov.get("carries_selection"),
        "anchor_follows": prov.get("anchor_follows"),
        "anchor_returns": prov.get("anchor_returns"),
        "anchor_replaced": prov.get("anchor_replaced"),
        "n_return_replaced": n_ret_replaced,
        "search_min": minutes(t0, t_final),
        "discover_min": minutes(t0, discover_t),
        "confirm_min": minutes(discover_t, t_final),
        "wait_min": round(wait / 60, 2),
        "n_presented": len(batches) * pop,
        "n_presented_to_discover": n_to_disc,
        "n_batches": len(batches),
        "n_evolve": acts.get("evolve", 0),
        "n_gacha": sum(acts.get(a, 0) for a in GACHA_ACTIONS),
        "n_return": acts.get("return_to_gacha", 0),
        "n_variation": acts.get("variation_gacha", 0),
        "n_rollback": acts.get("rollback", 0),
        "n_text_rounds": acts.get("text_baseline_generate", 0),
        # 残した音の件数（入れた数 − 取り消しで外した数。外すのは study_v14 から）
        "n_history": acts.get("history_add", 0) - acts.get("history_remove", 0),
        "n_history_removed": acts.get("history_remove", 0),
        "n_star": sum(1 for e in log if e.get("action") == "history_add" and e.get("reason") == "star"),
        "selection_sec_median": round(statistics.median(sel), 1) if sel else None,
        "anchor_cos_min": round(min(anchor), 3) if anchor else None,
        **{k: flow.get(k) for k in ("n_init_before_right", "n_restart", "n_restart_cancel",
                                    "final_lineage_init", "final_from_first_line",
                                    "right_run_evolves", "max_run_evolve", "n_back_too_early",
                                    "n_decide_before_steps", "n_redraw_left", "n_resume_right")},
        **plays,
        **hint_counts,
        "first_audio": first_audio,
        "final_audio": final_audio,
        "final_is_first": (cls == "A1" if cond in ("P", "N")
                           else (same_audio(first_audio, final_audio) if first_audio else None)),
        "first_audio_overwritten": bool(overwritten),
        "warnings": "；".join(warns),
    }


def find_sessions(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("session_*")
                  if p.is_dir() and (p / "interaction_log.json").exists())


def pick_one_per_cell(rows: list[dict]) -> list[dict]:
    """参加者×条件×お題に複数セッションがあれば、最終音を確定した最新のものを使う。

    2026-11-17 から、同じ参加者が同じ条件をお題ごとに行う（お題2つ×3条件）。そのためお題もセルに含める。
    """
    cells = defaultdict(list)
    for r in rows:
        cells[(r["participant_id"], r["condition"], r["task_keyword"])].append(r)
    out = []
    for key, rs in sorted(cells.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        rs.sort(key=lambda r: r["session"])
        done = [r for r in rs if r["final_class"] != "-"]
        chosen = (done or rs)[-1]
        if len(rs) > 1:
            chosen["warnings"] = "；".join(filter(None, [chosen["warnings"],
                                                         f"同じ参加者×条件×お題に {len(rs)} セッション（最新の確定済みを使用）"]))
        out.append(chosen)
    return out


def med(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    return f"{statistics.median(v):.2f}" if v else "―"


def write_markdown(path: Path, rows: list[dict], root: Path) -> None:
    L = [f"# ユーザスタディ ログ集計（{root}）", "",
         f"- 集計日時：{datetime.now():%Y-%m-%d %H:%M}　セッション数：{len(rows)}"
         f"　参加者数：{len({r['participant_id'] for r in rows})}", "",
         "## 条件ごとの中央値", "",
         "| 条件 | n | 探索時間(分) | 発見まで(分) | 確認時間(分) | 待ち(分) | 提示数 | 発見までの提示数 | 世代を進めた回数 | ガチャ | 選ぶ時間(秒) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in ("P", "N", "T"):
        rs = [r for r in rows if r["condition"] == c]
        if not rs:
            continue
        L.append(f"| {c} | {len(rs)} | {med(r['search_min'] for r in rs)} | {med(r['discover_min'] for r in rs)} | "
                 f"{med(r['confirm_min'] for r in rs)} | {med(r['wait_min'] for r in rs)} | "
                 f"{med(r['n_presented'] for r in rs)} | {med(r['n_presented_to_discover'] for r in rs)} | "
                 f"{med(r['n_evolve'] for r in rs)} | {med(r['n_gacha'] for r in rs)} | "
                 f"{med(r['selection_sec_median'] for r in rs)} |")
    L += ["", "T の探索時間は、最初のプロンプトを書く時間を含まない（実験者の計時と並べる）。"
          "提示数は再生した数ではない（聴いた割合は下の表）。", "",
          "## 操作の流れと再生（中央値）", "",
          "| 条件 | 右へ進むまでの「候補を出す」 | やり直し | 最初の系統のまま決めた | 再生回数 | 聴いた割合 | 最後まで再生 |",
          "|---|---|---|---|---|---|---|"]
    for c in ("P", "N", "T"):
        rs = [r for r in rows if r["condition"] == c]
        if not rs:
            continue
        first = [r["final_from_first_line"] for r in rs if r["final_from_first_line"] is not None]
        L.append(f"| {c} | {med(r['n_init_before_right'] for r in rs)} | {med(r['n_restart'] for r in rs)} | "
                 f"{f'{sum(first)}/{len(first)}' if first else '―'} | {med(r['n_play'] for r in rs)} | "
                 f"{med(r['played_ratio'] for r in rs)} | {med(r['n_play_complete'] for r in rs)} |")
    L += ["", "「最初の系統のまま決めた」は、最初に右へ進んだ出発点から（初期値の引き直しは含む）やり直さずに"
          "最終音に至ったセッションの数。再生は 2026-11-16 以降の実験用画面のみ。", "",
          "## 最終音の出どころ（P・N）", "",
          "| 条件 | A1 初回ガチャの音 | A2 選択の影響なし | B1 交叉・変異の子 | B2 動いた c* のまわり | 未確定 |",
          "|---|---|---|---|---|---|"]
    for c in ("P", "N"):
        rs = [r for r in rows if r["condition"] == c]
        if rs:
            n = Counter(r["final_class"] for r in rs)
            L.append(f"| {c} | " + " | ".join(str(n.get(k, 0)) for k in ("A1", "A2", "B1", "B2", "-")) + " |")
    L += ["", "B2 は追随か、選んだ音をガチャへ持ち帰って c* が置き換わった後に生まれた音。"
          "N は 2026-11-13 の修正以降 A1・A2 しか出ない。P の A1+A2 は「選択が最終音に届かなかった」探索の数。", "",
          "## セッションごと", "",
          "| 参加者 | 条件 | 順番 | お題 | 出どころ | 探索(分) | 発見まで(分) | 提示数 | 世代 | ガチャ | 注意 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['participant_id']} | {r['condition']} | {r['position']} | {r['task_keyword']} | "
                 f"{r['final_class']} {r['final_class_label']} | {r['search_min']} | {r['discover_min']} | "
                 f"{r['n_presented']} | {r['n_evolve']} | {r['n_gacha']} | {r['warnings']} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def assign_pair(sdir: Path, first_is_a: bool | None = None) -> tuple[dict | None, str, bool]:
    """最初の音と最終音を、どちらがどちらか伏せて A/B に割り当てる（割り当ては ab_pair.json に保存）。

    戻り値：(割り当て or None, 理由, 成功扱いか)。最終音＝最初の音（P・N の A1、T で最初の ★ に決めた）は
    聴き比べを飛ばすが、成功扱い。
    first_is_a：最初の音を A に置くか。アンケート画面は、参加者・お題・方法の位置からちょうど半々になるよう
    決めて渡す（ab_first_is_a）。渡さなければ session ごとに決まった乱数で決める（何度呼んでも同じ）。
    """
    r = summarize_session(sdir)
    if r["first_audio"] is None:
        why = ("T の最初の音の記録がありません（2026-11-21 より前の版）" if r["condition"] == "T"
               else "最初に選んだ音が見つかりません")
        return None, why, False
    if r["final_audio"] is None:
        return None, "最終音が確定されていません", False
    if r["first_audio_overwritten"]:
        return None, "初回ガチャの音声ファイルは、その後のガチャで上書きされています。この組は使えません。", False
    if r["final_is_first"]:
        return None, "最終音は最初に選んだ音そのものです（P・N では A1）。聴き比べは飛ばし、そのことを記録してください。", True
    if first_is_a is None:
        seed = int(hashlib.sha256(str(sdir.resolve()).encode()).hexdigest(), 16) % (2 ** 32)
        first_is_a = random.Random(seed).random() < 0.5
    a, b = (r["first_audio"], r["final_audio"]) if first_is_a else (r["final_audio"], r["first_audio"])
    out = {"A": a, "B": b, "first_is": "A" if first_is_a else "B", "created": datetime.now().isoformat()}
    (sdir / "ab_pair.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out, "", True


def make_pair(sdir: Path) -> int:
    out, reason, ok = assign_pair(sdir)
    if out is None:
        print(("" if ok else "❌ ") + reason)
        return 0 if ok else 1
    print(f"A: {resolve(out['A'])}\nB: {resolve(out['B'])}\n"
          f"（どちらが最初の音かは {sdir / 'ab_pair.json'} に記録。参加者には伏せる）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ユーザスタディのログを参加者×条件ごとに集計する")
    ap.add_argument("--root", type=Path, default=Path("output/iec_user_study"))
    ap.add_argument("--out_dir", type=Path, help="既定 <root>/_summary")
    ap.add_argument("--all_sessions", action="store_true", help="参加者×条件で1つに絞らず全セッションを出す")
    ap.add_argument("--include_practice", action="store_true",
                    help="練習（参加者ID が _practice で終わる）も含める。既定では除く")
    ap.add_argument("--pair", type=Path, metavar="SESSION_DIR", help="最初の音と最終音の A/B を出す")
    args = ap.parse_args()

    if args.pair:
        return make_pair(args.pair)

    sessions = find_sessions(args.root)
    if not sessions:
        print(f"❌ セッションが見つかりません（--root {args.root}）")
        return 1
    rows = []
    for s in sessions:
        try:
            rows.append(summarize_session(s))
        except (json.JSONDecodeError, FileNotFoundError, KeyError) as e:
            print(f"⚠️  読めないセッション {s}: {e}")
    # 練習は run_self_trial.py が <参加者ID>_practice に分けて保存する。本番の集計に混ぜない
    # （2026-12-14 まで混ざっており、パイロットの条件ごとの中央値に練習の P・T が入っていた）
    if not args.include_practice:
        n_all = len(rows)
        rows = [r for r in rows if not str(r["participant_id"] or "").endswith("_practice")]
        if len(rows) < n_all:
            print(f"（練習の {n_all - len(rows)} セッションを除いた。含めるなら --include_practice）")
    if not args.all_sessions:
        rows = pick_one_per_cell(rows)

    out = args.out_dir or (args.root / "_summary")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sessions.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    write_markdown(out / "summary.md", rows, args.root)

    for r in rows:
        print(f"{r['participant_id']:>20} {r['condition']} {r['task_keyword'] or '':10s} "
              f"{r['final_class']:2s} {r['final_class_label']:14s} 探索 {r['search_min']}分 "
              f"発見 {r['discover_min']}分 提示 {r['n_presented']}  {r['warnings']}")
    print(f"\n出力：{out / 'sessions.csv'}\n      {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
