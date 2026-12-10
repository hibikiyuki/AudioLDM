"""1セッション分の保存データを点検する（動作確認シナリオ・パイロットの事後確認用）。

使用方法:
    python scripts/check_session_log.py                      # output/ 以下で最新のセッション
    python scripts/check_session_log.py <session_dir>
    python scripts/check_session_log.py --root output/iec_user_study

点検するもの:
  - 3つの保存ファイルがあり、JSON として読めるか（自動保存）
  - 生成条件（session_meta.json）
  - 進化ログ: 外挿が使われたか・提示/選択した個体の出自・多様性
  - ガチャへの持ち帰り: c* が置き換わったか（選択非反映条件では置き換わってはいけない）
  - 選んだ音の履歴: 番号が連番か・選択の回数と履歴の増え方が合うか
  - 最終音声: 確定されたか・その音が履歴にあるか・音声ファイルがあるか・出自
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

OK, WARN, NG = "✅", "⚠️ ", "❌"

# 出自の短縮表記
ORIGIN_SHORT = {"start_point": "出発", "init_inject": "初注", "inject": "注入",
                "evolved": "進化", "gacha": "ガチャ", "gacha_init": "初ガ", "other": "他"}


def short(origins) -> str:
    return "/".join(ORIGIN_SHORT.get(o, o) for o in origins or [])


def find_latest(root: Path) -> Path | None:
    sessions = [p for p in root.rglob("session_*") if p.is_dir()]
    return max(sessions, key=lambda p: p.stat().st_mtime) if sessions else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("session_dir", nargs="?", type=Path)
    ap.add_argument("--root", type=Path, default=Path("output"))
    args = ap.parse_args()

    sdir = args.session_dir or find_latest(args.root)
    if sdir is None or not sdir.is_dir():
        print(f"{NG} セッションが見つかりません（--root {args.root}）")
        return 1
    print(f"セッション: {sdir}\n")
    problems = 0

    def say(mark: str, msg: str) -> None:
        nonlocal problems
        if mark == NG:
            problems += 1
        print(f"  {mark} {msg}")

    # ── 1. 保存ファイル ────────────────────────────────────────────
    print("[1] 保存ファイル（自動保存）")
    data = {}
    for name in ("interaction_log.json", "session_meta.json", "iec_history.json"):
        p = sdir / name
        if not p.exists():
            say(NG, f"{name} がありません")
            continue
        try:
            data[name] = json.load(open(p, encoding="utf-8"))
            say(OK, name)
        except json.JSONDecodeError as e:
            say(NG, f"{name} が JSON として読めません: {e}")
    log = data.get("interaction_log.json", [])
    meta = data.get("session_meta.json", {})
    if not log:
        print("\nログが空です。以降の点検を省略します。")
        return 1

    # ── 2. 生成条件 ────────────────────────────────────────────────
    print("\n[2] 生成条件（session_meta.json）")
    for k in ("backend", "backend_model", "duration", "present_seconds", "ddim_steps",
              "guidance_scale", "population_size", "injection_band", "prompt_pool_size",
              "cond_crossover", "extrap_alpha_range", "anchor_floor", "anchor_follow",
              "selection_feedback",
              "translate_backend", "task_keyword",
              "condition", "participant_id"):
        print(f"     {k:20s} {meta.get(k)}")

    acts = Counter(e.get("action") for e in log)
    print("\n     操作の回数: " + " / ".join(f"{a} {n}" for a, n in acts.items()))

    # ── 3. 進化ログ ────────────────────────────────────────────────
    evolves = [e for e in log if e.get("action") == "evolve"]
    pop = meta.get("population_size") or 6
    if evolves:
        print(f"\n[3] 進化（{len(evolves)}世代）")
        print("     出自: 出発=出発点 初注=第2段階初期の注入 注入=注入 進化=交叉・変異を経た")
        print(f"     {'選んだ世代':>5} {'選択':10s} {'交叉':12s} {'多様性':>6} {'錨cos':>6}  提示した個体 → 選んだ個体")
        for e in evolves:
            sel = e.get("selected_indices", [])
            pres = e.get("presented_origins") or []
            g = e.get("generation")
            print(f"     {(g - 1 if isinstance(g, int) else '?'):>9} {str(sel):10s} "
                  f"{str(e.get('cond_crossover')):12s} "
                  f"{(e.get('diversity') or 0):6.3f} "
                  f"{(e.get('anchor_cos_to_start') if e.get('anchor_cos_to_start') is not None else float('nan')):6.3f}  "
                  f"{short(pres)} → {short(e.get('selected_origins'))}")
            if len(pres) != pop:
                say(NG, f"第{e.get('generation')}世代: presented_origins が {len(pres)} 件（個体数 {pop}）")
            if len(e.get("selected_origins") or []) != len(sel):
                say(NG, f"第{e.get('generation')}世代: selected_origins と選択数が合いません")
        print("     錨cos: c* が第2段階の開始時からどれだけ動いたか（追随なしなら 1.000）")
        alphas = sorted({e.get("inject_alpha") for e in evolves if e.get("inject_alpha") is not None})
        if alphas:
            print(f"     注入の α: {alphas}" + ("（途中で変わっている）" if len(alphas) > 1 else ""))
        cx = Counter(e.get("cond_crossover") for e in evolves)
        want = meta.get("cond_crossover")
        if meta.get("selection_feedback") is False:
            # 選択非反映条件: 第2段階の候補は毎世代すべて注入、c* は動かない
            # ガチャから戻ると第2段階の初期個体群（出発点＋注入）が再び並ぶので、
            # 「交叉・変異を経た個体」が一度も提示されていないことだけを見る
            evolved = [e.get("generation") for e in evolves
                       if "evolved" in (e.get("presented_origins") or [])]
            moved = [e.get("generation") for e in evolves
                     if e.get("anchor_cos_to_start") is not None and e["anchor_cos_to_start"] < 0.9999]
            if any(e.get("selection_feedback") is not False for e in evolves):
                say(NG, "選択非反映の指定なのに、選択を反映した世代があります")
            elif cx.get("extrapolate") or cx.get("interpolate"):
                say(NG, f"選択非反映の指定なのに交叉が使われています: {dict(cx)}")
            elif moved:
                say(NG, f"選択非反映の指定なのに c* が動いた世代があります: {moved}")
            else:
                say(OK, "選択非反映: 交叉なし・c* 固定")
            if evolved:
                say(NG, f"交叉・変異を経た個体を提示した世代があります: {evolved}")
        elif want == "extrapolate" and cx.get("extrapolate", 0) == 0:
            say(NG, "外挿の指定なのに一度も外挿されていません")
        elif cx.get("interpolate") and want == "extrapolate":
            say(WARN, f"内挿にフォールバックした世代が {cx['interpolate']} 回（全個体を選んだ世代）")
        else:
            say(OK, f"交叉: {dict(cx)}")
        # 画面内の対照のプレビュー（選択の履歴を持たない個体がどれだけ選ばれたか）
        shown = sum(len(e.get("presented_origins") or []) for e in evolves)
        shown_inj = sum(o in ("inject", "init_inject", "gacha_init")
                        for e in evolves for o in e.get("presented_origins") or [])
        picked = sum(len(e.get("selected_origins") or []) for e in evolves)
        picked_inj = sum(o in ("inject", "init_inject", "gacha_init")
                         for e in evolves for o in e.get("selected_origins") or [])
        if shown and picked:
            print(f"     注入個体: 提示 {shown_inj}/{shown} ({shown_inj / shown:.0%}) → "
                  f"選択 {picked_inj}/{picked} ({picked_inj / picked:.0%})"
                  "  ※ 1セッションでは判断しない。分析は被験者をまとめて行う")

    # ── 3b. ガチャへの持ち帰り ─────────────────────────────────────
    # 持ち帰った音で c* が置き換わると、その音のまわりから次の候補が作られる＝選択の反映。
    # 選択非反映条件（N）では置き換えてはいけない（2026-11-13 より前の版は置き換えていた）
    rets = [e for e in log if e.get("action") == "return_to_gacha"]
    if rets:
        print(f"\n[3b] ガチャへの持ち帰り（{len(rets)}回）")
        for e in rets:
            origin = (e.get("source_provenance") or {}).get("origin")
            changed = e.get("c_star_changed")
            print(f"     ラウンド{e.get('gacha_round')}: 持ち帰った音 "
                  f"{ORIGIN_SHORT.get(origin, origin) if origin else '?'} → c* の置き換え "
                  f"{'あり' if changed else 'なし' if changed is False else '不明（旧版のログ）'}")
        if meta.get("selection_feedback") is False:
            if any(e.get("c_star_changed") for e in rets):
                say(NG, "選択非反映の指定なのに、持ち帰りで c* が置き換わった")
            elif any("c_star_changed" not in e for e in rets):
                say(NG, "旧版のログ：この版の N は持ち帰りで c* が置き換わる（2026-11-13 に修正）。"
                        "N のデータとしては使えない")
            else:
                say(OK, "選択非反映: 持ち帰っても c* は出発点のまま")
        else:
            if all("c_star_changed" in e for e in rets):
                n = sum(bool(e["c_star_changed"]) for e in rets)
                # study_v15：左で選ばずにもう一度戻った・右を続けたときの持ち帰りは、右に使われていない
                used, pending = 0, 0
                for e in log:
                    a = e.get("action")
                    if a == "initialization":
                        pending = 0
                    elif a == "return_to_gacha":
                        pending = int(bool(e.get("c_star_changed")))
                    elif a == "resume_right":
                        pending = 0
                    elif a == "seed_selection_choice":
                        used, pending = used + pending, 0
                print(f"     持ち帰りで c* が置き換わった回数: {n}（うち、左で選んで右へ進んだもの {used}）")
            else:
                print("     持ち帰りで c* が置き換わった回数: 不明（旧版のログ。"
                      "summarize_study_logs.py が履歴から復元する）")
        # study_v15：左に戻っても右は残る。左で選ばずに出し直した回数・右を続けた回数
        redraws = sum(1 for e in rets if e.get("redraw"))
        resumes = [e for e in log if e.get("action") == "resume_right"]
        if redraws or resumes:
            print(f"     左で選ばずに左を出し直した回数: {redraws}／左で選ばずに右を続けた回数: {len(resumes)}")
        if meta.get("selection_feedback") is False and any(e.get("anchor_replaced") for e in resumes):
            say(NG, "選択非反映の指定なのに、右を続けたときの記録で c* が置き換わっている")

    # ── 4. 選んだ音の履歴 ──────────────────────────────────────────
    adds = [e for e in log if e.get("action") == "history_add"]
    print(f"\n[4] 選んだ音の履歴（{len(adds)}件）")
    for e in adds:
        print(f"     #{e.get('history_no'):<3} {e.get('label', ''):22s} "
              f"{e.get('reason', ''):9s} "
              f"{ORIGIN_SHORT.get((e.get('provenance') or {}).get('origin'), '-')}")
    # 取り消しで外した音（study_v14、2026-12-08 から）。番号は通し番号のまま（外しても詰めない）
    removes = [e for e in log if e.get("action") == "history_remove"]
    if removes:
        print(f"     取り消しで外した音: {len(removes)} 件（"
              + "、".join(f"#{e.get('history_no')} {e.get('cause', '')}" for e in removes) + "）")
    unknown = [e for e in removes if e.get("history_no") not in {a.get("history_no") for a in adds}]
    if unknown:
        say(NG, f"履歴にない番号を外しています: {[e.get('history_no') for e in unknown]}")
    nos = [e.get("history_no") for e in adds]
    if nos != list(range(1, len(adds) + 1)):
        say(NG, f"履歴の番号が連番になっていません: {nos}")
    elif adds:
        say(OK, "履歴の番号は連番")
    bad = [e for e in adds if e.get("reason") not in ("selected", "returned", "star")]
    if bad:
        say(NG, f"不明な reason: {[e.get('reason') for e in bad]}")
    missing = [e for e in adds if e.get("audio_path") and not os.path.exists(e["audio_path"])]
    if missing:
        say(NG, f"履歴の音声ファイルが {len(missing)} 件見つかりません")
    # 選択の回数と履歴の増え方。重複（同じ音）は足さないので「履歴 ≤ 選択」になる
    n_sel = (sum(len(e.get("selected_indices", [])) for e in evolves)
             + acts.get("seed_selection_choice", 0) + acts.get("return_to_gacha", 0))
    # 取り消しで外した分は、選択として使われていない（study_v14 から、選んだ時点で入り、取り消すと外れる）
    n_auto = (sum(e.get("reason") in ("selected", "returned") for e in adds)
              - sum(e.get("reason") in ("selected", "returned") for e in removes))
    # study_v14 から、選んだ時点で入る。次の候補を出さずに決めた・左で選んで出し直した音も入るので、
    # 「履歴 ≤ 選択」は成り立たない（件数を示すだけにする）
    ui = str(meta.get("ui") or "")
    picked_at_select = ui.startswith("study_v") and ui[7:].isdigit() and int(ui[7:]) >= 14
    if n_sel and picked_at_select:
        print(f"     選択 {n_sel} 回（次の候補・右へ・初期値の引き直し）／選んだ時点で履歴に入れて残っている {n_auto} 件")
    elif n_sel:
        mark = OK if n_auto <= n_sel else NG
        say(mark, f"選択 {n_sel} 回 → 自動で履歴に入った {n_auto} 件"
                  f"（差 {n_sel - n_auto} 件は同じ音の選び直しで、重複排除されたもの）")

    # ── 5. 最終音声 ────────────────────────────────────────────────
    finals = [e for e in log if e.get("action") in ("iec_final", "text_baseline_final")]
    print("\n[5] 最終音声")
    if not finals:
        say(WARN, "まだ確定されていません")
    else:
        if len(finals) > 1:
            say(WARN, f"{len(finals)} 回確定されています（分析では最後のものを使う）")
        f = finals[-1]
        prov = f.get("provenance") or {}
        print(f"     {f.get('label')}  source={f.get('source')}  "
              f"履歴 {f.get('history_size')} 件の中から")
        if prov:
            print(f"     出自: {prov.get('origin')} / 生まれた世代 {prov.get('born_generation')} / "
                  f"選択の履歴 {'あり' if prov.get('carries_selection') else 'なし'}"
                  f"（ガチャ往復 {prov.get('anchor_returns', 0)} 回・"
                  f"錨の追随 {prov.get('anchor_follows', 0)} 回・"
                  f"持ち帰りによる c* の置き換え {prov.get('anchor_replaced', '不明')} 回）")
        gone = {e.get("history_no") for e in removes}
        labels = {e.get("label") for e in adds if e.get("history_no") not in gone}
        say(OK if f.get("label") in labels else NG,
            "確定した音は履歴にある" if f.get("label") in labels else "確定した音が履歴にありません")
        for k in ("final_audio_path", "final_full_audio_path"):
            path = f.get(k)
            if path:
                say(OK if os.path.exists(path) else NG,
                    f"{k}: {'あり' if os.path.exists(path) else 'ありません'}")
        before = (sum(1 for e in log[:log.index(f)] if e.get("action") == "history_add")
                  - sum(1 for e in log[:log.index(f)] if e.get("action") == "history_remove"))
        if f.get("history_size") is not None and f["history_size"] != before:
            say(NG, f"history_size {f['history_size']} と確定時点の履歴 {before} 件が合いません")

    print("\n" + ("✅ 問題なし" if problems == 0 else f"❌ 問題 {problems} 件"))
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
