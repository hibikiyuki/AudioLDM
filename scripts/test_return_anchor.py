"""ガチャへの持ち帰りと c* の扱い、音声ファイルの上書き防止の検証（モデル不要）。

2026-11-13 に見つかった問題の回帰テスト:
- 選択非反映条件（N）でも、ガチャへ持ち帰ると選んだ音で c* が置き換わっていた
  （選択が次の生成に返る経路が残っていた）→ N では c* を動かさない
- 提案条件（P）で注入の音を持ち帰って c* が置き換わっても、「選択の影響なし」と記録されていた
  → anchor_replaced を数え、carries_selection に含める
- 第0世代からガチャへ戻ると、初回ガチャの音声ファイルが上書きされていた
- 初期化を引き直すと、世代番号が進まず第2段階の音声が上書きされ、ガチャの回数も数えていなかった
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from audioldm.iec import genotype_provenance  # noqa: E402
from audioldm.iec_pipeline import AudioLDM_IEC  # noqa: E402
from test_exp5_interaction_log import make_interface  # noqa: E402
from test_iec_final_and_autosave import StubSystem  # noqa: E402
from test_initialization_keep_base import StubIEC  # noqa: E402

NOOP = lambda *a, **k: None  # noqa: E731


def cos(a, b) -> float:
    return float(torch.dot(F.normalize(a.flatten().float(), dim=0),
                           F.normalize(b.flatten().float(), dim=0)))


def start(tmp: str, feedback: bool, follow: float = 0.0):
    itf = make_interface(tmp)
    itf.iec_system = StubSystem()
    itf.anchor_follow = follow
    itf.selection_feedback = feedback
    itf.session_meta = {"selection_feedback": feedback, "cond_crossover": "extrapolate",
                        "population_size": 6}
    itf.run_seed_selection("", 6, per_candidate_c=True, progress=NOOP)
    itf.select_seed_winner("候補 1", 0.4, progress=NOOP)
    return itf


def log_of(tmp: str) -> list:
    return json.load(open(os.path.join(tmp, "interaction_log.json"), encoding="utf-8"))


def main() -> int:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        print(f"  {'✅' if cond else '❌'} {label}{(' / ' + detail) if detail else ''}")
        ok = ok and cond

    print("[1] N：注入の音を持ち帰っても c* は出発点のまま")
    tmp = tempfile.mkdtemp()
    itf = start(tmp, feedback=False)
    sysm = itf.iec_system
    c0 = sysm._conditioning_c_base.clone()
    gen = sysm.population.current_generation
    inj = next(i for i, g in enumerate(gen) if genotype_provenance(g)["origin"] == "init_inject")
    check("持ち帰る音は c* と別物", cos(gen[inj].embedding, c0) < 0.999)
    itf.return_to_gacha([inj], 6, progress=NOOP)
    check("ガチャ候補の c は出発点", all(cos(g.embedding, c0) > 0.9999
                                    for g in sysm._seed_selection_population))
    itf.select_seed_winner("候補 0", 0.4, progress=NOOP)
    check("第2段階の c* は出発点のまま", cos(sysm._conditioning_c_base, c0) > 0.9999)
    provs = [genotype_provenance(g) for g in sysm.population.current_generation]
    check("新しい個体はどれも選択の影響なし", not any(p["carries_selection"] for p in provs),
          str([p["carries_selection"] for p in provs]))
    # N で世代を進めてから持ち帰っても同じ
    itf.evolve_generation([2, 3], 0.0, 0.0, 1, p_mut=0.7, mutation_mu_min=0.15,
                          mutation_mu_max=0.35, random_sample_count=2, x_T_mode="shared",
                          progress=NOOP)
    itf.return_to_gacha([4], 6, progress=NOOP)
    itf.select_seed_winner("候補 2", 0.4, progress=NOOP)
    check("世代を進めてから持ち帰っても c* は出発点", cos(sysm._conditioning_c_base, c0) > 0.9999)
    rets = [e for e in log_of(tmp) if e["action"] == "return_to_gacha"]
    check("ログ：anchor_kept=True・c_star_changed=False",
          all(e.get("anchor_kept") is True and e.get("c_star_changed") is False for e in rets),
          str([(e.get("anchor_kept"), e.get("c_star_changed")) for e in rets]))
    check("ログ：持ち帰った音の出自が残る",
          all((e.get("source_provenance") or {}).get("origin") for e in rets))
    import subprocess
    json.dump(itf.session_meta, open(os.path.join(tmp, "session_meta.json"), "w"))
    json.dump([], open(os.path.join(tmp, "iec_history.json"), "w"))
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "check_session_log.py"), tmp],
                       capture_output=True, text=True)
    check("点検スクリプト：持ち帰っても c* は出発点のまま",
          "選択非反映: 持ち帰っても c* は出発点のまま" in r.stdout)

    print("\n[2] P：注入の音を持ち帰ると c* が置き換わり、選択の影響ありと記録される")
    tmp2 = tempfile.mkdtemp()
    itf2 = start(tmp2, feedback=True, follow=0.0)
    s2 = itf2.iec_system
    c0 = s2._conditioning_c_base.clone()
    gen = s2.population.current_generation
    # 代用のプール（50方向）には c* 自身も入っているので、注入がたまたま c* と同じ方向を
    # 引くことがある（実験では注入帯 0.39〜0.63 が c* 自身＝cos 1.0 を除くので起きない）。
    # c* と別の音を持ち帰る
    inj = next(i for i, g in enumerate(gen) if genotype_provenance(g)["origin"] == "init_inject"
               and cos(g.embedding, c0) < 0.999)
    target = gen[inj].embedding.clone()
    itf2.return_to_gacha([inj], 6, progress=NOOP)
    itf2.select_seed_winner("候補 0", 0.4, progress=NOOP)
    check("c* が持ち帰った音に置き換わる", cos(s2._conditioning_c_base, target) > 0.9999)
    provs = [genotype_provenance(g) for g in s2.population.current_generation]
    check("anchor_replaced=1", all(p["anchor_replaced"] == 1 for p in provs))
    check("新しい個体はすべて選択の影響あり（進化を経ていなくても）",
          all(p["carries_selection"] for p in provs))
    ret = [e for e in log_of(tmp2) if e["action"] == "return_to_gacha"][-1]
    check("ログ：c_star_changed=True・anchor_kept=False",
          ret.get("c_star_changed") is True and ret.get("anchor_kept") is False)

    print("\n[3] P：出発点そのものを持ち帰っても、置き換えとは数えない")
    tmp3 = tempfile.mkdtemp()
    itf3 = start(tmp3, feedback=True, follow=0.0)
    s3 = itf3.iec_system
    sp = next(i for i, g in enumerate(s3.population.current_generation)
              if genotype_provenance(g)["origin"] == "start_point")
    itf3.return_to_gacha([sp], 6, progress=NOOP)
    itf3.select_seed_winner("候補 0", 0.4, progress=NOOP)
    provs = [genotype_provenance(g) for g in s3.population.current_generation]
    check("anchor_replaced=0・選択の影響なし",
          all(p["anchor_replaced"] == 0 and not p["carries_selection"] for p in provs))
    ret = [e for e in log_of(tmp3) if e["action"] == "return_to_gacha"][-1]
    check("ログ：c_star_changed=False", ret.get("c_star_changed") is False)

    print("\n[4] 初期化の引き直し：世代番号が進み、ガチャの回数に数える")
    g_before = s3.population.generation_number
    itf3.run_seed_selection("", 6, per_candidate_c=True, progress=NOOP)
    itf3.select_seed_winner("候補 3", 0.4, progress=NOOP)
    check("世代番号が進む", s3.population.generation_number == g_before + 1,
          f"{g_before} → {s3.population.generation_number}")
    inits = [e for e in log_of(tmp3) if e["action"] == "initialization"]
    check("初期化ログに init_count と gacha_round",
          [e.get("init_count") for e in inits] == [1, 2]
          and inits[1].get("gacha_round") > inits[0].get("gacha_round"),
          str([(e.get("init_count"), e.get("gacha_round")) for e in inits]))
    labels = [e["label"] for e in log_of(tmp3) if e["action"] == "history_add"
              and e.get("source") == "gacha"]
    check("履歴の「ガチャn回目」が重ならない", len(labels) == len(set(labels)), str(labels))
    provs = [genotype_provenance(g) for g in s3.population.current_generation]
    check("引き直した後は選択の記録がリセット", not any(p["carries_selection"] for p in provs))

    print("\n[5] 音声ファイルは上書きしない")
    tmp5 = tempfile.mkdtemp()
    iec = StubIEC()
    iec.present_seconds = 0.5
    iec.presentation_source = {}
    wav = [np.random.default_rng(i).standard_normal(16000).astype(np.float32) for i in range(3)]
    res = [(None, w) for w in wav]
    p1 = AudioLDM_IEC.save_generation_audio(iec, res, tmp5, prefix="seed_selection")
    before = [open(p, "rb").read() for p in p1]
    res2 = [(None, -w) for w in wav]
    p2 = AudioLDM_IEC.save_generation_audio(iec, res2, tmp5, prefix="seed_selection")
    p3 = AudioLDM_IEC.save_generation_audio(iec, res2, tmp5, prefix="seed_selection")
    check("2回目は別名（_v2）", all("seed_selection_v2_gen000" in os.path.basename(p) for p in p2),
          os.path.basename(p2[0]))
    check("3回目は _v3", all("seed_selection_v3_gen000" in os.path.basename(p) for p in p3))
    check("1回目のファイルは中身が変わらない",
          [open(p, "rb").read() for p in p1] == before)
    check("全長版も別名で残る（提示版→全長の対応）",
          all(os.path.exists(iec.presentation_source[p]) for p in p1 + p2 + p3)
          and len({iec.presentation_source[p] for p in p1 + p2 + p3}) == 9)
    import re
    check("分析の走査正規表現に合う", all(re.search(r"_gen\d+_ind\d+\.wav$", iec.presentation_source[p])
                                     for p in p2))

    print("\n" + "=" * 56)
    print("✅ 全て成功" if ok else "❌ 失敗あり")
    print("=" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
