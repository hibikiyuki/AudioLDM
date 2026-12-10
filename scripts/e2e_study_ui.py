"""実験用画面（audioldm/study_ui.py）を実際のモデルで通す確認（GPU 環境で実行）。

  HF_HOME=/tmp/huggingface_cache NUMBA_CACHE_DIR=/tmp/numba_cache python scripts/e2e_study_ui.py

P で 左（選ぶ・選び直す）→右→選ぶ→次へ→（早すぎる左へ戻る）→次へ→左へ戻る→左の出し直し→右を続ける→
左へ戻る→右→選ぶ・取り消し→出し直し→右→決める、T で 生成→★・取り消し→★→決める を行い（study_v15）、
各操作の時間・状況欄の文・点検スクリプトの結果を出す。
"""
import json, os, sys, time
sys.path.insert(0, "/workspaces/AudioLDM")
from audioldm.study_ui import create_study_interface
from audioldm.prompt_pool import load_pool_json

pj = "scripts/outputs/semantic_pool/semantic_pool_captions.json"
out = "./output/e2e_study_ui"
common = dict(model_name="musicldm", backend="musicldm", duration=None, output_dir=out,
              translate_backend="none", ddim_steps=50, present_seconds=5.12,
              participant_id="E2E", order="PNT")

t0 = time.time()
demo, c = create_study_interface(
    "two_axis", population_size=6, method_label="方法A", task_keyword="元気の出る曲",
    injection_band=(-1.0, 0.7), prompt_pool=load_pool_json(pj), pool_embeddings_path=pj,
    anchor_follow=0.6, selection_feedback=True, condition="P", **common)
print("build", round(time.time() - t0, 1), "s")
for step, fn in [("left", lambda: c.generate_left()), ("pick", lambda: c.pick_left(1)),
                 ("repick", lambda: c.pick_left(2)), ("start", lambda: c.start_right(2)),
                 ("sel1", lambda: c.toggle_right(1, [])[1]), ("sel3", lambda: c.toggle_right(3, [1])[1]),
                 ("next", lambda: c.next_right([1, 3])), ("back_early", lambda: c.back_left([0])),
                 ("next2", lambda: c.next_right([2])), ("back", lambda: c.back_left([0])),
                 ("redraw", lambda: c.back_left([0])), ("resume", lambda: c.next_right([0])),
                 ("back2", lambda: c.back_left([1])),
                 ("pick2", lambda: c.pick_left(4)), ("start2", lambda: c.start_right(4)),
                 ("sel5", lambda: c.toggle_right(5, [])[1]), ("unsel5", lambda: c.toggle_right(5, [5])[1]),
                 ("redraw", lambda: c.generate_left()), ("pick3", lambda: c.pick_left(0)),
                 ("start3", lambda: c.start_right(0)),
                 ("decide", lambda: c.decide(c.history_choices()[0], text_mode=False))]:
    t = time.time(); msg = fn()
    print(f"[P {step}] {time.time() - t:5.1f}s  {msg}")
print("files exist:", all(os.path.exists(p) for p in c.left_paths + c.right_paths))
print("history:", c.history_choices())
sd = c.itf.session_dir
meta = json.load(open(os.path.join(sd, "session_meta.json")))
print("meta:", {k: meta.get(k) for k in ("ui", "n_candidates_left", "condition", "selection_feedback")})
os.system(f"python scripts/check_session_log.py {sd} | tail -25")

demo, t = create_study_interface("text_baseline", population_size=6, method_label="方法B",
                                 task_keyword="元気の出る曲", condition="T", **common)
print("[T]", t.generate_text("bright energetic pop with drums"))
print("[T]", t.star(1), t.star(1), t.star(4))
print("[T] first:", t.text_first_pick and t.text_first_pick.get("label"))
print("[T]", t.decide(t.history_choices()[0], text_mode=True))
print("T files exist:", all(os.path.exists(p) for p in t.text_paths))
