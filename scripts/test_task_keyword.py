"""お題のキーワード（--task_keyword）の検証（モデル不要）。

- 両条件の画面上部に、同じ文言でお題が出る
- キーワードを指定しなければ何も出ない
- session_meta.json と各ログに記録される
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import audioldm.iec_gradio as ig  # noqa: E402
from audioldm.iec_demo_gradio import (  # noqa: E402
    create_demo_interface, create_text_baseline_interface)
from test_iec_final_and_autosave import StubSystem  # noqa: E402

KEYWORD = "元気の出る曲"


def banners(demo) -> list:
    return [b.value for b in demo.blocks.values()
            if isinstance(b, gr.Markdown) and "お題" in str(b.value)]


def main() -> int:
    ok = True

    def check(label: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        print(f"  {'✅' if cond else '❌'} {label}{(' / ' + detail) if detail else ''}")
        ok = ok and cond

    ig.AudioLDM_IEC = lambda **kw: StubSystem()
    tmp = tempfile.mkdtemp()

    print("[1] 両条件の画面にお題が出る")
    b1 = banners(create_demo_interface(translate_backend="none", output_dir=tmp, task_keyword=KEYWORD))
    b2 = banners(create_text_baseline_interface(translate_backend="none", output_dir=tmp,
                                                task_keyword=KEYWORD))
    check("提案条件に1つ", len(b1) == 1 and KEYWORD in b1[0], str(b1))
    check("手打ち条件に1つ", len(b2) == 1 and KEYWORD in b2[0])
    check("文言が両条件で同一", b1 == b2)

    print("\n[2] 指定しなければ出ない")
    check("提案条件", banners(create_demo_interface(translate_backend="none", output_dir=tmp)) == [])
    check("手打ち条件",
          banners(create_text_baseline_interface(translate_backend="none", output_dir=tmp)) == [])

    print("\n[3] セッションとログに記録される")
    itf = ig.IECInterface(translate_backend="none", output_dir=tmp, task_keyword=KEYWORD)
    itf._log({"action": "dummy"})
    meta = json.load(open(os.path.join(itf.session_dir, "session_meta.json"), encoding="utf-8"))
    log = json.load(open(os.path.join(itf.session_dir, "interaction_log.json"), encoding="utf-8"))
    check("session_meta.json", meta.get("task_keyword") == KEYWORD)
    check("各ログのエントリ", log[0].get("task_keyword") == KEYWORD)

    print("\n" + "=" * 56)
    print("✅ 全て成功" if ok else "❌ 失敗あり")
    print("=" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
