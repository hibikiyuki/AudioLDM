"""説明文プールの歌声の判定（build_semantic_pool.caption_has_vocals）の検証（モデル不要）。

2026-12-02 に判定を語の単位にし、否定の言い方を広げた。以前の判定（caption_has_vocals_v1）は
" rap" が "rapid" に当たり、「There are no voices in this song」のような歌のない説明文まで落としていた。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_semantic_pool import CAPTION_BLOCK, caption_has_vocals, caption_has_vocals_v1  # noqa: E402

# (説明文, 歌声ありか, 何を確かめるか)
CASES = [
    # 歌のない説明文は残す
    ("This classical song features a harpsichord. There are no voices in this song.", False, "no voices"),
    ("The tempo is fast with a lively electric guitar lead without any vocals.", False, "without any vocals"),
    ("This song does not have any vocals. A harp plays the melody.", False, "does not have any vocals"),
    ("This song doesn't have any vocals.", False, "doesn't（短縮形）"),
    ("There is no music nor vocals. Water splashes.", False, "nor vocals"),
    ("There are no lyrics in this song and no words being sung.", False, "no words being sung"),
    ("The music is rapid, controlled and intense.", False, "rapid は rap ではない"),
    ("The pianist plays rich chord voicings.", False, "voicing は voice ではない"),
    ("A tube screamer pedal adds drive to the guitar.", False, "tube screamer はエフェクター"),
    ("This could open a nighttime talk show.", False, "talk show"),
    # 歌声・話し声のある説明文は落とす
    ("A male singer sings this groovy melody.", True, "singer"),
    ("A male vocalist sings this mellow rap.", True, "rap"),
    ("A female soprano singer sings this high pitched melody.", True, "soprano singer（以前は no singer に当たって残っていた）"),
    ("The voice does not sing any lyrics. A synth plays.", True, "voice は否定されていない"),
    ("There is no percussion in this song, and a male voice sings softly.", True, "読点の前の no は効かない"),
    ("People chant and sing in unison.", True, "chant・sing（以前は拾えなかった）"),
    ("Solo harmonica playing blues licks, followed by a male voiceover.", True, "voiceover"),
    ("A man narrates a repair technique for a French horn.", True, "narrates"),
    ("A male instructor speaking over nylon string guitar.", True, "speaking"),
    ("A virtuosic male yodeler accompanied by an oompah band.", True, "yodeler"),
    ("Someone is beatboxing a reggaeton beat.", True, "beatboxing"),
    ("This song is a choral harmony.", True, "choral"),
]


def main() -> int:
    ok = True
    for cap, expect, what in CASES:
        got = caption_has_vocals(cap)
        mark = "✅" if got == expect else "❌"
        ok = ok and got == expect
        print(f"  {mark} {what}：{'歌声あり' if got else '歌声なし'}（期待：{'あり' if expect else 'なし'}）")
    # 以前の判定との違いが、直したかった例そのものであること
    check = [
        ("rapid は以前は落ちていた", caption_has_vocals_v1("The music is rapid.") is True),
        ("no voices は以前は落ちていた", caption_has_vocals_v1("There are no voices in this song.") is True),
        ("「there is no music」は音楽でないので除く", "there is no music" in CAPTION_BLOCK),
    ]
    for what, cond in check:
        print(f"  {'✅' if cond else '❌'} {what}")
        ok = ok and cond
    print("\n" + ("✅ 全て成功" if ok else "❌ 失敗あり"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
