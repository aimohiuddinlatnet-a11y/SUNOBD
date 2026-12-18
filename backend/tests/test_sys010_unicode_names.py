"""SYS-010: file names made from Bangla / Cyrillic / CJK / Arabic titles keep their letters AND combining marks."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api.routes_stems import _safe_name  # noqa: E402
from app.track_store import _sanitize  # noqa: E402


def test_bangla_vowel_signs_survive():
    assert _sanitize("আমার সোনার বাংলা") == "আমার_সোনার_বাংলা"
    assert "গান" in _sanitize("Gaan গান Песня 歌")  # া (U+09BE) is a combining mark, not \w
    assert _safe_name("গান বাংলা") == "গান_বাংলা"


def test_other_scripts_and_unsafe_chars():
    assert _sanitize("Тихий Дон — ночь") == "Тихий_Дон_ночь"
    assert _sanitize("夜空の下で 你好世界") == "夜空の下で_你好世界"
    assert _sanitize("हिन्दी गाना") == "हिन्दी_गाना"
    assert _sanitize("a/b\\c:d..e") == "a_b_c_d_e"
    assert _sanitize("???") == "track" and _sanitize("") == "track"
