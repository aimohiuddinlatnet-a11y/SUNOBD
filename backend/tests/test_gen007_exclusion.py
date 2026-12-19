"""GEN-007: a 'what to avoid' text is mapped to the one ACE-Step control that exists (lm_negative_prompt) and flagged as soft
guidance / not applied / not mapped on the take. Mapping logic only; the real-engine run is qa/evidence/5090/audit/batchZ_wp6."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import ace_checks  # noqa: E402


def test_no_text_means_no_guidance_and_the_engine_default_is_ignored():
    assert ace_checks.exclusion_guidance({}) is None
    assert ace_checks.exclusion_guidance({"lm_negative_prompt": "NO USER INPUT", "thinking": True}) is None
    assert ace_checks.exclusion_guidance({"lm_negative_prompt": "   "}) is None


def test_thinking_on_is_soft_guidance_never_a_guarantee():
    g = ace_checks.exclusion_guidance({"lm_negative_prompt": "drums", "thinking": True})
    assert g["status"] == "soft_guidance" and g["acts"] is True and g["guarantee"] is False
    assert g["engine_param"] == "lm_negative_prompt" and g["lm_cfg_scale"] == 2.5
    w = ace_checks.exclusion_warnings(g)
    assert len(w) == 1 and w[0].startswith("exclusion_soft_guidance") and "not guaranteed" in w[0]


def test_thinking_off_or_unit_cfg_means_not_applied_and_says_so():
    off = ace_checks.exclusion_guidance({"lm_negative_prompt": "vocals"})
    assert off["status"] == "not_applied" and off["acts"] is False and "thinking" in off["note"]
    unit = ace_checks.exclusion_guidance({"lm_negative_prompt": "vocals", "thinking": True, "lm_cfg_scale": 1.0})
    assert unit["status"] == "not_applied" and "guidance scale" in unit["note"]
    assert ace_checks.exclusion_warnings(off)[0].startswith("exclusion_not_applied")


def test_a_plain_negative_prompt_is_not_an_ace_control():
    g = ace_checks.exclusion_guidance({"negative_prompt": "guitar", "thinking": True})
    assert g["status"] == "not_mapped" and g["engine_param"] is None and g["acts"] is False
    assert ace_checks.exclusion_warnings(g)[0].startswith("exclusion_not_mapped")
    assert ace_checks.exclusion_warnings(None) == []


def test_generation_queue_stores_the_guidance_on_the_take():
    """The take params carry `exclusion` and its warning (wiring in gen_queue's ACE save path)."""
    src = (Path(__file__).resolve().parents[1] / "app" / "gen_queue.py").read_text(encoding="utf-8")
    assert "ace_checks.exclusion_guidance(request)" in src and 'params["exclusion"] = guidance' in src
