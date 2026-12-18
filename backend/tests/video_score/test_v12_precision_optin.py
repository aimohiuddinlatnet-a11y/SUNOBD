"""V12: the Precision 8 % stretch is an explicit per-project opt-in, scoped to jobs; Scene Sync stays at 6 %."""
from app.video_score import jobs
from app.video_score import scoring_config as sc
from app.video_score import store
from app.video_score.models import ProjectSettings


def _proj(mode, flag):
    return {"id": "p1", "mode": mode, "settings": {"precision_extended_stretch": flag}}


def test_job_scope_follows_the_project_setting(monkeypatch):
    for mode, flag, want_limit, want_ext in [("precision", True, 0.08, True), ("precision", False, 0.06, False),
                                             ("scene_sync", True, 0.06, False), ("emotional", True, 0.03, False)]:
        monkeypatch.setattr(store, "get_project", lambda pid, _m=mode, _f=flag: _proj(_m, _f))
        with jobs._stretch_scope("p1"):
            pol = sc.policy_for(mode)
            assert pol.stretch_limit == want_limit and pol.extended is want_ext
        assert sc.policy_for("precision").stretch_limit == 0.06            # scope always restored
    with jobs._stretch_scope(None):
        assert sc.policy_for("precision").stretch_limit == 0.06


def test_setting_defaults_off_and_is_strict_bool():
    assert ProjectSettings().precision_extended_stretch is False
    assert ProjectSettings.model_validate({"precision_extended_stretch": True}).precision_extended_stretch is True
    import pytest
    with pytest.raises(Exception):
        ProjectSettings.model_validate({"precision_extended_stretch": "yes"})


def test_arrange_request_accepts_only_known_owner_cluster_treatments():
    import pytest
    from pydantic import ValidationError

    from app.video_score.router import _Arrange
    ok = _Arrange.model_validate({"cluster_treatments": {"cue-001.cluster.hit-002..hit-011": "CONTINUOUS_PHRASE"}})
    assert ok.model_dump()["cluster_treatments"] == {"cue-001.cluster.hit-002..hit-011": "CONTINUOUS_PHRASE"}
    assert _Arrange.model_validate({}).cluster_treatments is None
    with pytest.raises(ValidationError):
        _Arrange.model_validate({"cluster_treatments": {"x": "DROP_HITS"}})        # no treatment can silently drop hits
