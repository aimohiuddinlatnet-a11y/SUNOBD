"""L23 Cinematic Score Studio backend (additive; see docs/VID_ARCHITECTURE.md).

WP-01 provides models, store (vs_* tables), revisions and rights. The REST router belongs to WP-08; until it exists
register_video_score(app) does nothing and returns False.
"""
from __future__ import annotations


def register_video_score(app) -> bool:
    """Register the video-score router on `app` once WP-08 provides video_score/router.py; no-op before that."""
    try:
        from .router import router  # type: ignore[import-not-found]  # WP-08
    except ModuleNotFoundError as e:
        if e.name != f"{__name__}.router":
            raise
        return False
    app.include_router(router)
    return True


__all__ = ["register_video_score"]
