"""L23 reference-music analysis and style profiles (REF-002/005/007/008/009). CPU only, local only."""
from __future__ import annotations


def register_style(app) -> bool:
    from .router import router
    app.include_router(router)
    return True


__all__ = ["register_style"]
