"""L23 rights / consent / audit / error layer (additive; does not modify upstream modules)."""
from __future__ import annotations

from .errors import ErrorCode, L23Error, install_error_handlers


def register_l23(app) -> None:
    from .router import router
    install_error_handlers(app)
    app.include_router(router)


__all__ = ["ErrorCode", "L23Error", "register_l23"]
