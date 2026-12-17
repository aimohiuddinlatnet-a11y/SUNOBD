"""L23 rights / consent / audit / error layer (additive; does not modify upstream modules)."""
from __future__ import annotations

from .errors import ErrorCode, L23Error, install_error_handlers


def register_l23(app) -> None:
    from .router import router
    from .voice_router import router as voice_router
    from .trust import McpNeverTrustedMiddleware
    install_error_handlers(app)
    app.add_middleware(McpNeverTrustedMiddleware)  # WP-03: MCP can never hold the UI session
    app.include_router(router)
    app.include_router(voice_router)


__all__ = ["ErrorCode", "L23Error", "register_l23"]
