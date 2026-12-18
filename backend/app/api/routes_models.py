"""Model pack manager API (app/model_manager.py): list with licence/sizes, install (owner approval, trusted UI),
pause/resume/cancel, versions, rollback. Nothing downloads without `approved_by` and the per-session UI header."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Header
from pydantic import BaseModel

from .. import config, egress, model_manager, storage
from ..l23 import trust
from ..l23.voice_runtime import models_dir as voice_models_dir

router = APIRouter(prefix="/api/model-packs", tags=["model-packs"])
_mgr: Optional[model_manager.ModelManager] = None


def _pack_dir(pack_id: str) -> Path:
    if pack_id == "ace_base":
        return Path(config.ACE_STEP_DIR) / "checkpoints" / model_manager.PACKS[pack_id]["subdir"]
    pack = model_manager.PACKS[pack_id]
    if pack.get("hf_cache"):  # Demucs reads its weights from the Hugging Face cache (offline, pinned snapshot)
        from ..features import _hf_hub_dir
        return _hf_hub_dir() / f"models--{pack['repo'].replace('/', '--')}" / "snapshots" / pack["revision"]
    return voice_models_dir() / pack["subdir"]


def get_manager() -> model_manager.ModelManager:
    global _mgr
    if _mgr is None:
        tmp = storage.active_path("temp", Path(config.DATA_DIR)) / "model_downloads"
        quota = os.getenv("L23_MODEL_QUOTA_BYTES")
        _mgr = model_manager.ModelManager(_pack_dir, tmp, quota_bytes=int(quota) if quota and quota.isdigit() else None)
    return _mgr


def set_manager_for_tests(m: Optional[model_manager.ModelManager]) -> None:
    global _mgr
    _mgr = m


class InstallBody(BaseModel):
    approved_by: str
    with_optional: bool = False


@router.get("")
def list_packs() -> dict:
    return {"offline": egress.is_offline(), "voice_models_dir": str(voice_models_dir()), "packs": get_manager().list_packs()}


@router.get("/{pack_id}")
def pack(pack_id: str, verify: bool = False) -> dict:
    return get_manager().describe(pack_id, verify_hash=verify)


@router.post("/{pack_id}/install")
def install(pack_id: str, body: InstallBody, x_ui: Optional[str] = Header(None, alias=trust.UI_SESSION_HEADER)) -> dict:
    trust.require_trusted(x_ui, "installing a model pack")
    return get_manager().start_install(pack_id, body.approved_by, body.with_optional)


@router.post("/{pack_id}/pause")
def pause(pack_id: str, x_ui: Optional[str] = Header(None, alias=trust.UI_SESSION_HEADER)) -> dict:
    trust.require_trusted(x_ui, "pausing a model download")
    get_manager().pause(pack_id)
    return get_manager().progress(pack_id)


@router.post("/{pack_id}/cancel")
def cancel(pack_id: str, x_ui: Optional[str] = Header(None, alias=trust.UI_SESSION_HEADER)) -> dict:
    trust.require_trusted(x_ui, "canceling a model download")
    get_manager().cancel(pack_id)
    return get_manager().progress(pack_id)


@router.get("/{pack_id}/versions")
def versions(pack_id: str) -> dict:
    return get_manager().versions(pack_id)


@router.post("/{pack_id}/rollback")
def rollback(pack_id: str, x_ui: Optional[str] = Header(None, alias=trust.UI_SESSION_HEADER)) -> dict:
    trust.require_trusted(x_ui, "rolling back a model pack")
    return get_manager().rollback(pack_id)
