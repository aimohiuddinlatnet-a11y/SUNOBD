"""Typed, strict schemas for the Cinematic Score Studio (docs/VID_ARCHITECTURE.md section 3).

Every model forbids unknown fields and runs in pydantic strict mode (no str->int or float->int coercion), so a
payload with a stray or mistyped field is rejected instead of silently stored. All times are integer microseconds
(`*_us`) or samples, never float seconds. `schema_version` is a literal: a payload from another version fails.
Enums are plain `Literal` strings so the JSON wire form needs no conversion.
"""
from __future__ import annotations

import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, model_validator

SCHEMA_VERSION = 1

Mode = Literal["emotional", "scene_sync", "precision"]
BoundaryType = Literal["cut", "fade", "dissolve", "start", "end"]
CueRole = Literal["intro", "build", "hit", "climax", "release", "outro", "ambient"]
GenStatus = Literal["none", "queued", "done", "stale", "failed"]
HitKind = Literal["cut", "accent", "impact", "climax", "ending"]
SnapMode = Literal["beat", "onset", "downbeat", "free"]
CurveKind = Literal["visual", "target", "music"]
Author = Literal["user", "system", "mcp"]
RevisionOp = Literal[
    "project.create", "cuesheet.draft", "cue.update", "cue.move", "cue.add", "cue.delete", "cue.split", "cue.merge", "hit.add",
    "hit.update", "hit.remove", "settings.update", "curve.update", "take.select"]
AssetStatus = Literal["pending", "ingesting", "ready", "failed", "deleted"]
HitClass = Literal["mandatory", "preferred", "optional"]
HitOrigin = Literal["scene", "user", "vlm", "system"]
HitRecipe = Literal["cut_hit", "cut_change", "dissolve_swell", "fade_out_in", "hold"]
HitClassSource = Literal["default", "user"]
HIT_CLASSES: tuple[str, ...] = ("mandatory", "preferred", "optional")


class Strict(BaseModel):
    """Base: unknown fields rejected, strict types, assignment re-validated."""
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)

    def to_json(self) -> str:
        """Canonical JSON (sorted keys, no spaces): identical models give identical bytes."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


Unit = Field(ge=0.0, le=1.0)
Us = Field(ge=0)


class Attestation(Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    owns_or_licensed: StrictBool
    third_party_music_present: StrictBool
    allow_reference_audio: StrictBool = False
    third_party_music_licensed: StrictBool = False  # separately licensed third-party music (architecture 12.2)
    expires_at: Optional[StrictStr] = None  # ISO-8601; omitted = no expiry (same convention as source_rights)


class VideoAsset(Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: StrictStr
    created_at: StrictStr
    path: StrictStr  # managed copy or user reference; never returned to clients nor audited
    sha256: StrictStr
    container: StrictStr = ""
    video_codec: StrictStr = ""
    width: StrictInt = Field(default=0, ge=0)
    height: StrictInt = Field(default=0, ge=0)
    fps_num: StrictInt = Field(default=0, ge=0)
    fps_den: StrictInt = Field(default=1, ge=1)
    frame_count: StrictInt = Field(default=0, ge=0)
    duration_us: StrictInt = Us
    vfr: StrictBool = False
    audio_present: StrictBool = False
    audio_codec: StrictStr = ""
    sample_rate: StrictInt = Field(default=0, ge=0)
    channels: StrictInt = Field(default=0, ge=0)
    rotation: Literal[0, 90, 180, 270] = 0
    rights_attestation_id: Optional[StrictStr] = None
    proxy_path: Optional[StrictStr] = None
    thumbs_dir: Optional[StrictStr] = None
    status: AssetStatus = "pending"


class SceneSegment(Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: StrictStr
    video_id: StrictStr
    idx: StrictInt = Field(ge=0)
    start_frame: StrictInt = Field(ge=0)
    end_frame: StrictInt = Field(ge=0)
    start_us: StrictInt = Us
    end_us: StrictInt = Us
    boundary_type: BoundaryType = "cut"
    boundary_conf: float = Unit
    thumb_path: Optional[StrictStr] = None
    motion_mean: Optional[float] = None
    motion_peak: Optional[float] = None
    brightness_mean: Optional[float] = None
    brightness_delta: Optional[float] = None
    vlm_emotion: Optional[StrictStr] = None
    vlm_intensity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    vlm_summary: Optional[StrictStr] = None  # may describe the footage: never audited or logged
    vlm_model: Optional[StrictStr] = None  # "none" when only OpenCV heuristics ran
    user_edited: StrictBool = False

    @model_validator(mode="after")
    def _order(self) -> "SceneSegment":
        if self.end_us < self.start_us or self.end_frame < self.start_frame:
            raise ValueError("scene end precedes start")
        return self


class IntensityCurve(Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: StrictStr
    video_id: Optional[StrictStr] = None
    project_id: Optional[StrictStr] = None
    kind: CurveKind
    sample_hz: StrictInt = Field(default=10, ge=1, le=1000)
    values: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def _owner(self) -> "IntensityCurve":
        if (self.video_id is None) == (self.project_id is None):
            raise ValueError("exactly one of video_id / project_id is required")
        if any(not 0.0 <= v <= 1.0 for v in self.values):
            raise ValueError("curve values must be in 0..1")
        return self


class Cue(Strict):
    id: StrictStr
    idx: StrictInt = Field(ge=0)
    start_us: StrictInt = Us
    end_us: StrictInt = Us
    scene_ids: list[StrictStr] = Field(default_factory=list)
    title: StrictStr = ""
    role: CueRole = "ambient"
    prompt: StrictStr = ""  # text for ACE-Step: never audited or logged
    tempo_bpm: Optional[float] = Field(default=None, gt=0)
    key: Optional[StrictStr] = None
    instruments: list[StrictStr] = Field(default_factory=list)
    intensity_start: float = Field(default=0.5, ge=0.0, le=1.0)
    intensity_end: float = Field(default=0.5, ge=0.0, le=1.0)
    vocal: StrictBool = False
    lyrics: StrictStr = ""
    seed: Optional[StrictInt] = None
    locked: StrictBool = False
    gen_status: GenStatus = "none"
    take_id: Optional[StrictStr] = None
    take_ids: list[StrictStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def _order(self) -> "Cue":
        if self.end_us <= self.start_us:
            raise ValueError("cue end must be after start")
        return self


class HitPoint(Strict):
    id: StrictStr
    cue_id: StrictStr
    target_us: StrictInt = Us
    kind: HitKind
    weight: float = Field(default=0.5, ge=0.0, le=1.0)
    tolerance_ms: StrictInt = Field(default=40, ge=0)
    snap: SnapMode = "beat"
    achieved_us: Optional[StrictInt] = None
    error_ms: Optional[float] = None
    # WP-16 (additive; schema_version stays 1; old payloads without these keys still load). The model defaults are a
    # mode-independent fallback; drafting and legacy loading apply the per-mode default (cuesheet.default_hit_class).
    # class_source "user" marks a class the user set: system or automatic drafting must never overwrite it.
    hit_class: HitClass = "preferred"
    origin: HitOrigin = "scene"
    accent_ok: StrictBool = True  # False: no added accent (ACCENT_AI / ACCENT_SYNTH) may be placed for this hit
    recipe: Optional[HitRecipe] = None
    class_source: HitClassSource = "default"


class CueSheet(Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    video_id: StrictStr
    duration_us: StrictInt = Field(default=0, ge=0)  # 0 = unconstrained
    fps: StrictStr = ""  # "num/den", e.g. "25/1"
    cues: list[Cue] = Field(default_factory=list)
    hit_points: list[HitPoint] = Field(default_factory=list)
    target_curve_ref: Optional[StrictStr] = None
    global_: dict[str, Any] = Field(default_factory=dict, alias="global")

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True, populate_by_name=True)

    @model_validator(mode="after")
    def _consistent(self) -> "CueSheet":
        ids = [c.id for c in self.cues]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate cue id")
        hids = [h.id for h in self.hit_points]
        if len(set(hids)) != len(hids):
            raise ValueError("duplicate hit point id")
        known = set(ids)
        for h in self.hit_points:
            if h.cue_id not in known:
                raise ValueError("hit point references an unknown cue")
        for c in self.cues:
            if self.duration_us and c.end_us > self.duration_us:
                raise ValueError("cue extends past the video duration")
        return self

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json", by_alias=True), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True)


class Ducking(Strict):
    depth_db: float = Field(default=9.0, ge=0.0, le=40.0)
    attack_ms: StrictInt = Field(default=80, ge=0)
    release_ms: StrictInt = Field(default=400, ge=0)


class ProjectSettings(Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    genre: StrictStr = ""
    mood: StrictStr = ""
    instruments: list[StrictStr] = Field(default_factory=list)
    tempo_bpm: Optional[float] = Field(default=None, gt=0)  # None = auto
    intensity: float = Field(default=0.5, ge=0.0, le=1.0)
    opening: StrictStr = ""
    development: StrictStr = ""
    climax_us: Optional[StrictInt] = Field(default=None, ge=0)
    climax_scene_id: Optional[StrictStr] = None
    ending: Literal["hard_stop", "ring_out", "fade"] = "fade"
    vocal: StrictBool = False
    reference_traits: list[StrictStr] = Field(default_factory=list)  # text descriptors only
    sync_strength: float = Field(default=0.5, ge=0.0, le=1.0)
    ducking: Ducking = Field(default_factory=Ducking)
    # Opt-in (Precision mode only): allow up to 8 % local stretch instead of the strict 6 % default. Off unless the user
    # turns it on; recorded in every sync report and export metadata (scoring_config.extended_stretch).
    precision_extended_stretch: StrictBool = False


class ScoreProject(Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: StrictStr
    video_id: StrictStr
    name: StrictStr = Field(min_length=1, max_length=200)
    mode: Mode
    current_revision_id: Optional[StrictStr] = None
    settings: ProjectSettings = Field(default_factory=ProjectSettings)
    rights_flags: dict[str, StrictBool] = Field(default_factory=dict)
    created_at: StrictStr = ""


class Revision(Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: StrictStr
    project_id: StrictStr
    parent_id: Optional[StrictStr] = None
    seq: StrictInt = Field(ge=1)
    created_at: StrictStr
    author: Author
    op: RevisionOp
    op_payload: dict[str, Any] = Field(default_factory=dict)
    cuesheet_sha256: StrictStr


class Take(Strict):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: StrictStr
    cue_id: StrictStr
    project_id: StrictStr
    audio_path: StrictStr  # never audited or returned to clients
    sample_rate: StrictInt = Field(gt=0)
    duration_samples: StrictInt = Field(ge=0)
    ace_task: Literal["text2music", "repaint", "cover"] = "text2music"
    ace_model: StrictStr = ""  # effective model as reported by the engine
    params: dict[str, Any] = Field(default_factory=dict)
    seed: Optional[StrictInt] = None
    onsets: list[float] = Field(default_factory=list)
    beats: list[float] = Field(default_factory=list)
    created_at: StrictStr = ""
