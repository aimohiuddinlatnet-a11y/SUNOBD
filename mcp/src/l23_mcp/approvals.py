"""One-time approvals for the mutating arrange/correct tools (WP-25C, docs/VID_MCP_TOOLS.md).

A mutating tool never acts on its first call. It records a PROPOSAL here and returns a server-generated approval id.
The approval id is a random token held only in this process; it is bound to the tool kind, the project, the exact
revision the proposal was made against and a sha256 of the exact change. It expires, can be used once, and a string the
client invents (or one that belongs to another project/tool/change) is refused with a typed error. Nothing is
persisted: a restart invalidates every open proposal.

Honest limit: the approval proves that the SAME session that proposed the change confirmed it with the exact hash. The
human gate is the MCP host's per-tool-call permission prompt (and the desktop app for rights); this module makes the
two-step flow unforgeable and auditable, it cannot make an autonomous agent ask a human.
"""
from __future__ import annotations

import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .plans import canonical_hash

APPROVAL_TTL_S = 300
MAX_PROPOSALS = 500
MAX_JOURNAL = 1000
APPROVAL_RE = re.compile(r"^apr_[A-Za-z0-9_-]{20,64}$")


class ApprovalError(Exception):
    """Typed failure. `code` is a backend ErrorCode name; `details.reason` carries the approval-specific reason."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None, retryable: bool = False,
                 hint: str = ""):
        super().__init__(message)
        self.code, self.message, self.details, self.retryable, self.hint = code, message, details or {}, retryable, hint


def _policy(reason: str, message: str, hint: str, **details: Any) -> ApprovalError:
    return ApprovalError("POLICY_VIOLATION", message, {"reason": reason, **details}, False, hint)


@dataclass
class Proposal:
    approval_id: str
    kind: str
    project_id: str
    revision_id: str
    change: dict[str, Any]
    change_hash: str
    summary: dict[str, Any]
    created_at: float
    expires_at: float
    state: str = "pending"          # pending | used
    used_at: float | None = None
    result: dict[str, Any] = field(default_factory=dict)

    def current_hash(self) -> str:
        return canonical_hash({"kind": self.kind, "project_id": self.project_id, "revision_id": self.revision_id,
                               "change": self.change})


class ApprovalStore:
    def __init__(self, clock: Callable[[], float] = time.time, ttl: float = APPROVAL_TTL_S):
        self.clock, self.ttl = clock, ttl
        self._p: dict[str, Proposal] = {}
        self.journal: list[dict[str, Any]] = []

    # -- proposals -------------------------------------------------------------------------------------------------
    def _gc(self) -> None:
        now = self.clock()
        for k in [k for k, v in self._p.items() if v.expires_at + 3600 <= now]:
            del self._p[k]                     # expired ones stay an hour so "expired" can be told from "unknown"
        while len(self._p) >= MAX_PROPOSALS:
            del self._p[next(iter(self._p))]

    def propose(self, kind: str, project_id: str, revision_id: str, change: dict[str, Any],
                summary: dict[str, Any]) -> Proposal:
        self._gc()
        now = self.clock()
        pr = Proposal("apr_" + secrets.token_urlsafe(24), kind, project_id, revision_id, change, "", summary, now,
                      now + self.ttl)
        pr.change_hash = pr.current_hash()
        self._p[pr.approval_id] = pr
        self.record(project_id, "proposed", kind, revision_id, pr.change_hash, approval=pr.approval_id)
        return pr

    def peek(self, approval_id: Any, project_id: str, kinds: tuple[str, ...] | None = None) -> Proposal:
        """Validate without consuming (used by preview and as the first half of consume)."""
        if not isinstance(approval_id, str) or not APPROVAL_RE.match(approval_id):
            raise _policy("APPROVAL_UNKNOWN", "approval_id is not a valid approval issued by this server",
                          "Propose the change again to obtain an approval id.")
        pr = self._p.get(approval_id)
        if pr is None:
            raise _policy("APPROVAL_UNKNOWN", "approval_id was not issued by this server (forged, or the server "
                          "restarted)", "Propose the change again to obtain an approval id.")
        if pr.project_id != project_id or (kinds is not None and pr.kind not in kinds):
            raise _policy("APPROVAL_MISMATCH", "this approval belongs to another project or another kind of change",
                          "Use the approval id with the tool and project it was issued for.")
        if pr.state == "used":
            raise _policy("APPROVAL_ALREADY_USED", "this approval was already used (approvals are single-use)",
                          "Propose the change again if it should be repeated.")
        if pr.expires_at <= self.clock():
            raise _policy("APPROVAL_EXPIRED", "this approval has expired", "Propose the change again.")
        if pr.current_hash() != pr.change_hash:
            raise _policy("APPROVAL_HASH_MISMATCH", "the stored change no longer matches its approval hash",
                          "Propose the change again.")
        return pr

    def consume(self, approval_id: Any, project_id: str, expected_hash: Any, current_revision_id: str,
                kinds: tuple[str, ...] | None = None) -> Proposal:
        """Validate and mark used in one synchronous step (no await between the checks and the mark)."""
        pr = self.peek(approval_id, project_id, kinds)
        if not isinstance(expected_hash, str) or expected_hash != pr.change_hash:
            raise _policy("APPROVAL_HASH_MISMATCH", "expected_hash does not equal the proposal's change_hash",
                          "Pass the change_hash returned with the proposal, unmodified.")
        if current_revision_id != pr.revision_id:
            raise ApprovalError("ARRANGEMENT_CONFLICT", "the project moved to another revision after this was proposed",
                                {"reason": "STALE_REVISION", "proposed_on": pr.revision_id,
                                 "current": current_revision_id}, False, "Propose the change again on the current revision.")
        pr.state, pr.used_at = "used", self.clock()
        return pr

    # -- journal (what the MCP server did; the backend revision log carries the same change_hash in op meta) --------
    def record(self, project_id: str, event: str, kind: str, revision_id: str | None, change_hash: str,
               approval: str | None = None, **extra: Any) -> None:
        self.journal.append({"seq": len(self.journal) + 1, "ts": self.clock(), "actor": "mcp", "event": event,
                             "kind": kind, "project_id": project_id, "revision_id": revision_id,
                             "change_hash": change_hash,
                             "approval_ref": canonical_hash(approval)[:12] if approval else None, **extra})
        del self.journal[:-MAX_JOURNAL]

    def entries(self, project_id: str, limit: int = 50) -> list[dict[str, Any]]:
        return [e for e in self.journal if e["project_id"] == project_id][-limit:]
