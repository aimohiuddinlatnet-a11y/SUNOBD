"""Track history / parents and remixes (LIB-006): the lineage graph of a library track.

A take's parent is recorded in its own params by the generators: ``continues`` (Continue the song), ``cover_of``
(cover), ``retake_of`` (retake), ``ref_track_id`` (reference/remix from a library track). Stems and MIDI derived from the
track are its stem/midi children. Nothing is inferred beyond those recorded links.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from . import db

RELATIONS = (("continues", "continue"), ("cover_of", "cover"), ("retake_of", "retake"), ("ref_track_id", "remix"))
MAX_NODES = 500


def _num(v: Any) -> Optional[int]:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def parent_of(params: dict) -> Optional[tuple[int, str]]:
    for key, rel in RELATIONS:
        pid = _num(params.get(key))
        if pid is not None:
            return pid, rel
    return None


def _node(row, role: str) -> dict:
    return {"id": row["id"], "title": row["title"], "model": row["model"], "created_at": row["created_at"],
            "in_trash": row["deleted_at"] is not None, "role": role}


def lineage(track_id: int) -> Optional[dict]:
    """{track_id, nodes[{id,title,model,created_at,role}], edges[{from,to,relation}], stems[], midi[]}.
    Roles: self | ancestor | descendant. An ancestor that no longer exists is a node with missing=true."""
    row = db.get_track(track_id)
    if row is None:
        return None
    nodes: dict[int, dict] = {track_id: _node(row, "self")}
    edges: list[dict] = []
    # ancestors: follow the recorded parent links upward (cycle-safe)
    cur, seen = row, {track_id}
    while True:
        par = parent_of(json.loads(cur["params_json"] or "{}"))
        if par is None:
            break
        pid, rel = par
        edges.append({"from": pid, "to": cur["id"], "relation": rel})
        if pid in seen:
            break
        seen.add(pid)
        prow = db.get_track(pid)
        if prow is None:
            nodes[pid] = {"id": pid, "title": "", "model": "", "created_at": "", "in_trash": False, "role": "ancestor", "missing": True}
            break
        nodes[pid] = _node(prow, "ancestor")
        cur = prow
    # descendants: every track whose recorded parent is already in the graph, breadth first
    parents_of_all: dict[int, tuple[int, str]] = {}
    for r in db.get_db().execute("SELECT id, params_json FROM tracks").fetchall():
        try:
            par = parent_of(json.loads(r["params_json"] or "{}"))
        except ValueError:
            par = None
        if par:
            parents_of_all[r["id"]] = par
    frontier = [track_id]
    while frontier and len(nodes) < MAX_NODES:
        nxt: list[int] = []
        for tid, (pid, rel) in sorted(parents_of_all.items()):
            if pid in frontier and tid not in nodes:
                trow = db.get_track(tid)
                if trow is None:
                    continue
                nodes[tid] = _node(trow, "descendant")
                edges.append({"from": pid, "to": tid, "relation": rel})
                nxt.append(tid)
        frontier = nxt
    stems = sorted(json.loads(row["stems_json"]).keys()) if row["stems_json"] else []
    midi = sorted(json.loads(row["midi_json"]).keys()) if row["midi_json"] else []
    return {"track_id": track_id, "nodes": sorted(nodes.values(), key=lambda n: (n["role"] != "ancestor", n["id"])),
            "edges": edges, "stems": stems, "midi": midi}
