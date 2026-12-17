/**
 * Multi-selection clipboard for the Editor's timeline (STU-012): copy, cut, paste and duplicate of several clips at
 * once, keeping their relative positions in time and across lanes. Pure: it reads a project and returns what to put
 * where; the store applies it as one undo step (composables/useClipTools.ts).
 */
import type { Clip, LaneKind, TimelineLane, TimelineProject } from './timelineTypes.ts'
import { clipDuration, clipEnd } from './timelineTypes.ts'

export interface ClipboardEntry {
  /** Lane index relative to the topmost copied lane. */
  laneOffset: number
  /** The lane's kind where it was copied: a note clip only pastes onto a lane of the same kind. */
  laneKind: LaneKind
  /** Start relative to the earliest copied clip (seconds). */
  offsetSec: number
  clip: Clip
}
export interface ClipboardPayload { entries: ClipboardEntry[]; spanSec: number }

const kindOf = (lane: Pick<TimelineLane, 'kind'>): LaneKind => lane.kind ?? 'audio'
const isNote = (k: LaneKind): boolean => k === 'instrument' || k === 'drums'

/** Deep copy of a clip with a new id; links are not carried over (a pasted note clip is independent). */
export function cloneClip(clip: Clip, patch: Partial<Clip> = {}, newId: () => string = () => crypto.randomUUID()): Clip {
  const c: Clip = JSON.parse(JSON.stringify(clip))
  c.id = newId()
  delete c.linkId
  return Object.assign(c, patch)
}

export function copySelection(project: TimelineProject, ids: ReadonlySet<string> | readonly string[]): ClipboardPayload | null {
  const want = new Set(ids)
  const found: { laneIndex: number; lane: TimelineLane; clip: Clip }[] = []
  project.lanes.forEach((lane, laneIndex) => {
    for (const clip of lane.clips) if (want.has(clip.id)) found.push({ laneIndex, lane, clip })
  })
  if (!found.length) return null
  const top = Math.min(...found.map((f) => f.laneIndex))
  const start = Math.min(...found.map((f) => f.clip.timelineStart))
  const end = Math.max(...found.map((f) => clipEnd(f.clip, project.bpm)))
  return {
    spanSec: Math.max(0, end - start),
    entries: found.map((f) => ({
      laneOffset: f.laneIndex - top, laneKind: kindOf(f.lane), offsetSec: f.clip.timelineStart - start,
      clip: JSON.parse(JSON.stringify(f.clip)) as Clip,
    })),
  }
}

export interface PastePlan { laneId: string; clip: Clip }

/**
 * Where a payload lands: its top lane on `targetLaneIndex`, the others at the same distance below, the earliest clip
 * at `atSec`. A clip whose lane is missing, frozen or of another kind is skipped (and counted).
 */
export function planPaste(
  project: TimelineProject, payload: ClipboardPayload, atSec: number, targetLaneIndex: number, newId?: () => string,
): { placed: PastePlan[]; skipped: number } {
  const placed: PastePlan[] = []
  let skipped = 0
  for (const e of payload.entries) {
    const lane = project.lanes[targetLaneIndex + e.laneOffset]
    const ok = lane && !lane.frozen && (isNote(e.laneKind) ? kindOf(lane) === e.laneKind : !isNote(kindOf(lane)))
    if (!ok) { skipped++; continue }
    placed.push({ laneId: lane.id, clip: cloneClip(e.clip, { timelineStart: Math.max(0, atSec + e.offsetSec) }, newId) })
  }
  return { placed, skipped }
}

/**
 * Duplicate several clips: the group lands right after its own end (on the grid when `step` is given), on the same
 * lanes, relative positions kept.
 */
export function planDuplicate(
  project: TimelineProject, ids: ReadonlySet<string> | readonly string[], step = 0, newId?: () => string,
): PastePlan[] {
  const want = new Set(ids)
  let start = Infinity, end = 0
  for (const lane of project.lanes) for (const c of lane.clips) if (want.has(c.id)) { start = Math.min(start, c.timelineStart); end = Math.max(end, clipEnd(c, project.bpm)) }
  if (!Number.isFinite(start)) return []
  let at = end
  if (step > 0) at = Math.ceil(end / step - 1e-9) * step
  const delta = at - start
  const out: PastePlan[] = []
  for (const lane of project.lanes) {
    for (const c of lane.clips) if (want.has(c.id)) out.push({ laneId: lane.id, clip: cloneClip(c, { timelineStart: c.timelineStart + delta }, newId) })
  }
  return out
}

/** Selection after toggling `id` in or out (ctrl) or adding it (shift), or replacing it (plain). */
export function nextSelection(current: readonly string[], id: string, mode: 'replace' | 'toggle' | 'add'): string[] {
  if (mode === 'replace') return [id]
  const has = current.includes(id)
  if (mode === 'add') return has ? [...current] : [...current, id]
  return has ? current.filter((x) => x !== id) : [...current, id]
}

export { clipDuration }
