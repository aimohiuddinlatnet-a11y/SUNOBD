/**
 * Take lanes and comping (STU-016). A loop recording makes one take per pass; the lane keeps them (`lane.takeSet`)
 * and a comp: which take is heard in which stretch of the timeline. The lane's own `clips` are always the comp's
 * result (`compClips`), so playback, export, freezing and every other editor path see ordinary audio clips.
 */
import type { Clip } from './timelineTypes.ts'

export interface Take {
  id: string
  name: string
  /** The recorded audio as one clip (its source, where it sits and which part of the source it plays). */
  clip: Clip
}
export interface CompSegment { start: number; end: number; takeId: string }
export interface TakeSet {
  takes: Take[]
  /** Sorted, not overlapping. A stretch with no segment is silent. */
  comp: CompSegment[]
}

/** Micro fade at the seams of a comp, so a switch between two takes does not click. */
export const COMP_FADE_SEC = 0.01
const EPS = 1e-6

export function takeEnd(take: Take): number {
  return take.clip.timelineStart + (take.clip.trimEnd - take.clip.trimStart)
}

/** Adds a take, making it the whole comp over its own range (the newest take wins, as in most DAWs). */
export function addTake(set: TakeSet | undefined, take: Take, takeOver = true): TakeSet {
  const base: TakeSet = set ? { takes: [...set.takes], comp: set.comp.map((c) => ({ ...c })) } : { takes: [], comp: [] }
  base.takes.push(take)
  return takeOver ? setComp(base, take.clip.timelineStart, takeEnd(take), take.id) : base
}

/** Makes `takeId` the take heard in [start, end), cutting the segments it overlaps and joining equal neighbours. */
export function setComp(set: TakeSet, start: number, end: number, takeId: string | null): TakeSet {
  const a = Math.min(start, end)
  const b = Math.max(start, end)
  const take = takeId ? set.takes.find((t) => t.id === takeId) : null
  let lo = a
  let hi = b
  if (take) { lo = Math.max(a, take.clip.timelineStart); hi = Math.min(b, takeEnd(take)) }
  const out: CompSegment[] = []
  for (const c of set.comp) {
    if (c.end <= a + EPS || c.start >= b - EPS) { out.push({ ...c }); continue }
    if (c.start < a - EPS) out.push({ start: c.start, end: a, takeId: c.takeId })
    if (c.end > b + EPS) out.push({ start: b, end: c.end, takeId: c.takeId })
  }
  if (take && hi - lo > EPS) out.push({ start: lo, end: hi, takeId: take.id })
  out.sort((x, y) => x.start - y.start)
  const merged: CompSegment[] = []
  for (const c of out) {
    const prev = merged[merged.length - 1]
    if (prev && prev.takeId === c.takeId && Math.abs(prev.end - c.start) < EPS) prev.end = c.end
    else merged.push({ ...c })
  }
  return { takes: set.takes, comp: merged }
}

/** Removes a take and the comp segments that played it. */
export function removeTake(set: TakeSet, takeId: string): TakeSet {
  return { takes: set.takes.filter((t) => t.id !== takeId), comp: set.comp.filter((c) => c.takeId !== takeId) }
}

/** The take heard at a timeline second, or null. */
export function takeAt(set: TakeSet, t: number): Take | null {
  const seg = set.comp.find((c) => t >= c.start - EPS && t < c.end - EPS)
  return seg ? set.takes.find((k) => k.id === seg.takeId) ?? null : null
}

/**
 * The clips the comp plays: for each segment a piece of its take's clip. Ids are derived from the take and the
 * piece's start, so the same comp always gives the same clips (undo and reload keep selections).
 */
export function compClips(set: TakeSet): Clip[] {
  const out: Clip[] = []
  set.comp.forEach((seg, i) => {
    const take = set.takes.find((t) => t.id === seg.takeId)
    if (!take) return
    const src = take.clip
    const s = Math.max(seg.start, src.timelineStart)
    const e = Math.min(seg.end, takeEnd(take))
    if (e - s <= EPS) return
    const trimStart = src.trimStart + (s - src.timelineStart)
    const joinsPrev = i > 0 && Math.abs(set.comp[i - 1].end - seg.start) < EPS
    const joinsNext = i < set.comp.length - 1 && Math.abs(set.comp[i + 1].start - seg.end) < EPS
    out.push({
      ...src,
      id: `${take.id}@${s.toFixed(4)}`,
      sourceLabel: take.name,
      timelineStart: s,
      trimStart,
      trimEnd: trimStart + (e - s),
      // seams between takes get a short fade; the outer edges keep the clip's own
      fadeInDuration: joinsPrev || s > src.timelineStart + EPS ? COMP_FADE_SEC : src.fadeInDuration,
      fadeOutDuration: joinsNext || e < takeEnd(take) - EPS ? COMP_FADE_SEC : src.fadeOutDuration,
    })
  })
  return out
}

/** Reads a stored take set safely; null when it is not one. */
export function normalizeTakeSet(raw: unknown): TakeSet | null {
  if (!raw || typeof raw !== 'object') return null
  const o = raw as Record<string, unknown>
  if (!Array.isArray(o.takes) || !Array.isArray(o.comp)) return null
  const takes = o.takes.filter((t): t is Take => !!t && typeof t === 'object' && typeof (t as Take).id === 'string' && !!(t as Take).clip && typeof (t as Take).clip === 'object')
  const comp = o.comp.filter((c): c is CompSegment => !!c && typeof c === 'object' && Number.isFinite((c as CompSegment).start) && Number.isFinite((c as CompSegment).end) && typeof (c as CompSegment).takeId === 'string' && takes.some((t) => t.id === (c as CompSegment).takeId))
  return takes.length ? { takes, comp } : null
}
