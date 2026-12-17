/**
 * Arrangement sections: the ranges between section markers (markers.ts, `section: true`) and the edits made on them:
 * duplicate, move (reorder) and delete with ripple. Pure over { lanes, markers }: every clip crossing a section edge is
 * cut there first (audio and note clips, like the store's splitClip), then whole clips are shifted or copied, so the
 * result is the same arrangement a user would get by cutting and dragging by hand. The caller assigns the result and
 * takes one undo snapshot.
 */
import { clipDuration } from './timelineTypes.ts'
import type { Clip, TimelineLane } from './timelineTypes.ts'
import { sortMarkers } from './markers.ts'
import type { Marker } from './markers.ts'
import { keepsNotesWhole, splitNotes } from './noteClips.ts'
import { stretchFactor } from './timelineTypes.ts'

export interface Section { id: string; name: string; start: number; end: number; index: number }
export interface ArrangementState { lanes: TimelineLane[]; markers: Marker[] }

const EPS = 0.001

/** Sections from the section markers; the last one ends at `total`. Plain locator markers are not sections. */
export function sectionsOf(markers: readonly Marker[], total: number): Section[] {
  const s = sortMarkers(markers).filter((m) => m.section)
  return s.map((m, i) => ({ id: m.id, name: m.name, start: m.t, end: i < s.length - 1 ? s[i + 1].t : Math.max(total, m.t), index: i })).filter((x) => x.end - x.start > EPS)
}

export function cloneState(st: ArrangementState): ArrangementState {
  return JSON.parse(JSON.stringify(st)) as ArrangementState
}

/** Splits one clip at a timeline time; returns the right half (already pushed into the lane) or null. */
function splitOne(lane: TimelineLane, clip: Clip, time: number, bpm: number, newId: () => string): Clip | null {
  const sf = stretchFactor(clip, bpm)
  const end = clip.timelineStart + clipDuration(clip, bpm)
  if (time <= clip.timelineStart + EPS || time >= end - EPS) return null
  const cut = clip.trimStart + (time - clip.timelineStart) / sf
  const [l, r] = !clip.notes ? [undefined, undefined]
    : keepsNotesWhole(clip) ? [clip.notes, clip.notes.map((n) => ({ ...n }))] : splitNotes(clip.notes, cut)
  const right: Clip = { ...clip, notes: r, id: newId(), timelineStart: time, trimStart: cut, fadeInDuration: undefined }
  if (clip.warpMarkers) right.warpMarkers = clip.warpMarkers.map((m) => ({ ...m }))
  if (l) clip.notes = l
  clip.trimEnd = cut
  clip.fadeOutDuration = undefined
  lane.clips.push(right)
  return right
}

/** Cuts every clip that crosses any of `times`. Mutates `st`. */
export function splitAt(st: ArrangementState, times: readonly number[], bpm: number, newId: () => string): void {
  for (const t of times) for (const lane of st.lanes) for (const c of [...lane.clips]) splitOne(lane, c, t, bpm, newId)
}

const eachClip = (st: ArrangementState, fn: (c: Clip, lane: TimelineLane) => void): void => { for (const l of st.lanes) for (const c of l.clips) fn(c, l) }

/** Automation points of every lane through `fn(t)`: the new times of that point (none drops it, two copy it). */
function mapAutomation(st: ArrangementState, fn: (t: number) => number[]): void {
  for (const lane of st.lanes) for (const a of lane.automation ?? []) {
    a.points = a.points.flatMap((pt) => fn(pt.t).map((t) => ({ ...pt, t }))).sort((x, y) => x.t - y.t)
  }
}

function resolve(st: ArrangementState, id: string, total: number): Section | null {
  return sectionsOf(st.markers, total).find((s) => s.id === id) ?? null
}

/** Where the arrangement ends (the end of the last clip). */
export function arrangementEnd(st: ArrangementState, bpm: number): number {
  let m = 0
  eachClip(st, (c) => { m = Math.max(m, c.timelineStart + clipDuration(c, bpm)) })
  return m
}

/**
 * Inserts a copy of the section right after itself; everything after moves later by its length (ripple). Markers inside
 * the section are copied too (the copy's section marker is named "<name> 2"). Returns the new section marker's id.
 */
export function duplicateSection(input: ArrangementState, sectionId: string, bpm: number, newId: () => string): { state: ArrangementState; newSectionId: string } | null {
  const st = cloneState(input)
  const sec = resolve(st, sectionId, arrangementEnd(st, bpm))
  if (!sec) return null
  const len = sec.end - sec.start
  splitAt(st, [sec.start, sec.end], bpm, newId)
  const copies: Clip[] = []
  const laneOf = new Map<string, TimelineLane>()
  eachClip(st, (c, lane) => {
    if (c.timelineStart >= sec.end - EPS) c.timelineStart += len
    else if (c.timelineStart >= sec.start - EPS) { copies.push({ ...JSON.parse(JSON.stringify(c)), id: newId(), timelineStart: c.timelineStart + len }); laneOf.set(copies[copies.length - 1].id, lane) }
  })
  for (const c of copies) laneOf.get(c.id)!.clips.push(c)
  mapAutomation(st, (t) => (t >= sec.end - EPS ? [t + len] : t >= sec.start - EPS ? [t, t + len] : [t]))
  const marks: Marker[] = []
  let newSectionId = ''
  for (const m of st.markers) {
    if (m.t >= sec.end - EPS) marks.push({ ...m, t: m.t + len })
    else {
      marks.push(m)
      if (m.t >= sec.start - EPS) {
        const copy: Marker = { ...m, id: newId(), t: m.t + len }
        if (m.id === sec.id) { copy.name = `${m.name} 2`.slice(0, 60); newSectionId = copy.id }
        marks.push(copy)
      }
    }
  }
  st.markers = sortMarkers(marks)
  return { state: st, newSectionId }
}

/** Removes the section's content and, with `ripple`, closes the gap; its markers go with it. */
export function deleteSection(input: ArrangementState, sectionId: string, bpm: number, newId: () => string, ripple = true): ArrangementState | null {
  const st = cloneState(input)
  const sec = resolve(st, sectionId, arrangementEnd(st, bpm))
  if (!sec) return null
  const len = sec.end - sec.start
  splitAt(st, [sec.start, sec.end], bpm, newId)
  for (const lane of st.lanes) {
    lane.clips = lane.clips.filter((c) => !(c.timelineStart >= sec.start - EPS && c.timelineStart < sec.end - EPS))
    if (ripple) for (const c of lane.clips) if (c.timelineStart >= sec.end - EPS) c.timelineStart -= len
  }
  mapAutomation(st, (t) => (t >= sec.start - EPS && t < sec.end - EPS ? [] : ripple && t >= sec.end - EPS ? [t - len] : [t]))
  st.markers = sortMarkers(st.markers.filter((m) => !(m.t >= sec.start - EPS && m.t < sec.end - EPS)).map((m) => (ripple && m.t >= sec.end - EPS ? { ...m, t: m.t - len } : m)))
  return st
}

/**
 * Moves section `sectionId` to position `toIndex` among the sections: the sections keep their lengths and stay back to
 * back from the first one's start, so the arrangement's total length does not change. Material before the first
 * section and clips starting after the last one are left alone.
 */
export function moveSection(input: ArrangementState, sectionId: string, toIndex: number, bpm: number, newId: () => string): ArrangementState | null {
  const st = cloneState(input)
  const end = arrangementEnd(st, bpm)
  const secs = sectionsOf(st.markers, end)
  const from = secs.findIndex((s) => s.id === sectionId)
  const to = Math.min(secs.length - 1, Math.max(0, Math.round(toIndex)))
  if (from < 0 || from === to) return from < 0 ? null : st
  splitAt(st, secs.flatMap((s) => [s.start, s.end]), bpm, newId)
  const order = secs.map((_, i) => i)
  order.splice(to, 0, order.splice(from, 1)[0])
  const delta = new Map<number, number>()
  let cursor = secs[0].start
  for (const i of order) { delta.set(i, cursor - secs[i].start); cursor += secs[i].end - secs[i].start }
  const which = (t: number): number => secs.findIndex((s) => t >= s.start - EPS && t < s.end - EPS)
  eachClip(st, (c) => { const k = which(c.timelineStart); if (k >= 0) c.timelineStart += delta.get(k) ?? 0 })
  mapAutomation(st, (t) => { const k = which(t); return [k >= 0 ? t + (delta.get(k) ?? 0) : t] })
  st.markers = sortMarkers(st.markers.map((m) => { const k = which(m.t); return k >= 0 ? { ...m, t: m.t + (delta.get(k) ?? 0) } : m }))
  return st
}

/** The text of an arrangement edit for the status line. */
export function sectionLabel(s: Section): string { return `${s.name} (${s.start.toFixed(2)}-${s.end.toFixed(2)} s)` }
