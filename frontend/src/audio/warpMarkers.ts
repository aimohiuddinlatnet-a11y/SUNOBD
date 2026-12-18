/**
 * Warp-marker editing (STU-004) as pure functions over `Clip.warpMarkers` (`{ src, dst }`: source second `src` plays at
 * `dst` seconds into the clip's stretched buffer; the first and last points are implicit anchors, see clipProcessing.ts).
 * Adds what the clip menu lacks: removing and dragging one marker, a limit on how far a segment may be stretched,
 * tempo-map-aware snapping of a dragged marker, warp-to-beat-grid from detected onsets, and finding the clip's tempo so
 * it can follow the project tempo (stretchFactor).
 */
import type { WarpMarker } from './timelineTypes.ts'
import { nearestGridSec } from './tempoMap.ts'
import type { TempoPoint } from './tempoMap.ts'

/** Segment length ratio (output seconds / source seconds) limits: 4x slower to 4x faster. */
export const MIN_SEGMENT_RATIO = 0.25
export const MAX_SEGMENT_RATIO = 4
const MIN_GAP = 0.005
/** The most lead-in (source seconds) a first marker at dst 0 may cut off (STU-006: a hit whose grid line is the clip start). */
export const LEAD_CUT_MAX_SEC = 0.5

export interface WarpSegment { src0: number; src1: number; dst0: number; dst1: number; /** dst length / src length */ ratio: number }

export function warpSegments(markers: readonly WarpMarker[], srcLen: number, dstLen: number): WarpSegment[] {
  const pts = [{ src: 0, dst: 0 }, ...markers, { src: srcLen, dst: dstLen }]
  const out: WarpSegment[] = []
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1]
    out.push({ src0: a.src, src1: b.src, dst0: a.dst, dst1: b.dst, ratio: b.src > a.src ? (b.dst - a.dst) / (b.src - a.src) : Infinity })
  }
  return out
}

export function ratioOk(ratio: number): boolean { return ratio >= MIN_SEGMENT_RATIO - 1e-9 && ratio <= MAX_SEGMENT_RATIO + 1e-9 }

/** True when every segment is increasing in both axes and inside the ratio limits. */
export function markersValid(markers: readonly WarpMarker[], srcLen: number, dstLen: number): boolean {
  return warpSegments(markers, srcLen, dstLen).every((s, i) => (i === 0 && markers[0]?.dst === 0 && s.src1 <= LEAD_CUT_MAX_SEC) || (s.src1 - s.src0 > MIN_GAP / 2 && s.dst1 - s.dst0 > MIN_GAP / 2 && ratioOk(s.ratio)))
}

/** Keeps markers in order and drops the ones that would make a segment break the ratio limits (greedy, left to right). */
export function enforceRatios(markers: readonly WarpMarker[], srcLen: number, dstLen: number): WarpMarker[] {
  const out: WarpMarker[] = []
  let p: WarpMarker = { src: 0, dst: 0 }
  for (const m of [...markers].sort((a, b) => a.src - b.src)) {
    const dS = m.src - p.src, dD = m.dst - p.dst
    const leadCut = out.length === 0 && m.dst <= MIN_GAP && m.src <= LEAD_CUT_MAX_SEC
    if (dS <= MIN_GAP || (!leadCut && (dD <= MIN_GAP || !ratioOk(dD / dS)))) continue
    const tS = srcLen - m.src, tD = dstLen - m.dst
    if (tS <= MIN_GAP || tD <= MIN_GAP || !ratioOk(tD / tS)) continue
    out.push({ src: m.src, dst: m.dst })
    p = m
  }
  return out
}

/** Index of the marker whose source second is nearest `src` within `reach`, or -1. */
export function nearestMarker(markers: readonly WarpMarker[], src: number, reach = 0.25): number {
  let best = -1, bd = Infinity
  markers.forEach((m, i) => { const d = Math.abs(m.src - src); if (d < bd) { bd = d; best = i } })
  return bd <= reach ? best : -1
}

/** The allowed [lo, hi] range of marker i's `dst` so both neighbouring segments keep their ratio inside the limits. */
export function dstBounds(markers: readonly WarpMarker[], i: number, srcLen: number, dstLen: number): [number, number] {
  const prev = i > 0 ? markers[i - 1] : { src: 0, dst: 0 }
  const next = i < markers.length - 1 ? markers[i + 1] : { src: srcLen, dst: dstLen }
  const m = markers[i]
  const dsPrev = m.src - prev.src, dsNext = next.src - m.src
  const lo = Math.max(prev.dst + MIN_SEGMENT_RATIO * dsPrev, next.dst - MAX_SEGMENT_RATIO * dsNext, prev.dst + MIN_GAP)
  const hi = Math.min(prev.dst + MAX_SEGMENT_RATIO * dsPrev, next.dst - MIN_SEGMENT_RATIO * dsNext, next.dst - MIN_GAP)
  return [lo, hi]
}

/** Drags marker `i` to output second `dst`, clamped so no segment is stretched past the limits or crosses a neighbour. */
export function moveWarpMarker(markers: readonly WarpMarker[], i: number, dst: number, srcLen: number, dstLen: number): WarpMarker[] {
  if (i < 0 || i >= markers.length || !Number.isFinite(dst)) return markers.map((m) => ({ ...m }))
  const [lo, hi] = dstBounds(markers, i, srcLen, dstLen)
  const clamped = lo > hi ? markers[i].dst : Math.min(hi, Math.max(lo, dst))
  return markers.map((m, k) => (k === i ? { src: m.src, dst: clamped } : { ...m }))
}

export function removeWarpMarker(markers: readonly WarpMarker[], i: number): WarpMarker[] {
  return markers.filter((_, k) => k !== i).map((m) => ({ ...m }))
}

/** Where a clip's buffer second `dst` sits on the timeline, and back. `sf` is the clip's stretch factor. */
export function dstToTimeline(clip: { timelineStart: number; trimStart: number }, sf: number, dst: number): number {
  return clip.timelineStart + dst - clip.trimStart * sf
}
export function timelineToDst(clip: { timelineStart: number; trimStart: number }, sf: number, t: number): number {
  return t - clip.timelineStart + clip.trimStart * sf
}

/** The `dst` a dragged marker snaps to: the nearest line of the tempo map's grid (`stepBeats`), within `thresholdSec`. */
export function snapDst(clip: { timelineStart: number; trimStart: number }, sf: number, dst: number, map: readonly TempoPoint[], stepBeats: number, thresholdSec: number): number {
  const t = dstToTimeline(clip, sf, dst)
  const g = nearestGridSec(map, t, stepBeats)
  return Math.abs(g - t) <= thresholdSec ? timelineToDst(clip, sf, g) : dst
}

/**
 * Warp to grid: one marker per detected onset, moved to the nearest grid line of the tempo map by `strength`.
 * Markers that would break the ratio limits or collide on one grid line are dropped.
 */
export function warpToGrid(o: {
  onsetsSrc: readonly number[]; clip: { timelineStart: number; trimStart: number; trimEnd: number }; sf: number
  map: readonly TempoPoint[]; stepBeats: number; strength?: number; srcLen: number
}): WarpMarker[] {
  const k = Math.min(1, Math.max(0, o.strength ?? 1))
  const dstLen = o.srcLen * o.sf
  const raw: WarpMarker[] = []
  for (const src of o.onsetsSrc) {
    if (src <= 0.002 || src < o.clip.trimStart || src > o.clip.trimEnd) continue
    const natural = src * o.sf
    const snapped = timelineToDst(o.clip, o.sf, nearestGridSec(o.map, dstToTimeline(o.clip, o.sf, natural), o.stepBeats))
    raw.push({ src, dst: natural + (snapped - natural) * k })
  }
  // dedupe onsets that landed on the same line: keep the first
  const seen: WarpMarker[] = []
  for (const m of raw.sort((a, b) => a.src - b.src)) if (!seen.length || m.dst - seen[seen.length - 1].dst > MIN_GAP) seen.push(m)
  return enforceRatios(seen, o.srcLen, dstLen)
}

/**
 * Tempo of a loop/phrase from its onset times (seconds): the bpm in [lo, hi] whose beat grid the onsets sit on best
 * (circular-mean alignment, 0.1 bpm steps), with the alignment 0..1 as confidence. null with fewer than 4 onsets.
 */
export function estimateBpmFromOnsets(onsets: readonly number[], lo = 70, hi = 160): { bpm: number; confidence: number; phaseSec: number } | null {
  if (onsets.length < 4) return null
  let best = { bpm: 0, confidence: -1, phaseSec: 0 }
  for (let bpm = lo; bpm <= hi + 1e-9; bpm += 0.1) {
    const period = 60 / bpm
    let re = 0, im = 0
    for (const t of onsets) { const a = (2 * Math.PI * t) / period; re += Math.cos(a); im += Math.sin(a) }
    const c = Math.hypot(re, im) / onsets.length
    // prefer the slower tempo on a tie within noise: a grid at twice the tempo aligns as well as the real one
    if (c > best.confidence + 1e-3) best = { bpm: Math.round(bpm * 10) / 10, confidence: c, phaseSec: ((Math.atan2(im, re) / (2 * Math.PI)) * period + period) % period }
  }
  return best.confidence > 0 ? best : null
}

/** What makes a clip follow the project tempo (STU warp): warp on, its own tempo recorded. */
export function followTempoPatch(detectedBpm: number): { warpEnabled: true; originalBpm: number } {
  return { warpEnabled: true, originalBpm: Math.min(999, Math.max(20, Math.round(detectedBpm * 10) / 10)) }
}

/**
 * A tempo change moves the stretched buffer: marker `dst` values are in the stretched domain, so they scale by
 * newSf / oldSf (the clip's source seconds stay put). Without this a tempo change would push markers off their onsets.
 */
export function rescaleMarkersForTempo(markers: readonly WarpMarker[] | undefined, oldSf: number, newSf: number): WarpMarker[] | undefined {
  if (!markers?.length || !(oldSf > 0) || !(newSf > 0) || oldSf === newSf) return markers ? markers.map((m) => ({ ...m })) : undefined
  return markers.map((m) => ({ src: m.src, dst: (m.dst * newSf) / oldSf }))
}
