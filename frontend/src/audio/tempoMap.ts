/**
 * Tempo map (piecewise-constant tempo, 4/4): converts between beats and timeline seconds and snaps a time to the beat grid
 * of that map. The project today stores one tempo, so `singleTempoMap(project.bpm)` is the map the editor passes; the
 * functions are written for several tempo changes so grid snapping stays correct if the project gains them.
 * Playback and the clip stretch still follow the single project tempo (timelineTypes.stretchFactor): a multi-tempo map
 * only drives snapping here.
 */

export interface TempoPoint { beat: number; bpm: number }

export function singleTempoMap(bpm: number): TempoPoint[] {
  return [{ beat: 0, bpm: bpm >= 1 && Number.isFinite(bpm) ? bpm : 120 }]
}

/** Sorted, first point at beat 0, bpm clamped to 20..999, duplicate beats dropped. */
export function normalizeTempoMap(raw: unknown, fallbackBpm = 120): TempoPoint[] {
  const pts: TempoPoint[] = []
  if (Array.isArray(raw)) {
    for (const r of raw) {
      if (!r || typeof r !== 'object') continue
      const o = r as Record<string, unknown>
      if (typeof o.beat !== 'number' || typeof o.bpm !== 'number' || !Number.isFinite(o.beat) || !Number.isFinite(o.bpm) || o.beat < 0) continue
      pts.push({ beat: o.beat, bpm: Math.min(999, Math.max(20, o.bpm)) })
    }
  }
  pts.sort((a, b) => a.beat - b.beat)
  const out: TempoPoint[] = []
  for (const p of pts) {
    if (out.length && Math.abs(out[out.length - 1].beat - p.beat) < 1e-9) out[out.length - 1] = p
    else out.push(p)
  }
  if (!out.length || out[0].beat > 1e-9) out.unshift({ beat: 0, bpm: Math.min(999, Math.max(20, fallbackBpm)) })
  return out
}

/** Seconds at which the beat falls. */
export function beatToSec(map: readonly TempoPoint[], beat: number): number {
  let sec = 0
  for (let i = 0; i < map.length; i++) {
    const next = map[i + 1]
    const end = next ? Math.min(beat, next.beat) : beat
    if (end > map[i].beat) sec += ((end - map[i].beat) * 60) / map[i].bpm
    if (!next || beat <= next.beat) break
  }
  return sec
}

/** Beat at the second (inverse of beatToSec). */
export function secToBeat(map: readonly TempoPoint[], sec: number): number {
  let acc = 0
  for (let i = 0; i < map.length; i++) {
    const next = map[i + 1]
    const segSec = next ? ((next.beat - map[i].beat) * 60) / map[i].bpm : Infinity
    if (sec <= acc + segSec || !next) return map[i].beat + ((sec - acc) * map[i].bpm) / 60
    acc += segSec
  }
  return 0
}

/** The grid line (seconds) nearest to `sec` for a step of `stepBeats` beats (4 = a bar, 1 = a beat, 0.25 = a 1/16). */
export function nearestGridSec(map: readonly TempoPoint[], sec: number, stepBeats: number): number {
  if (!(stepBeats > 0)) return sec
  const b = secToBeat(map, Math.max(0, sec))
  return beatToSec(map, Math.max(0, Math.round(b / stepBeats) * stepBeats))
}

/** Grid lines (seconds) in [fromSec, toSec], at most `max`. */
export function gridLines(map: readonly TempoPoint[], fromSec: number, toSec: number, stepBeats: number, max = 4000): number[] {
  const out: number[] = []
  if (!(stepBeats > 0) || toSec < fromSec) return out
  let k = Math.ceil(secToBeat(map, Math.max(0, fromSec)) / stepBeats - 1e-9)
  for (; out.length < max; k++) {
    const s = beatToSec(map, k * stepBeats)
    if (s > toSec + 1e-9) break
    out.push(s)
  }
  return out
}
