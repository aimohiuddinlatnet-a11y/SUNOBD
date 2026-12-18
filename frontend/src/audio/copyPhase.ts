import type { ScheduledClip } from './timelineEngine'

/**
 * STU-009: the default master limiter (a DynamicsCompressorNode) works in 32-frame blocks, so two identical copies of a
 * clip whose starts sit at different positions inside a block come out up to ~2-3 % different at transients. In an
 * export, the start of every clip that has an identical sibling (same lane, source, window, fades, gain, pan, loop) is
 * moved to the nearest frame that has the same block phase as the group's first copy. The move is under 32 frames
 * (0.73 ms at 44.1 kHz); clips without a sibling and the limiter itself are untouched.
 * `offsetFrames` is the render's pre-roll + latency: the block phase is counted in context frames.
 */
export const LIMITER_BLOCK_FRAMES = 32
export function alignCopyPhases(clips: ScheduledClip[], offsetFrames: number, sampleRate: number): ScheduledClip[] {
  const key = (c: ScheduledClip) => JSON.stringify([c.laneIndex, c.type ?? 'audio', c.trimStart, c.trimEnd, c.stretchFactor ?? 1, c.gainDb ?? 0, c.pan ?? 0,
    c.fadeInDuration ?? 0, c.fadeOutDuration ?? 0, c.loopRange ?? null, c.loopSec ?? 0, !!c.joinIn, !!c.joinOut])
  const bufIds = new Map<AudioBuffer | object, number>()
  const idOf = (c: ScheduledClip) => { const o = (c.buffer ?? c.notes ?? c) as object; if (!bufIds.has(o)) bufIds.set(o, bufIds.size); return bufIds.get(o) }
  const groups = new Map<string, number[]>()
  clips.forEach((c, i) => { if (c.type !== 'midi' && !c.buffer) return; const k = idOf(c) + key(c); (groups.get(k) ?? groups.set(k, []).get(k)!).push(i) })
  const out = clips.slice()
  const B = LIMITER_BLOCK_FRAMES
  for (const idx of groups.values()) {
    if (idx.length < 2) continue
    const frame = (i: number) => Math.round(clips[i].timelineStart * sampleRate)
    const first = idx.reduce((a, i) => (clips[i].timelineStart < clips[a].timelineStart ? i : a), idx[0])
    const phase = (((frame(first) + offsetFrames) % B) + B) % B
    for (const i of idx) {
      const f = frame(i)
      const cur = (((f + offsetFrames) % B) + B) % B
      let d = phase - cur
      if (d > B / 2) d -= B
      else if (d < -B / 2) d += B
      if (d !== 0) out[i] = { ...clips[i], timelineStart: Math.max(0, (f + d) / sampleRate) }
    }
  }
  return out
}

