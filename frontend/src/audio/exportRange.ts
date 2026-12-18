/**
 * Range and clip renders (STU-037): the part [startSec, endSec) of a rendered mix, or what one clip makes on its own.
 * Pure PCM helpers; EditorPage renders the whole (or the one-clip) project first and cuts, so the effects, automation
 * and tails of the range are exactly those of the full mix.
 */
import type { Clip, TimelineProject } from './timelineTypes.ts'

export type ExportScope = 'all' | 'range' | 'clip'

/** Frames [round(start x sr), round(end x sr)) of each channel (clamped to the buffer); at least one frame. */
export function slicePcm(channels: Float32Array[], sampleRate: number, startSec: number, endSec: number): Float32Array[] {
  const n = channels[0]?.length ?? 0
  const a = Math.min(n, Math.max(0, Math.round(startSec * sampleRate)))
  const b = Math.min(n, Math.max(a + 1, Math.round(endSec * sampleRate)))
  return channels.map((c) => c.slice(a, b))
}

/** The project reduced to one clip (its lane's settings and automation kept, every other clip removed), or null. */
export function projectWithOnlyClip(project: TimelineProject, clipId: string): { project: TimelineProject; clip: Clip } | null {
  let found: Clip | null = null
  const lanes = project.lanes.map((l) => {
    const c = l.clips.find((x) => x.id === clipId)
    if (c) found = c
    return { ...l, clips: c ? [c] : [], settings: { ...l.settings, solo: false, muted: l.settings.muted && !c ? true : l.settings.muted } }
  })
  if (!found) return null
  // another lane's solo must not silence the lane with the clip
  return { project: { ...project, lanes: lanes.map((l) => ({ ...l, settings: { ...l.settings, solo: false } })) }, clip: found }
}
