/**
 * The facts a clip info panel shows (STU-011): where the clip is, what it plays and how it is processed. Pure and
 * unit-less text is left to the caller (labels are translated there); values here are numbers and flags.
 */
import type { Clip } from './timelineTypes.ts'
import { clipDuration, clipEnd, stretchFactor } from './timelineTypes.ts'

export interface ClipInfo {
  kind: 'audio' | 'midi'
  label: string
  start: number
  end: number
  duration: number
  trimStart: number
  trimEnd: number
  sourceSeconds: number | null
  warp: { on: boolean; originalBpm: number | null; projectBpm: number; factor: number }
  reversed: boolean
  markers: number
  fadeIn: number
  fadeOut: number
  muted: boolean
  solo: boolean
  notes: number | null
  bars: number | null
  loop: boolean
  linked: boolean
  trackId: number | null
  sourceUrl: string | null
}

const TRACK_URL = /^\/api\/tracks\/(\d+)\//

export function trackIdOfUrl(url: string | undefined | null): number | null {
  const m = url ? TRACK_URL.exec(url) : null
  return m ? Number(m[1]) : null
}

export function clipInfo(clip: Clip, projectBpm: number, sourceSeconds: number | null = null): ClipInfo {
  const midi = clip.type === 'midi'
  return {
    kind: midi ? 'midi' : 'audio',
    label: clip.sourceLabel,
    start: clip.timelineStart,
    end: clipEnd(clip, projectBpm),
    duration: clipDuration(clip, projectBpm),
    trimStart: clip.trimStart,
    trimEnd: clip.trimEnd,
    sourceSeconds,
    warp: { on: !!clip.warpEnabled, originalBpm: clip.originalBpm ?? null, projectBpm, factor: stretchFactor(clip, projectBpm) },
    reversed: !!clip.reversed,
    markers: clip.warpMarkers?.length ?? 0,
    fadeIn: clip.fadeInDuration ?? 0,
    fadeOut: clip.fadeOutDuration ?? 0,
    muted: !!clip.muted,
    solo: !!clip.solo,
    notes: midi ? clip.notes?.length ?? 0 : null,
    bars: midi ? clip.bars ?? null : null,
    loop: !!clip.loop,
    linked: !!clip.linkId,
    trackId: trackIdOfUrl(clip.sourceUrl),
    sourceUrl: clip.sourceUrl ?? null,
  }
}
