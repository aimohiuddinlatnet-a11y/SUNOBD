/**
 * Builds the buffer an audio clip plays when it is more than its source: tempo stretched (warp), reversed, and/or retimed
 * by warp markers. The key under which EditorPage keeps it is timelineTypes.processedKey. Web Audio side of
 * clipProcessing.ts (which is pure PCM).
 */
import { processPcm } from './clipProcessing.ts'
import { timeStretchBuffer } from './timeStretchEngine.ts'
import { needsProcessing, processedKey, stretchFactor } from './timelineTypes.ts'
import type { Clip, TimelineProject } from './timelineTypes.ts'

export async function buildClipBuffer(base: AudioBuffer, clip: Clip, projectBpm: number): Promise<AudioBuffer> {
  const sf = stretchFactor(clip, projectBpm)
  if (!needsProcessing(clip)) return timeStretchBuffer(base, 1 / sf)
  const outChannels = Math.min(base.numberOfChannels, 2)
  const planar: Float32Array[] = []
  for (let c = 0; c < outChannels; c++) planar.push(base.getChannelData(c))
  await new Promise((r) => setTimeout(r, 0))
  const out = processPcm(planar, base.sampleRate, { reversed: !!clip.reversed, markers: clip.warpMarkers, dstSeconds: base.duration * sf, pitchSemitones: clip.pitchSemitones, formantSemitones: clip.formantSemitones })
  const buf = new AudioBuffer({ numberOfChannels: outChannels, length: out[0].length, sampleRate: base.sampleRate })
  for (let c = 0; c < outChannels; c++) buf.copyToChannel(out[c] as Float32Array<ArrayBuffer>, c)
  return buf
}

/** Keys of the project's processed or tempo-stretched buffers that are in use now. */
export function wantedKeys(project: TimelineProject): Set<string> {
  const bpm = project.bpm || 120
  const keys = new Set<string>()
  for (const lane of project.lanes) for (const c of lane.clips) { const k = processedKey(c, bpm); if (k) keys.add(k) }
  return keys
}

/** Stretched / processed buffers in `map` that no clip uses any more (an edit or tempo change left them behind). */
export function staleKeys(map: Map<string, AudioBuffer>, project: TimelineProject): string[] {
  const wanted = wantedKeys(project)
  return [...map.keys()].filter((k) => (k.includes('_warp_') || k.includes('_proc_')) && !wanted.has(k))
}
