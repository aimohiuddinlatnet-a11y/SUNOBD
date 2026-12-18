import type { ChannelSettings, MasterSettings } from './mixerEngine'
import type { MidiNote } from './miniMidiPlayer'
import type { LaneSound } from './noteClips'
import type { AutomationLane } from './automation'
import type { Marker } from './markers'
import type { MidiMapping } from './midiLearn'
import type { TakeSet } from './takes'
import type { ProMixState } from './mixPro/proMix'
import type { SynthPatch } from './synth/synthEngine'

export type ClipType = 'audio' | 'midi'

/** A recorded wheel or controller move: cc 'bend' value -1..1, 'cc' value 0..127. */
export interface ClipController { kind: 'cc' | 'bend'; cc?: number; value: number; t: number; channel?: number }

/** One warp marker (audio/clipProcessing.ts): source second `src` lands `dst` seconds into the processed buffer. */
export interface WarpMarker { src: number; dst: number }

export interface Clip {
  id: string
  type?: ClipType
  sourceUrl?: string
  sourceLabel: string
  /** Position on the global timeline, in seconds. */
  timelineStart: number
  /** Offset into the source audio where playback of this clip begins, in seconds. */
  trimStart: number
  /** Offset into the source audio where playback of this clip ends, in seconds. */
  trimEnd: number
  fadeInDuration?: number
  fadeOutDuration?: number
  warpEnabled?: boolean
  originalBpm?: number
  /** STU-005: the clip plays its audio backwards (trims are then offsets into the reversed source). */
  reversed?: boolean
  /** DAW-005: this clip's own gain in dB (audio/timelineEngine) and pan -1..1; both missing = unity, centre. */
  gainDb?: number
  pan?: number
  /** DAW-010: the clip's pitch moved by this many semitones, same duration (audio/formantShift.ts); the formants stay. */
  pitchSemitones?: number
  /** STU-007: the formants moved by this many semitones on top of the pitch shift, pitch unchanged by it. */
  formantSemitones?: number
  /**
   * STU-004 / STU-006: warp markers, sorted: the source second `src` plays at `dst` seconds into the clip's stretched
   * buffer (the buffer keeps its length; the audio between markers is stretched or squeezed). See audio/clipProcessing.ts.
   */
  warpMarkers?: WarpMarker[]
  /** Pitch bend / controller events recorded with a note clip (B-D1), seconds from the clip's start on the timeline. */
  controllers?: ClipController[]
  notes?: MidiNote[]
  /**
   * A note clip's length in bars at `originalBpm` (4/4): what its right edge can be trimmed out to. Notes are kept
   * in source seconds at `originalBpm`, with `warpEnabled` on, so `stretchFactor` keeps them on the beat when the
   * project tempo changes. Missing on older MIDI clips: then the last note's end is the cap.
   */
  bars?: number
  /**
   * A note clip that repeats its content [0, bars) across its window (dragged out past its end, or "Repeat the
   * content"): the window may be longer than `bars`, the notes stay one pattern.
   */
  loop?: boolean
  /**
   * STU-009: an AUDIO clip with `loop` repeats [loopStart, loopEnd) (source seconds; missing = the window it had when the
   * loop was switched on) across its window, which may then be longer than the source. The loop's edges are the clip's
   * loop markers.
   */
  loopStart?: number
  loopEnd?: number
  /** Linked copies share this id: their notes, bars, repeat and tempo are one (noteClips.linkedPatch). */
  linkId?: string
  instrument?: 'sawtooth' | 'square' | 'sine' | 'triangle'
  muted?: boolean
  solo?: boolean
}

/** What a click on a clip does: move and trim it, cut it in two, or erase a piece of it. */
export type EditorTool = 'select' | 'knife' | 'eraser'

/** What a lane plays: audio clips (missing kind, as in every older project), or note clips with a sound. */
export type LaneKind = 'audio' | 'instrument' | 'drums'

export interface TimelineLane {
  id: string
  name: string
  clips: Clip[]
  settings: ChannelSettings
  colorId?: string
  /** Missing = audio. */
  kind?: LaneKind
  /** An instrument or drum lane's sound and shaping (the Sampler's JSON, with its version; see audio/noteClips.ts). */
  sound?: LaneSound
  /** The name follows the lane's sound (a new instrument or drum lane) until the user types one. */
  autoName?: boolean
  /**
   * An instrument or drum lane frozen to audio (audio/laneFreeze.ts): `clips` then holds the rendered audio clip, and
   * this keeps the note clips (and where the audio started, and its clip's id) for "Unfreeze".
   */
  frozen?: { clips: Clip[]; at: number; clipId?: string }
  /** Drawn, recorded or learned parameter curves (audio/automation.ts). */
  automation?: AutomationLane[]
  /** The takes of a loop recording and the comp that makes this lane's clips (audio/takes.ts). */
  takeSet?: TakeSet
}

export interface ProjectMeter { beats: number; unit: 2 | 4 | 8 | 16 }

export interface TimelineProject {
  version: 1
  lanes: TimelineLane[]
  master: MasterSettings
  pxPerSecond: number
  bpm: number
  snapEnabled: boolean
  /** What the magnet snaps to; missing = "auto" (a step that follows the zoom, as in older projects). */
  snapResolution?: SnapResolution
  loopRegion?: { start: number; end: number; enabled: boolean }
  /**
   * The song's key for the piano roll ("Am", "C", "Ddor": score/theory parseKey): its scale is marked in the roll,
   * chords are built from it, "Keep notes in key" snaps to it. Missing = found from the notes (abcWriter.detectKey).
   */
  key?: string
  /** DAW-004: the time signature, beats per bar over the beat's note value (the tempo counts quarter notes); missing = 4/4. */
  meter?: ProjectMeter
  /** Named points on the ruler (audio/markers.ts). */
  markers?: Marker[]
  /** MIDI controllers tied to mixer parameters (audio/midiLearn.ts). */
  midiMap?: MidiMapping[]
  /** The pro mixer: lane gate / sidechain, insert order and bypass, buses and sends, master limiter, user impulse (audio/mixPro). */
  proMix?: ProMixState
  /** STU-022: the user's saved synth patches (audio/synth/synthPatchIO.ts); they save and undo with the project. */
  synthPatches?: SynthPatch[]
}

/** The magnet's grid: from the zoom, or a fixed note value of the project tempo (4/4). */
export type SnapResolution = 'auto' | 'bar' | 'beat' | '1/8' | '1/16'

/**
 * Ratio between stretched (timeline) seconds and source seconds for a clip.
 * A warped clip's stretched buffer has length `source / (projectBpm / originalBpm)`,
 * so every source-domain value (trimStart, trimEnd, note times) is multiplied by
 * `originalBpm / projectBpm` to land in the stretched domain. This is the single
 * place that formula lives; the drawing code, snapping, split/duplicate and the
 * playback/render engine must all go through it so they cannot disagree.
 */
export function stretchFactor(clip: Pick<Clip, 'warpEnabled' | 'originalBpm'>, projectBpm: number = 120): number {
  if (clip.warpEnabled && clip.originalBpm) {
    return clip.originalBpm / (projectBpm || 120)
  }
  return 1.0
}

/** Key of a clip's time-stretched buffer (for the current project BPM) in the editor's buffer map. */
export function warpKey(clip: Pick<Clip, 'sourceUrl' | 'originalBpm'>, projectBpm: number = 120): string {
  return `${clip.sourceUrl}_warp_${clip.originalBpm}_${projectBpm || 120}`
}

/** A short stable text for a clip's markers (part of its processed buffer's key). */
export function markersKey(markers: readonly WarpMarker[] | undefined): string {
  if (!markers?.length) return ''
  let h = 5381
  const s = markers.map((m) => `${m.src.toFixed(4)}:${m.dst.toFixed(4)}`).join(',')
  for (let i = 0; i < s.length; i++) h = ((h * 33) ^ s.charCodeAt(i)) >>> 0
  return h.toString(36)
}

/** Whether the clip's buffer is more than the source or its plain tempo stretch: reversed, or with warp markers. */
export function needsProcessing(clip: Pick<Clip, 'reversed' | 'warpMarkers' | 'type'> & Partial<Pick<Clip, 'pitchSemitones' | 'formantSemitones'>>): boolean {
  return clip.type !== 'midi' && (!!clip.reversed || !!clip.warpMarkers?.length || !!clip.pitchSemitones || !!clip.formantSemitones)
}

/**
 * Key of a clip's processed buffer (reversed and/or with markers, and tempo stretched when warped) in the buffer map.
 * Plain warp keeps its warpKey; a clip with no processing has none (the source buffer).
 */
export function processedKey(clip: Pick<Clip, 'sourceUrl' | 'originalBpm' | 'warpEnabled' | 'reversed' | 'warpMarkers' | 'type'> & Partial<Pick<Clip, 'pitchSemitones' | 'formantSemitones'>>, projectBpm: number = 120): string | null {
  if (!clip.sourceUrl) return null
  if (!needsProcessing(clip)) return clip.warpEnabled && clip.originalBpm && stretchFactor(clip, projectBpm) !== 1 ? warpKey(clip, projectBpm) : null
  const sf = stretchFactor(clip, projectBpm)
  return `${clip.sourceUrl}_proc_${clip.reversed ? 'r' : 'f'}_${sf === 1 ? 1 : `${clip.originalBpm}@${projectBpm || 120}`}_${markersKey(clip.warpMarkers)}${clip.pitchSemitones || clip.formantSemitones ? `_p${clip.pitchSemitones ?? 0}f${clip.formantSemitones ?? 0}` : ''}`
}

/**
 * The buffer to play or draw for an audio clip, with the stretch factor that
 * buffer actually carries. Offsets into it are `source seconds * sf`.
 *
 * Right after Warp is turned on or the BPM changes, the stretched buffer is
 * still being built. Until it exists this returns the source buffer with
 * sf = 1, so trims, waveforms and playback address the source in its own
 * time instead of applying the new ratio to a buffer that was never stretched.
 */
export function clipBuffer(
  clip: Pick<Clip, 'sourceUrl' | 'warpEnabled' | 'originalBpm'> & Partial<Pick<Clip, 'reversed' | 'warpMarkers' | 'type' | 'pitchSemitones' | 'formantSemitones'>>,
  projectBpm: number,
  buffers: Map<string, AudioBuffer>,
): { buffer: AudioBuffer; sf: number } | null {
  if (!clip.sourceUrl) return null
  const sf = stretchFactor(clip, projectBpm)
  if (needsProcessing(clip)) {
    const key = processedKey(clip, projectBpm)
    const processed = key ? buffers.get(key) : undefined
    if (processed) return { buffer: processed, sf }
  } else if (sf !== 1) {
    const stretched = buffers.get(warpKey(clip, projectBpm))
    if (stretched) return { buffer: stretched, sf }
  }
  const source = buffers.get(clip.sourceUrl)
  return source ? { buffer: source, sf: 1 } : null
}

export function clipDuration(clip: Clip, projectBpm: number = 120): number {
  return (clip.trimEnd - clip.trimStart) * stretchFactor(clip, projectBpm)
}

export function clipEnd(clip: Clip, projectBpm: number = 120): number {
  return clip.timelineStart + clipDuration(clip, projectBpm)
}

export function projectDuration(project: TimelineProject): number {
  let max = 0
  for (const lane of project.lanes) {
    for (const clip of lane.clips) {
      max = Math.max(max, clipEnd(clip, project.bpm))
    }
  }
  return max
}

/**
 * Where the audible part of the project ends: like projectDuration, but past muted clips, clips left out by another
 * clip's solo, and lanes silenced by their mute, another lane's solo or a zero volume. An export ends here (plus the
 * effects' tail), so a muted clip far to the right does not add silence to the file.
 */
export function audibleDuration(project: TimelineProject): number {
  const laneSolo = project.lanes.some((l) => l.settings.solo)
  const clipSolo = project.lanes.some((l) => l.clips.some((c) => c.solo))
  let max = 0
  for (const lane of project.lanes) {
    const s = lane.settings
    if (s.muted || (laneSolo && !s.solo) || !(s.volume > 0)) continue
    for (const clip of lane.clips) {
      if (clip.muted || (clipSolo && !clip.solo)) continue
      max = Math.max(max, clipEnd(clip, project.bpm))
    }
  }
  return max
}
