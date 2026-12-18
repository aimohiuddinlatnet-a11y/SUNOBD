import { cutoffHz, playHit, playNote } from './samplerEngine'
import type { ResolvedSound, Voice } from './samplerEngine'
import { capVoices, drumPadOf, fallbackSound, laneSoundUrl, planClipNotes } from './noteClips'
import type { LaneSound, NoteLaneKind, PlanClip } from './noteClips'
import { defaultShaping } from './samplerProject'
import type { Shaping } from './samplerProject'
import { dbToGain } from './samplerAudio'
import type { TimelineLane } from './timelineTypes'
import { loadSynth } from './synth/synthEngine'
import type { SynthPatch } from './synth/synthEngine'
import { bendVoice, hasBend, hasMod, makeVibrato, vibratoVoice } from './noteExpression'

/**
 * The Editor's note clips played through the Sampler's voices. One function, `scheduleNoteClip`, serves both the live
 * transport and the offline render (timelineEngine.ts calls it from both), so the two cannot drift apart again. It
 * plays onto the node it is given (the lane's channel input: the lane's own strip does volume, pan and effects) on any
 * BaseAudioContext; the Sampler's limiter, reverb bus and metronome are not used here.
 */

/** A lane's sound ready to play: the audio decoded (or a built-in sound), its shaping, per-pad gains (linear). */
export interface LaneVoice {
  kind: NoteLaneKind
  sound: ResolvedSound
  shaping: Shaping
  padGains: number[]
  /** The lane's own sound could not be loaded and a built-in one stands in. */
  missing?: boolean
  /** STU-019: the wavetable synth's patch: the clip's notes are bounced with it (the kernel of audio/synth) and played as one buffer. */
  wt?: SynthPatch
}

/** Voices one clip may sound at once; more would choke a slow machine (a 2000-note clip with long releases). */
export const MAX_NOTE_VOICES = 48

/** A legacy MIDI clip on an audio lane (no lane kind): the old oscillator wave on a plain synth. */
export function legacyVoice(wave: OscillatorType | undefined): LaneVoice {
  const sound = { type: 'synth' as const, preset: 'squareLead' as const }
  const w = wave === 'sine' || wave === 'square' || wave === 'triangle' ? wave : 'sawtooth'
  return { kind: 'instrument', sound, shaping: { ...defaultShaping(sound), wave: w, detune: 0 }, padGains: [] }
}

/**
 * The voice of an instrument or drum lane: its sound with the audio from `buffer(url)`. A sample whose audio is not
 * (or no longer) there plays the built-in piano or kit instead, flagged `missing`.
 */
export function laneVoice(lane: Pick<TimelineLane, 'kind' | 'sound'>, buffer: (url: string) => AudioBuffer | null): LaneVoice | null {
  if (lane.kind !== 'instrument' && lane.kind !== 'drums') return null
  const kind = lane.kind
  const ls: LaneSound | undefined = lane.sound
  if (kind === 'instrument' && ls?.wt) return { kind, sound: fallbackSound(kind) as ResolvedSound, shaping: ls.shaping ?? defaultShaping(fallbackSound(kind)), padGains: [], wt: ls.wt }
  const padGains = (ls?.padGains ?? []).map(dbToGain)
  const shaping = ls?.shaping ?? defaultShaping(fallbackSound(kind))
  const s = ls?.sound ?? fallbackSound(kind)
  const url = laneSoundUrl(ls)
  if (s.type === 'synth' || s.type === 'synthKit') return { kind, sound: s, shaping, padGains }
  const buf = url ? buffer(url) : null
  if (buf && s.type === 'sample') return { kind, sound: { type: 'sample', buffer: buf, zones: s.zones, ...(s.slicer ? { slicer: true } : {}) }, shaping, padGains }
  if (buf && s.type === 'kit') return { kind, sound: { type: 'kit', buffer: buf, pads: s.pads, ...(s.slicer ? { slicer: true } : {}) }, shaping, padGains }
  const fb = fallbackSound(kind)
  return { kind, sound: fb as ResolvedSound, shaping: { ...defaultShaping(fb), octave: shaping.octave, fine: shaping.fine }, padGains, missing: true }
}

/**
 * A note clip played by the wavetable synth (STU-019): all its notes are bounced in ONE kernel render (audio/synth, the
 * text the AudioWorklet runs), so the patch's polyphony and voice stealing apply across the clip, with the release tail,
 * at the context's sample rate, and played as one buffer source. Seeded, so the same notes sound the same live, in the
 * offline render and in the export. Identical clips (same patch, notes, tempo position) share one bounce.
 */
const wtCache = new Map<string, AudioBuffer>()
function wtClip(ctx: BaseAudioContext, out: AudioNode, patch: SynthPatch, plan: readonly { note: number; vel: number; at: number; held: number }[], octave: number, playFromSec: number, ctxStartTime: number): Voice | null {
  if (!plan.length) return null
  const rate = ctx.sampleRate
  const first = Math.min(...plan.map((p) => p.at)), last = Math.max(...plan.map((p) => p.at + p.held))
  const notes = plan.map((p) => ({ note: Math.max(0, Math.min(127, p.note + octave * 12)), start: p.at - first, duration: p.held, velocity: p.vel }))
  const key = `${rate}|${JSON.stringify(patch)}|${JSON.stringify(notes)}`
  let buf = wtCache.get(key) ?? null
  if (!buf) {
    const seconds = last - first + Math.min(4, patch.ampEnv.r) + 0.05
    const r = loadSynth().renderNotes(rate, patch, notes, seconds, 1)
    buf = ctx.createBuffer(2, r.left.length, rate)
    buf.getChannelData(0).set(r.left)
    buf.getChannelData(1).set(r.right)
    if (wtCache.size >= 40) wtCache.delete(wtCache.keys().next().value as string)
    wtCache.set(key, buf)
  }
  const src = ctx.createBufferSource()
  src.buffer = buf
  const gain = ctx.createGain()
  src.connect(gain)
  gain.connect(out)
  const when = ctxStartTime + (first - playFromSec)
  src.start(Math.max(when, 0))
  return { nodes: [src], gain, end: when + buf.duration }
}

/** A note clip whose voices are made a stretch at a time (see prepareNoteClip). */
export interface NotePump {
  /** Makes the voices of the notes that start before context time `untilCtxTime`; returns the new ones. */
  advance(untilCtxTime: number): Voice[]
  /** Every note has its voice. */
  readonly done: boolean
  /** Timeline second the last note ends. */
  readonly lastEnd: number
  /** Nodes that live as long as the clip (the tone filter). */
  readonly nodes: AudioNode[]
}

export interface ScheduledNotes {
  /** Every source started (to stop them early). */
  sources: AudioScheduledSourceNode[]
  /** Gains and the tone filter (to disconnect them). */
  nodes: AudioNode[]
  /** Timeline second the last note ends, or -Infinity. */
  lastEnd: number
}

/**
 * A note clip ready to play, its voices made only when asked for: a source waiting for its start still costs the audio
 * thread in every block, so a dense song scheduled whole (thousands of hits) does not play in real time. Null when the
 * clip plays nothing in [playFromSec, untilSec). The arguments are scheduleNoteClip's.
 */
export function prepareNoteClip(
  ctx: BaseAudioContext, out: AudioNode, clip: PlanClip, voice: LaneVoice, playFromSec: number, ctxStartTime: number, untilSec = Infinity,
): NotePump | null {
  const plan = capVoices(planClipNotes(clip, playFromSec, untilSec), MAX_NOTE_VOICES, voice.kind === 'drums' ? 0.5 : (voice.wt ? voice.wt.ampEnv.r : voice.shaping.release) + 0.05)
  if (!plan.length) return null
  const sh = voice.shaping
  const nodes: AudioNode[] = []
  let dest: AudioNode = out
  if (sh.cutoff < 0.999 || sh.resonance > 0) {
    const f = ctx.createBiquadFilter()
    f.type = 'lowpass'
    f.frequency.value = cutoffHz(sh.cutoff)
    f.Q.value = 0.5 + sh.resonance * 11
    f.connect(out)
    dest = f
    nodes.push(f)
  }
  if (voice.wt) {
    // the whole clip is one bounce, made when its first note is due
    const patch = voice.wt
    let made = false
    return {
      nodes,
      lastEnd: plan.reduce((m, p) => Math.max(m, p.at + p.held), -Infinity),
      get done() { return made },
      advance(untilCtxTime) {
        if (made || ctxStartTime + (plan[0].at - playFromSec) >= untilCtxTime) return []
        made = true
        const v = wtClip(ctx, dest, patch, plan, sh.octave, playFromSec, ctxStartTime)
        return v ? [v] : []
      },
    }
  }
  const glide = voice.kind === 'instrument' && sh.glide > 0
  // STU-017: recorded pitch bend / mod wheel move the voices of an instrument clip (not drum hits, not a wavetable bounce)
  const ctrl = voice.kind === 'instrument' ? clip.controllers : undefined
  const bend = hasBend(ctrl)
  const vib = hasMod(ctrl) ? makeVibrato(ctx, ctrl!, clip.timelineStart, playFromSec, ctxStartTime, plan.reduce((m, p) => Math.max(m, p.at + p.held), 0) + 1.5) : null
  if (vib) nodes.push(vib.depth, vib.lfo)
  let next = 0
  return {
    nodes,
    lastEnd: plan.reduce((m, p) => Math.max(m, p.at + p.held), -Infinity),
    get done() { return next >= plan.length },
    advance(untilCtxTime) {
      const made: Voice[] = []
      for (; next < plan.length; next++) {
        const p = plan[next]
        const when = ctxStartTime + (p.at - playFromSec)
        if (when >= untilCtxTime) break
        const pad = voice.kind === 'drums' ? drumPadOf(p.note) : null
        const v = voice.kind === 'drums'
          ? (pad == null ? null : playHit(ctx, dest, voice, pad, when, p.vel))
          : playNote(ctx, dest, voice, p.note, when, p.held, p.vel, glide ? p.prev : null)
        if (v) {
          made.push(v)
          if (bend) bendVoice(v.nodes, ctrl!, clip.timelineStart, p.at, when, p.at + p.held + 2)
          if (vib) vibratoVoice(v.nodes, vib.depth)
        }
      }
      return made
    },
  }
}

/**
 * Plays a note clip's notes from `playFromSec` (timeline seconds, sounding at audio time `ctxStartTime`) up to
 * `untilSec` into `out`: a note already under way at the playhead starts with what is left of it, everything is cut
 * at the clip's end and at `untilSec`, at most MAX_NOTE_VOICES sound at once. The tone (a low-pass) sits on the
 * clip's own path, since the lane's channel does not have the Sampler's tone control.
 */
export function scheduleNoteClip(
  ctx: BaseAudioContext, out: AudioNode, clip: PlanClip, voice: LaneVoice, playFromSec: number, ctxStartTime: number, untilSec = Infinity,
): ScheduledNotes {
  const pump = prepareNoteClip(ctx, out, clip, voice, playFromSec, ctxStartTime, untilSec)
  if (!pump) return { sources: [], nodes: [], lastEnd: -Infinity }
  const voices = pump.advance(Infinity)
  return { sources: voices.flatMap((v) => v.nodes), nodes: [...pump.nodes, ...voices.map((v) => v.gain)], lastEnd: pump.lastEnd }
}
