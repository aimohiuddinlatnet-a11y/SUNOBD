/**
 * Pitch bend and mod wheel on a note clip's voices (STU-017). A clip's recorded controllers (`Clip.controllers`, seconds
 * from the clip's start on the timeline) move every sounding voice's `detune` AudioParam: the bend wheel by +-BEND_RANGE
 * semitones (the General MIDI default of 2), the mod wheel (CC1) as a vibrato of up to VIBRATO_CENTS at VIBRATO_HZ driven
 * by one LFO shared by the clip. Live transport and offline render go through the same call (noteClipEngine), so what
 * is heard is what is exported. Sample-bounced wavetable clips (`voice.wt`) are not bent (their notes are one buffer).
 */
import type { ClipController } from './timelineTypes.ts'

export const BEND_RANGE = 2
export const VIBRATO_CENTS = 60
export const VIBRATO_HZ = 5.5

/** Bend wheel position (-1..1) at clip-relative second `t` (the last event at or before it; 0 before the first). */
export function bendAt(ctrl: readonly ClipController[], t: number): number {
  let v = 0
  for (const c of ctrl) { if (c.kind !== 'bend' || c.t > t + 1e-9) continue; v = c.value }
  return v
}
/** Mod wheel (CC1) 0..1 at clip-relative second `t`. */
export function modAt(ctrl: readonly ClipController[], t: number): number {
  let v = 0
  for (const c of ctrl) { if (c.kind !== 'cc' || c.cc !== 1 || c.t > t + 1e-9) continue; v = c.value / 127 }
  return v
}
export const hasBend = (ctrl: readonly ClipController[] | undefined): boolean => !!ctrl?.some((c) => c.kind === 'bend')
export const hasMod = (ctrl: readonly ClipController[] | undefined): boolean => !!ctrl?.some((c) => c.kind === 'cc' && c.cc === 1)

interface Detunable { detune?: AudioParam }

/**
 * Schedules the bend curve on one voice's sources: its value at the voice's start, then every bend event while the voice
 * sounds. `startTimelineSec` is where the voice starts on the timeline, `ctxStart` its audio-context time.
 */
export function bendVoice(
  sources: readonly AudioScheduledSourceNode[], ctrl: readonly ClipController[], clipStart: number, startTimelineSec: number, ctxStart: number, endTimelineSec: number,
): void {
  const bends = ctrl.filter((c) => c.kind === 'bend')
  if (!bends.length) return
  for (const src of sources) {
    const p = (src as unknown as Detunable).detune
    if (!p) continue
    p.setValueAtTime(bendAt(ctrl, startTimelineSec - clipStart) * BEND_RANGE * 100, ctxStart)
    for (const e of bends) {
      const at = clipStart + e.t
      if (at > startTimelineSec && at < endTimelineSec) p.setValueAtTime(e.value * BEND_RANGE * 100, ctxStart + (at - startTimelineSec))
    }
  }
}

/** One vibrato LFO for the clip: its depth follows the mod wheel. Returns the depth gain to feed `detune`s, and the LFO. */
export function makeVibrato(ctx: BaseAudioContext, ctrl: readonly ClipController[], clipStart: number, playFromSec: number, ctxStartTime: number, stopTimelineSec: number): { depth: GainNode; lfo: OscillatorNode } {
  const lfo = ctx.createOscillator()
  lfo.frequency.value = VIBRATO_HZ
  const depth = ctx.createGain()
  depth.gain.setValueAtTime(modAt(ctrl, playFromSec - clipStart) * VIBRATO_CENTS, ctxStartTime)
  for (const e of ctrl) {
    if (e.kind !== 'cc' || e.cc !== 1) continue
    const at = clipStart + e.t
    if (at > playFromSec) depth.gain.setValueAtTime((e.value / 127) * VIBRATO_CENTS, ctxStartTime + (at - playFromSec))
  }
  lfo.connect(depth)
  lfo.start(ctxStartTime)
  lfo.stop(ctxStartTime + Math.max(0.1, stopTimelineSec - playFromSec))
  return { depth, lfo }
}
export function vibratoVoice(sources: readonly AudioScheduledSourceNode[], depth: GainNode): void {
  for (const src of sources) { const p = (src as unknown as Detunable).detune; if (p) depth.connect(p) }
}
