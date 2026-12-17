/**
 * MIDI learn (DAW-021, STU-028): a hardware knob or fader (a Control Change) is tied to a mixer parameter by moving
 * it while a target is waiting. Mappings live in the project (`project.midiMap`) with the lane they control.
 */
import { clampParam, fromUnit, isAutoParam } from './automation.ts'
import type { AutoParamId } from './automation.ts'

export interface MidiMapping {
  id: string
  /** 1..16, or 0 = any channel. */
  channel: number
  cc: number
  /** A lane's id, or 'master' (volume only is mapped there). */
  laneId: string
  param: AutoParamId
  /** Reverses the direction (a knob wired the other way). */
  invert?: boolean
}

export interface MidiCC { channel: number; cc: number; value: number }

/** A Control Change out of raw MIDI bytes (channel 1..16), or null for anything else. */
export function parseCC(data: ArrayLike<number> | null | undefined): MidiCC | null {
  if (!data || data.length < 3) return null
  if ((data[0] & 0xf0) !== 0xb0) return null
  return { channel: (data[0] & 0x0f) + 1, cc: data[1] & 0x7f, value: data[2] & 0x7f }
}

/** A controller value 0..127 as the parameter's value. */
export function ccToParam(m: Pick<MidiMapping, 'param' | 'invert'>, value: number): number {
  const u = Math.max(0, Math.min(127, value)) / 127
  return clampParam(m.param, fromUnit(m.param, m.invert ? 1 - u : u))
}

/** The mappings a message drives. */
export function mappingsFor(map: readonly MidiMapping[], msg: MidiCC): MidiMapping[] {
  return map.filter((m) => m.cc === msg.cc && (m.channel === 0 || m.channel === msg.channel))
}

/** Adds a mapping; a controller drives one target, so an earlier one on the same controller or target is replaced. */
export function learnMapping(map: readonly MidiMapping[], next: MidiMapping): MidiMapping[] {
  return [...map.filter((m) => !(m.channel === next.channel && m.cc === next.cc) && !(m.laneId === next.laneId && m.param === next.param)), next]
}
export function removeMapping(map: readonly MidiMapping[], id: string): MidiMapping[] {
  return map.filter((m) => m.id !== id)
}
/** Drops mappings of lanes that are gone. */
export function pruneMappings(map: readonly MidiMapping[], laneIds: readonly string[]): MidiMapping[] {
  return map.filter((m) => m.laneId === 'master' || laneIds.includes(m.laneId))
}

export function normalizeMidiMap(raw: unknown): MidiMapping[] {
  if (!Array.isArray(raw)) return []
  const out: MidiMapping[] = []
  for (const r of raw) {
    if (!r || typeof r !== 'object') continue
    const o = r as Record<string, unknown>
    if (typeof o.id !== 'string' || typeof o.laneId !== 'string' || !isAutoParam(o.param)) continue
    const cc = Number(o.cc)
    const channel = Number(o.channel ?? 0)
    if (!Number.isInteger(cc) || cc < 0 || cc > 127 || !Number.isInteger(channel) || channel < 0 || channel > 16) continue
    out.push({ id: o.id, channel, cc, laneId: o.laneId, param: o.param, ...(o.invert === true ? { invert: true } : {}) })
  }
  return out
}

export function describeMapping(m: MidiMapping): string {
  return `CC ${m.cc}${m.channel ? ` ch ${m.channel}` : ''}`
}
