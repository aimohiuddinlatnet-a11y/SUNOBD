/**
 * Synth patches as data: a complete patch from a partial one (the kernel's defaults fill the gaps), a hostile or damaged
 * patch made safe (every number clamped to what the kernel accepts, unknown values dropped), and the project's user patch
 * library (STU-022: patches saved by the user are kept in `project.synthPatches`, so they save, undo and travel with the
 * project). Pure: no Vue, no Web Audio.
 */
import { MAX_MOD_SLOTS, MOD_DESTS, MOD_SOURCES, loadSynth } from './synthEngine.ts'
import type { Adsr, FilterType, LfoWave, ModDest, ModSource, OscWave, SynthPatch } from './synthEngine.ts'

export const MAX_USER_PATCHES = 64
export const PATCH_NAME_MAX = 40

const WAVES: readonly OscWave[] = ['saw', 'square', 'tri', 'sine', 'wt']
const LFO_WAVES: readonly LfoWave[] = ['sine', 'tri', 'saw', 'square', 'sh']
const FILTERS: readonly FilterType[] = ['lp', 'hp', 'bp']

const num = (v: unknown, lo: number, hi: number, d: number): number => (typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : d)
const pick = <T extends string>(v: unknown, list: readonly T[], d: T): T => (typeof v === 'string' && (list as readonly string[]).includes(v) ? (v as T) : d)
const obj = (v: unknown): Record<string, unknown> => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {})

/** A complete patch from a partial one (the kernel's defaults for what is missing). */
export function fullPatch(p: Partial<SynthPatch>): SynthPatch {
  const d = loadSynth().defaultPatch()
  return JSON.parse(JSON.stringify({ ...d, ...p, osc: [{ ...d.osc[0], ...(p.osc?.[0] ?? {}) }, { ...d.osc[1], ...(p.osc?.[1] ?? {}) }],
    poly: { ...d.poly, ...(p.poly ?? {}) }, ampEnv: { ...d.ampEnv, ...(p.ampEnv ?? {}) }, fltEnv: { ...d.fltEnv, ...(p.fltEnv ?? {}) },
    filter: { ...d.filter, ...(p.filter ?? {}) }, lfo: [{ ...d.lfo[0], ...(p.lfo?.[0] ?? {}) }, { ...d.lfo[1], ...(p.lfo?.[1] ?? {}) }], mod: p.mod ?? [] })) as SynthPatch
}

export function cleanName(v: unknown, fallback = 'Patch'): string {
  const s = typeof v === 'string' ? v.replace(/[\u0000-\u001f]/g, '').trim().slice(0, PATCH_NAME_MAX) : ''
  return s || fallback
}

/** A patch read from untrusted data (a project file, a message): same shape as fullPatch, every field in range. Null when it is not an object. */
export function readPatch(raw: unknown): SynthPatch | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const r = obj(raw)
  const d = loadSynth().defaultPatch()
  const env = (v: unknown, base: Adsr): Adsr => { const o = obj(v); return { a: num(o.a, 0, 4, base.a), d: num(o.d, 0, 4, base.d), s: num(o.s, 0, 1, base.s), r: num(o.r, 0, 4, base.r) } }
  const osc = (v: unknown, base: SynthPatch['osc'][0]): SynthPatch['osc'][0] => {
    const o = obj(v)
    return { wave: pick(o.wave, WAVES, base.wave), level: num(o.level, 0, 1, base.level), semis: Math.round(num(o.semis, -48, 48, base.semis)), cents: num(o.cents, -100, 100, base.cents),
      unison: Math.round(num(o.unison, 1, 8, base.unison)), detune: num(o.detune, 0, 100, base.detune), spread: num(o.spread, 0, 1, base.spread), pw: num(o.pw, 0.05, 0.95, base.pw), wt: num(o.wt, 0, 1, base.wt) }
  }
  const lfo = (v: unknown, base: SynthPatch['lfo'][0]): SynthPatch['lfo'][0] => { const o = obj(v); return { wave: pick(o.wave, LFO_WAVES, base.wave), rate: num(o.rate, 0.01, 40, base.rate), delay: num(o.delay, 0, 10, base.delay) } }
  const oscs = Array.isArray(r.osc) ? r.osc : [], lfos = Array.isArray(r.lfo) ? r.lfo : []
  const poly = obj(r.poly), flt = obj(r.filter)
  const mod = (Array.isArray(r.mod) ? r.mod : []).flatMap((m) => {
    const o = obj(m)
    if (!(MOD_SOURCES as readonly string[]).includes(o.src as string) || !(MOD_DESTS as readonly string[]).includes(o.dst as string)) return []
    return [{ src: o.src as ModSource, dst: o.dst as ModDest, amount: num(o.amount, -4, 4, 0) }]
  }).slice(0, MAX_MOD_SLOTS)
  return {
    name: cleanName(r.name, d.name), master: num(r.master, 0, 1, d.master), bendRange: num(r.bendRange, 0, 24, d.bendRange),
    poly: { voices: Math.round(num(poly.voices, 1, 16, d.poly.voices)), steal: poly.steal === 'quietest' ? 'quietest' : 'oldest' },
    osc: [osc(oscs[0], d.osc[0]), osc(oscs[1], d.osc[1])], ampEnv: env(r.ampEnv, d.ampEnv), fltEnv: env(r.fltEnv, d.fltEnv),
    filter: { type: pick(flt.type, FILTERS, d.filter.type), cutoff: num(flt.cutoff, 20, 20000, d.filter.cutoff), res: num(flt.res, 0, 0.95, d.filter.res), envAmt: num(flt.envAmt, -8, 8, d.filter.envAmt), keyTrack: num(flt.keyTrack, 0, 1, d.filter.keyTrack) },
    lfo: [lfo(lfos[0], d.lfo[0]), lfo(lfos[1], d.lfo[1])], mod,
  }
}

/** The user library read from a project (damaged entries dropped, names unique, at most MAX_USER_PATCHES). */
export function readPatchLibrary(raw: unknown): SynthPatch[] {
  const out: SynthPatch[] = []
  for (const x of Array.isArray(raw) ? raw : []) {
    const p = readPatch(x)
    if (p && out.length < MAX_USER_PATCHES && !out.some((o) => o.name === p.name)) out.push(p)
  }
  return out
}

/** The library with `patch` saved under `name` (replacing a patch of that name). Throws when the library is full. */
export function savePatch(lib: readonly SynthPatch[], name: string, patch: SynthPatch): SynthPatch[] {
  const n = cleanName(name)
  const p = readPatch({ ...patch, name: n })!
  const i = lib.findIndex((x) => x.name === n)
  if (i < 0 && lib.length >= MAX_USER_PATCHES) throw new Error(`at most ${MAX_USER_PATCHES} patches`)
  return i < 0 ? [...lib, p] : lib.map((x, j) => (j === i ? p : x))
}
export const deletePatch = (lib: readonly SynthPatch[], name: string): SynthPatch[] => lib.filter((x) => x.name !== name)
