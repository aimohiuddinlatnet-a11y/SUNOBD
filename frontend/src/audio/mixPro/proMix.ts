/**
 * The pro mixer's project state (stored in `project.proMix`, so it saves, loads and undoes with the project):
 * per-lane gate and sidechain compressor, insert order and bypass for the fixed effect chain, bus routing and sends,
 * user buses, the master chain's limiter and the reference of a user impulse response. Pure data and rules, no Web
 * Audio: everything that reaches the audio graph goes through normalizeProMix, so a damaged or hostile project (or a
 * preset file) cannot put an out-of-range value, a missing lane, a duplicate stage or a sidechain loop on the graph.
 */
import type { ChannelSettings, MasterSettings } from '../mixerEngine'
import { DYN_PARAM_DEFS, limiterLatencyFrames } from './proDsp.ts'
import type { DynParamName } from './proDsp.ts'

export const INSERT_STAGES = ['filter', 'bitcrush', 'dist', 'chorus', 'delay', 'eq', 'comp'] as const
export type InsertStage = (typeof INSERT_STAGES)[number]
export const BYPASS_KEYS = [...INSERT_STAGES, 'reverb'] as const
export type BypassKey = (typeof BYPASS_KEYS)[number]
export const DEFAULT_INSERT_ORDER: readonly InsertStage[] = INSERT_STAGES

export const MAX_BUSES = 8
export const MAX_SENDS = 8
export const MASTER_ROUTE = 'master'

export interface GateSettings { enabled: boolean; threshold: number; ratio: number; range: number; attack: number; hold: number; release: number }
export interface SidechainSettings {
  enabled: boolean
  /** The lane whose output is the key (null: the compressor listens to its own lane). */
  sourceLaneId: string | null
  threshold: number
  ratio: number
  knee: number
  attack: number
  release: number
  makeup: number
}
export interface SendSettings { busId: string; level: number }
export interface LaneProState {
  gate: GateSettings
  sidechain: SidechainSettings
  insertOrder: InsertStage[]
  bypass: Partial<Record<BypassKey, boolean>>
  /** 'master' or a bus id: where the lane's output goes (a group). */
  route: string
  sends: SendSettings[]
}
export interface BusState { id: string; name: string; settings: ChannelSettings }
export interface MasterProState {
  limiter: { enabled: boolean; ceilingDb: number; releaseMs: number }
  /** The master strip's compressor times (the "bus compression"), milliseconds. */
  compAttackMs: number
  compReleaseMs: number
  /** The built-in master limiter (a browser compressor at -2 dB plus a soft clip). On by default; off only for a comparison or when the pro limiter is used. */
  builtInLimiter: boolean
}
/** A user impulse response: where the audio is kept is the impulse store (userImpulse.ts), the project keeps this. */
export interface ImpulseRef { name: string; sha256: string; durationSec: number; channels: number; sampleRate: number }
export interface ProMixState {
  version: 1
  lanes: Record<string, LaneProState>
  buses: BusState[]
  master: MasterProState
  ir: ImpulseRef | null
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
function num(v: unknown, lo: number, hi: number, def: number): number {
  return typeof v === 'number' && Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : def
}
const bool = (v: unknown, def = false): boolean => (typeof v === 'boolean' ? v : def)
const ID_RE = /^[A-Za-z0-9_.-]{1,64}$/
const idOf = (v: unknown): string | null => (typeof v === 'string' && ID_RE.test(v) ? v : null)
const nameOf = (v: unknown, def: string): string => {
  const s = typeof v === 'string' ? v.replace(/[\u0000-\u001f]/g, '').trim().slice(0, 60) : ''
  return s || def
}

export function defaultGate(): GateSettings { return { enabled: false, threshold: -50, ratio: 4, range: 60, attack: 1, hold: 20, release: 120 } }
export function defaultSidechain(): SidechainSettings {
  return { enabled: false, sourceLaneId: null, threshold: -24, ratio: 4, knee: 0, attack: 10, release: 150, makeup: 0 }
}
export function defaultLanePro(): LaneProState {
  return { gate: defaultGate(), sidechain: defaultSidechain(), insertOrder: [...DEFAULT_INSERT_ORDER], bypass: {}, route: MASTER_ROUTE, sends: [] }
}
export function defaultMasterPro(): MasterProState {
  return { limiter: { enabled: false, ceilingDb: -1, releaseMs: 100 }, compAttackMs: 3, compReleaseMs: 250, builtInLimiter: true }
}
export function defaultProMix(): ProMixState {
  return { version: 1, lanes: {}, buses: [], master: defaultMasterPro(), ir: null }
}

function normGate(raw: unknown): GateSettings {
  const d = defaultGate(), r = isObj(raw) ? raw : {}
  return {
    enabled: bool(r.enabled), threshold: num(r.threshold, -90, 0, d.threshold), ratio: num(r.ratio, 1, 50, d.ratio),
    range: num(r.range, 0, 90, d.range), attack: num(r.attack, 0.05, 200, d.attack), hold: num(r.hold, 0, 1000, d.hold),
    release: num(r.release, 1, 4000, d.release),
  }
}
function normSidechain(raw: unknown, laneIds: Set<string>, self: string): SidechainSettings {
  const d = defaultSidechain(), r = isObj(raw) ? raw : {}
  const src = idOf(r.sourceLaneId)
  return {
    enabled: bool(r.enabled), sourceLaneId: src && src !== self && laneIds.has(src) ? src : null,
    threshold: num(r.threshold, -90, 0, d.threshold), ratio: num(r.ratio, 1, 40, d.ratio), knee: num(r.knee, 0, 30, d.knee),
    attack: num(r.attack, 0.05, 300, d.attack), release: num(r.release, 1, 4000, d.release), makeup: num(r.makeup, -24, 36, d.makeup),
  }
}
/** A permutation of the seven stages: anything else (missing, repeated or unknown stage) is the default order. */
export function normInsertOrder(raw: unknown): InsertStage[] {
  if (Array.isArray(raw) && raw.length === INSERT_STAGES.length && INSERT_STAGES.every((s) => raw.includes(s)) && new Set(raw).size === raw.length) {
    return [...raw] as InsertStage[]
  }
  return [...DEFAULT_INSERT_ORDER]
}

/** The order when it is a permutation of the seven stages, else null. */
export function normalizeInsertOrderOrNull(raw: unknown): InsertStage[] | null {
  return Array.isArray(raw) && raw.length === INSERT_STAGES.length && new Set(raw).size === raw.length && INSERT_STAGES.every((s) => raw.includes(s)) ? ([...raw] as InsertStage[]) : null
}

/** Lane ids whose sidechain source chain loops back to the lane (a -> b -> a): those links are cut. */
function cutSidechainLoops(lanes: Record<string, LaneProState>): void {
  for (const id of Object.keys(lanes)) {
    const seen = new Set<string>([id])
    let cur = lanes[id]?.sidechain.sourceLaneId ?? null
    while (cur) {
      if (seen.has(cur)) { lanes[id].sidechain.sourceLaneId = null; break }
      seen.add(cur)
      cur = lanes[cur]?.sidechain.sourceLaneId ?? null
    }
  }
}

/**
 * A safe state from anything: `raw` is what a project file, a preset or an assistant plan carries. `laneIds` are the
 * project's lanes (state for lanes that no longer exist is dropped); `busBase` is a neutral channel setting for a bus
 * with no usable settings, `sanitizeSettings` clamps a bus's settings (injected: the defaults live in mixerEngine).
 */
export function normalizeProMix(
  raw: unknown,
  laneIds: readonly string[],
  busBase: () => ChannelSettings,
  sanitizeSettings: (raw: unknown, base: ChannelSettings) => ChannelSettings,
): ProMixState {
  const out = defaultProMix()
  if (!isObj(raw)) return out
  const lanes = new Set(laneIds)
  const rawBuses = Array.isArray(raw.buses) ? raw.buses : []
  const busIds = new Set<string>()
  for (const b of rawBuses.slice(0, 64)) {
    if (out.buses.length >= MAX_BUSES) break
    if (!isObj(b)) continue
    const id = idOf(b.id)
    if (!id || busIds.has(id) || lanes.has(id) || id === MASTER_ROUTE) continue
    busIds.add(id)
    out.buses.push({ id, name: nameOf(b.name, `Bus ${out.buses.length + 1}`), settings: sanitizeSettings(b.settings, busBase()) })
  }
  const rl = isObj(raw.lanes) ? raw.lanes : {}
  for (const id of laneIds) {
    const r = rl[id]
    if (!isObj(r)) continue
    const route = typeof r.route === 'string' && busIds.has(r.route) ? r.route : MASTER_ROUTE
    const sends: SendSettings[] = []
    for (const s of Array.isArray(r.sends) ? r.sends.slice(0, MAX_SENDS) : []) {
      if (isObj(s) && typeof s.busId === 'string' && busIds.has(s.busId) && !sends.some((x) => x.busId === s.busId)) {
        sends.push({ busId: s.busId, level: num(s.level, 0, 2, 0) })
      }
    }
    const bypass: Partial<Record<BypassKey, boolean>> = {}
    if (isObj(r.bypass)) for (const k of BYPASS_KEYS) if (r.bypass[k] === true) bypass[k] = true
    out.lanes[id] = { gate: normGate(r.gate), sidechain: normSidechain(r.sidechain, lanes, id), insertOrder: normInsertOrder(r.insertOrder), bypass, route, sends }
  }
  cutSidechainLoops(out.lanes)
  const m = isObj(raw.master) ? raw.master : {}
  const lim = isObj(m.limiter) ? m.limiter : {}
  const dm = defaultMasterPro()
  out.master = {
    limiter: { enabled: bool(lim.enabled), ceilingDb: num(lim.ceilingDb, -24, 0, dm.limiter.ceilingDb), releaseMs: num(lim.releaseMs, 5, 2000, dm.limiter.releaseMs) },
    compAttackMs: num(m.compAttackMs, 0.1, 100, dm.compAttackMs), compReleaseMs: num(m.compReleaseMs, 5, 1000, dm.compReleaseMs),
    builtInLimiter: m.builtInLimiter !== false,
  }
  const ir = isObj(raw.ir) ? raw.ir : null
  if (ir && typeof ir.sha256 === 'string' && /^[0-9a-f]{64}$/.test(ir.sha256)) {
    out.ir = {
      name: nameOf(ir.name, 'impulse'), sha256: ir.sha256, durationSec: num(ir.durationSec, 0.01, 10, 1),
      channels: num(ir.channels, 1, 2, 2), sampleRate: num(ir.sampleRate, 8000, 192000, 48000),
    }
  }
  return out
}

const sameBypass = (a: Partial<Record<BypassKey, boolean>>): boolean => BYPASS_KEYS.some((k) => a[k])
const sameOrder = (o: readonly InsertStage[]): boolean => o.every((s, i) => s === DEFAULT_INSERT_ORDER[i])

export function laneNeedsDynamics(lp: LaneProState | undefined): boolean {
  return !!lp && (lp.gate.enabled || lp.sidechain.enabled)
}
/** True when the state changes anything a plain project would not have (the pro runtime is only built then). */
export function isProActive(s: ProMixState | undefined | null): boolean {
  if (!s) return false
  if (s.buses.length || s.ir || s.master.limiter.enabled || !s.master.builtInLimiter) return true
  const d = defaultMasterPro()
  if (s.master.compAttackMs !== d.compAttackMs || s.master.compReleaseMs !== d.compReleaseMs) return true
  return Object.values(s.lanes).some((l) => laneNeedsDynamics(l) || sameBypass(l.bypass) || !sameOrder(l.insertOrder) || l.route !== MASTER_ROUTE || l.sends.length > 0)
}

/** Settings with the bypassed stages made neutral: what the strip's effect nodes are told while a stage is bypassed. */
export function applyBypass(settings: ChannelSettings, bypass: Partial<Record<BypassKey, boolean>> | undefined): ChannelSettings {
  if (!bypass || !sameBypass(bypass)) return settings
  const s = { ...settings }
  if (bypass.filter) s.filter = { ...s.filter, enabled: false }
  if (bypass.bitcrush) s.bitcrusher = { ...s.bitcrusher, enabled: false }
  if (bypass.dist) s.distortion = { ...s.distortion, enabled: false }
  if (bypass.chorus) s.chorus = { ...s.chorus, enabled: false }
  if (bypass.delay) s.delay = { ...s.delay, enabled: false }
  if (bypass.eq) s.eq = { low: 0, mid: 0, high: 0 }
  if (bypass.comp) s.comp = { ...s.comp, ratio: 1 }
  if (bypass.reverb) s.reverb = { mix: 0 }
  return s
}

/** The worklet parameters of a lane's dynamics node (k-rate values by name). */
export function dynParamsFor(lp: LaneProState): Record<DynParamName, number> {
  const v: Record<string, number> = Object.fromEntries(DYN_PARAM_DEFS.map((d) => [d.name, d.def]))
  const g = lp.gate, c = lp.sidechain
  Object.assign(v, {
    gateOn: g.enabled ? 1 : 0, gateThr: g.threshold, gateRatio: g.ratio, gateRange: g.range, gateAtk: g.attack, gateHold: g.hold, gateRel: g.release,
    compOn: c.enabled ? 1 : 0, compThr: c.threshold, compRatio: c.ratio, compKnee: c.knee, compAtk: c.attack, compRel: c.release, compMakeup: c.makeup,
    keyExt: c.enabled && c.sourceLaneId ? 1 : 0,
  })
  return v as Record<DynParamName, number>
}

/**
 * The look-ahead of the browser's DynamicsCompressorNode (6 ms in Chromium and Gecko). Every channel strip has one, so a signal
 * that passes a bus strip arrives one look-ahead after a signal that goes straight to the master; the pro mixer delays the
 * direct paths by this much whenever a bus is in use (measured: 264 frames at 44.1 kHz, qa/evidence/5090/audit/mixer_qualification).
 */
export const COMP_LOOKAHEAD_SEC = 0.006
export const busPathDelayFrames = (sampleRate: number): number => Math.max(1, Math.floor(COMP_LOOKAHEAD_SEC * sampleRate + 1e-6))

/** Whether any track is routed to a bus or sends to one (buses that exist but carry nothing change nothing). */
export function busesInUse(s: ProMixState | undefined | null): boolean {
  if (!s || !s.buses.length) return false
  const ids = new Set(s.buses.map((b) => b.id))
  return Object.values(s.lanes).some((l) => ids.has(l.route) || l.sends.some((x) => ids.has(x.busId)))
}

/** Frames the pro mixer delays the signal by: the limiter's look-ahead (while on) plus the bus-path alignment (while buses are in use). */
export function proLatencyFrames(s: ProMixState | undefined | null, sampleRate: number): number {
  return (s?.master.limiter.enabled ? limiterLatencyFrames(sampleRate) : 0) + (busesInUse(s) ? busPathDelayFrames(sampleRate) : 0)
}

/** Longest time `b` is sounding after its input stops, counting the impulse response, the bus effects and the limiter's release. */
export function proExtraTailSeconds(s: ProMixState | undefined | null, effectTail: (c: ChannelSettings) => number): number {
  if (!s) return 0
  let t = 0
  if (s.ir && s.ir.durationSec > 2) t = Math.max(t, s.ir.durationSec - 2)
  for (const b of s.buses) t = Math.max(t, effectTail(b.settings))
  if (s.master.limiter.enabled) t = Math.max(t, s.master.limiter.releaseMs / 1000)
  return t
}

// ---- mixer presets ----

export interface PresetLane { id: string; name: string; settings: ChannelSettings }
export interface MixPreset {
  version: 1
  kind: 'l23-mix-preset'
  name: string
  savedAt: string
  lanes: PresetLane[]
  master: MasterSettings
  pro: ProMixState | null
}
export const MAX_PRESETS = 50
export const MAX_PRESET_BYTES = 400_000
export const PRESET_KEY = 'l23_mix_presets'

export class PresetError extends Error {}

export function makePreset(
  name: string,
  lanes: readonly { id: string; name: string; settings: ChannelSettings }[],
  master: MasterSettings,
  pro: ProMixState | undefined | null,
  now: Date = new Date(),
): MixPreset {
  const clean = nameOf(name, '')
  if (!clean) throw new PresetError('a preset needs a name')
  return {
    version: 1, kind: 'l23-mix-preset', name: clean, savedAt: now.toISOString(),
    lanes: lanes.map((l) => ({ id: l.id, name: l.name, settings: structuredCloneJson(l.settings) })),
    master: structuredCloneJson(master), pro: pro ? structuredCloneJson(pro) : null,
  }
}
function structuredCloneJson<T>(v: T): T { return JSON.parse(JSON.stringify(v)) as T }

/** A preset from text (a file the user picked or a stored copy): refuses anything that is not one, clamps every value. */
export function parsePreset(
  text: string,
  base: () => ChannelSettings,
  baseMaster: () => MasterSettings,
  sanitize: (raw: unknown, base: ChannelSettings) => ChannelSettings,
): MixPreset {
  if (typeof text !== 'string' || text.length > MAX_PRESET_BYTES) throw new PresetError('the file is too large to be a mixer preset')
  let raw: unknown
  try { raw = JSON.parse(text) } catch { throw new PresetError('the file is not valid JSON') }
  if (!isObj(raw) || raw.kind !== 'l23-mix-preset' || raw.version !== 1) throw new PresetError('this is not an L23 mixer preset')
  const lanes: PresetLane[] = []
  for (const l of Array.isArray(raw.lanes) ? raw.lanes.slice(0, 64) : []) {
    if (!isObj(l)) continue
    const id = idOf(l.id)
    if (!id) continue
    lanes.push({ id, name: nameOf(l.name, id), settings: sanitize(l.settings, base()) })
  }
  const master = sanitize(raw.master, { ...base(), ...baseMaster(), pan: 0, muted: false, solo: false } as ChannelSettings)
  const { pan: _p, muted: _m, solo: _s, ...masterOnly } = master
  const ids = lanes.map((l) => l.id)
  const pro = raw.pro ? normalizeProMix(raw.pro, ids, base, sanitize) : null
  const name = nameOf(raw.name, '')
  if (!name) throw new PresetError('the preset has no name')
  return { version: 1, kind: 'l23-mix-preset', name, savedAt: typeof raw.savedAt === 'string' ? raw.savedAt.slice(0, 40) : '', lanes, master: masterOnly as MasterSettings, pro }
}

export interface PresetApplyResult {
  lanes: { id: string; settings: ChannelSettings }[]
  master: MasterSettings
  pro: ProMixState | null
  matched: number
  unmatched: number
}
/** Which project lane gets which preset lane: by id, else by (unique) name, else by position. Nothing is invented for the rest. */
export function planPresetApply(
  preset: MixPreset,
  lanes: readonly { id: string; name: string }[],
  base: () => ChannelSettings,
  sanitize: (raw: unknown, base: ChannelSettings) => ChannelSettings,
  baseSanitizeBus: () => ChannelSettings = base,
): PresetApplyResult {
  const used = new Set<number>()
  const byId = new Map(preset.lanes.map((l, i) => [l.id, i]))
  const result: { id: string; settings: ChannelSettings }[] = []
  const idMap = new Map<string, string>()
  lanes.forEach((lane, idx) => {
    let at = byId.get(lane.id)
    if (at === undefined || used.has(at)) {
      const named = preset.lanes.map((l, i) => (l.name === lane.name && !used.has(i) ? i : -1)).filter((i) => i >= 0)
      at = named.length === 1 ? named[0] : undefined
    }
    if (at === undefined && preset.lanes.length === lanes.length && !used.has(idx)) at = idx
    if (at === undefined || used.has(at)) return
    used.add(at)
    idMap.set(preset.lanes[at].id, lane.id)
    result.push({ id: lane.id, settings: sanitize(preset.lanes[at].settings, base()) })
  })
  let pro: ProMixState | null = null
  if (preset.pro) {
    // the preset's per-lane state is carried over to the lanes it was matched to
    const remapped: Record<string, unknown> = {}
    for (const [pid, ps] of Object.entries(preset.pro.lanes)) {
      const to = idMap.get(pid)
      if (!to) continue
      const copy = structuredCloneJson(ps)
      if (copy.sidechain.sourceLaneId) copy.sidechain.sourceLaneId = idMap.get(copy.sidechain.sourceLaneId) ?? null
      remapped[to] = copy
    }
    pro = normalizeProMix({ ...preset.pro, lanes: remapped }, lanes.map((l) => l.id), baseSanitizeBus, sanitize)
  }
  return { lanes: result, master: structuredCloneJson(preset.master), pro, matched: result.length, unmatched: lanes.length - result.length }
}

export interface KeyValueStore { getItem(k: string): string | null; setItem(k: string, v: string): void }

export function listPresets(store: KeyValueStore | null, base: () => ChannelSettings, baseMaster: () => MasterSettings, sanitize: (raw: unknown, base: ChannelSettings) => ChannelSettings): MixPreset[] {
  if (!store) return []
  let list: unknown
  try { list = JSON.parse(store.getItem(PRESET_KEY) || '[]') } catch { return [] }
  if (!Array.isArray(list)) return []
  const out: MixPreset[] = []
  for (const item of list.slice(0, MAX_PRESETS)) {
    try { out.push(parsePreset(JSON.stringify(item), base, baseMaster, sanitize)) } catch { /* a damaged entry is skipped, the others stay */ }
  }
  return out
}
export function savePreset(store: KeyValueStore, existing: readonly MixPreset[], preset: MixPreset): MixPreset[] {
  const list = [...existing.filter((p) => p.name !== preset.name), preset]
  if (list.length > MAX_PRESETS) throw new PresetError(`at most ${MAX_PRESETS} presets are kept`)
  store.setItem(PRESET_KEY, JSON.stringify(list))
  return list
}
export function deletePreset(store: KeyValueStore, existing: readonly MixPreset[], name: string): MixPreset[] {
  const list = existing.filter((p) => p.name !== name)
  store.setItem(PRESET_KEY, JSON.stringify(list))
  return list
}

// ---- clamping a channel's settings (a preset or a bus) ----

const RANGES: Record<string, [number, number]> = {
  volume: [0, 2], pan: [-1, 1], low: [-24, 24], mid: [-24, 24], high: [-24, 24], threshold: [-90, 0], ratio: [1, 20],
  mix: [0, 1], frequency: [20, 22000], resonance: [0.1, 30], amount: [0, 1], time: [0.01, 5], feedback: [0, 0.95],
  rate: [0.1, 10], depth: [0, 0.01], bits: [1, 16],
}
/** Every known key of `base` takes the value of `raw` if it is of the same type (numbers clamped), else the base value. */
export function sanitizeSettings(raw: unknown, base: ChannelSettings): ChannelSettings {
  const walk = (r: unknown, b: unknown, key: string): unknown => {
    if (isObj(b)) {
      const o: Record<string, unknown> = {}
      for (const k of Object.keys(b)) o[k] = walk(isObj(r) ? r[k] : undefined, b[k], k)
      return o
    }
    if (typeof b === 'number') {
      const [lo, hi] = RANGES[key] ?? [-1e6, 1e6]
      return num(r, lo, hi, b)
    }
    if (typeof b === 'boolean') return bool(r, b)
    if (typeof b === 'string') return typeof r === 'string' && (key !== 'type' || r === 'lowpass' || r === 'highpass') ? r : b
    return b
  }
  return walk(raw, base, '') as ChannelSettings
}

/** A bus id that no lane or bus uses. */
export function freshBusId(state: ProMixState, laneIds: readonly string[]): string {
  const used = new Set([...laneIds, ...state.buses.map((b) => b.id)])
  for (let i = 1; i < 1000; i++) if (!used.has(`bus${i}`)) return `bus${i}`
  return `bus${Date.now()}`
}
