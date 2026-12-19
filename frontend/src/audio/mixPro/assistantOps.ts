/**
 * The in-app assistant's plan -> confirm -> apply flow over a bounded set of timeline and mixer operations (STU-034 /
 * STU-035). It mirrors the MCP server's timeline flow (mcp/src/l23_mcp/studio_tools.py: propose on a copy, a hash of the
 * exact change bound to the project revision, apply only with that hash, undo) on the open editor project:
 *
 *   text or ops JSON --parseChat / validateOps--> ops --buildPlan (dry run on a copy)--> Plan {lines, revision, hash}
 *   confirm(plan id, expected hash) --> the new project (the caller commits it as ONE undo step) --> undo
 *
 * What a plan can do is a whitelist of declarative operations with typed, range-checked fields: no code, no shell, no
 * path or URL, no model or file. A free-form sentence is turned into operations by a deterministic grammar; the local
 * language model route (/api/assistant/v1/write) writes text drafts only and is not used to plan.
 */
import type { TimelineProject, Clip, TimelineLane } from '../timelineTypes'
import { BYPASS_KEYS, INSERT_STAGES, MAX_BUSES, MASTER_ROUTE, defaultLanePro, normalizeInsertOrderOrNull, normalizeProMix } from './proMix.ts'
import type { BypassKey, InsertStage, LaneProState, ProMixState } from './proMix.ts'
import type { ChannelSettings } from '../mixerEngine'
import { newLaneSound } from '../noteClips.ts'
import { PATTERNS, generatePattern, isDrumPattern } from './patternGen.ts'

export class PlanError extends Error {
  code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
    this.name = 'PlanError'
  }
}

export interface AssistantDeps {
  newId(): string
  busBase(): ChannelSettings
  sanitize(raw: unknown, base: ChannelSettings): ChannelSettings
  now(): number
}

export const MAX_OPS = 25
export const MAX_GENERATE_PER_PLAN = 1
export const PLAN_TTL_MS = 10 * 60 * 1000

export type Rule =
  | { kind: 'id' }
  | { kind: 'idOrNull' }
  | { kind: 'name' }
  | { kind: 'prompt' }
  | { kind: 'bool' }
  | { kind: 'num'; lo: number; hi: number }
  | { kind: 'enum'; values: readonly string[] }
  | { kind: 'order' }

const ID = /^[A-Za-z0-9_.:-]{1,80}$/
export const EFFECTS = ['filter', 'distortion', 'delay', 'chorus', 'bitcrusher'] as const
/** The parameters each effect takes (plus `enabled`); anything else is refused, so an effect cannot be given a field it has no use for. */
const EFFECT_FIELDS: Record<(typeof EFFECTS)[number], readonly string[]> = {
  filter: ['filter_type', 'frequency', 'resonance'], distortion: ['amount', 'mix'], delay: ['time', 'feedback', 'mix'],
  chorus: ['rate', 'depth', 'mix'], bitcrusher: ['bits', 'mix'],
}
/** A wet mix for an effect switched on without one (the mixer's own default is 0, which would be silent). */
const DEFAULT_MIX: Record<string, number> = { distortion: 0.5, delay: 0.3, chorus: 0.5, bitcrusher: 0.5 }
const SECONDS: Rule = { kind: 'num', lo: 0, hi: 86400 }
export const FIELD_RULES: Record<string, Rule> = {
  lane_id: { kind: 'id' }, clip_id: { kind: 'id' }, new_clip_id: { kind: 'id' }, bus_id: { kind: 'id' }, source_lane_id: { kind: 'idOrNull' },
  name: { kind: 'name' }, muted: { kind: 'bool' }, enabled: { kind: 'bool' }, bypassed: { kind: 'bool' },
  gain: { kind: 'num', lo: 0, hi: 2 }, pan: { kind: 'num', lo: -1, hi: 1 }, bpm: { kind: 'num', lo: 30, hi: 300 },
  timeline_start: SECONDS, at: SECONDS, trim_start: SECONDS, trim_end: SECONDS, fade_in: SECONDS, fade_out: SECONDS, start: SECONDS, end: SECONDS,
  threshold: { kind: 'num', lo: -90, hi: 0 }, ratio: { kind: 'num', lo: 1, hi: 40 }, range: { kind: 'num', lo: 0, hi: 90 },
  attack: { kind: 'num', lo: 0.05, hi: 300 }, hold: { kind: 'num', lo: 0, hi: 1000 }, release: { kind: 'num', lo: 1, hi: 4000 },
  makeup: { kind: 'num', lo: -24, hi: 36 }, level: { kind: 'num', lo: 0, hi: 2 }, mix: { kind: 'num', lo: 0, hi: 1 },
  low: { kind: 'num', lo: -24, hi: 24 }, mid: { kind: 'num', lo: -24, hi: 24 }, high: { kind: 'num', lo: -24, hi: 24 },
  ceiling_db: { kind: 'num', lo: -24, hi: 0 }, release_ms: { kind: 'num', lo: 5, hi: 2000 },
  stage: { kind: 'enum', values: BYPASS_KEYS }, order: { kind: 'order' }, route: { kind: 'id' },
  // bounded effect design (DAW-026 / STU-034): which of the channel's fixed effects, and its parameters, each in the mixer's own range
  effect: { kind: 'enum', values: EFFECTS }, filter_type: { kind: 'enum', values: ['lowpass', 'highpass'] },
  frequency: { kind: 'num', lo: 20, hi: 20000 }, resonance: { kind: 'num', lo: 0.1, hi: 20 }, amount: { kind: 'num', lo: 0, hi: 1 },
  time: { kind: 'num', lo: 0.01, hi: 1.5 }, feedback: { kind: 'num', lo: 0, hi: 0.9 }, rate: { kind: 'num', lo: 0.1, hi: 10 },
  depth: { kind: 'num', lo: 0, hi: 0.01 }, bits: { kind: 'num', lo: 1, hi: 16 },
  // arrangement and note clips (DAW-027 / STU-035)
  kind: { kind: 'enum', values: ['instrument', 'drums'] }, pattern: { kind: 'enum', values: PATTERNS }, mode: { kind: 'enum', values: ['major', 'minor'] },
  root: { kind: 'num', lo: 24, hi: 96 }, bars: { kind: 'num', lo: 1, hi: 32 },
  // generate-clip (DAW-027 / STU-035): a text prompt and a length; never audio, a path, a URL or a source track
  prompt: { kind: 'prompt' }, duration: { kind: 'num', lo: 5, hi: 60 },
}

/** op name -> [required fields, optional fields] */
export const OPS: Record<string, [readonly string[], readonly string[]]> = {
  // timeline (the MCP timeline_propose_edit set)
  rename_lane: [['lane_id', 'name'], []],
  move_clip: [['lane_id', 'clip_id', 'timeline_start'], []],
  trim_clip: [['lane_id', 'clip_id', 'trim_start', 'trim_end'], []],
  set_clip_fades: [['lane_id', 'clip_id', 'fade_in', 'fade_out'], []],
  set_clip_muted: [['lane_id', 'clip_id', 'muted'], []],
  remove_clip: [['lane_id', 'clip_id'], []],
  split_clip: [['lane_id', 'clip_id', 'at', 'new_clip_id'], []],
  duplicate_clip: [['lane_id', 'clip_id', 'timeline_start', 'new_clip_id'], []],
  set_lane_gain: [['lane_id', 'gain'], []],
  set_lane_pan: [['lane_id', 'pan'], []],
  set_lane_muted: [['lane_id', 'muted'], []],
  set_tempo: [['bpm'], []],
  add_lane: [['lane_id', 'name', 'kind'], []],
  add_note_clip: [['lane_id', 'new_clip_id', 'timeline_start', 'bars', 'pattern'], ['root', 'mode']],
  // an AI audio clip from a text prompt: queued on the GPU generation queue only after Confirm (see generateClip.ts)
  generate_clip: [['lane_id', 'new_clip_id', 'timeline_start', 'prompt', 'duration'], []],
  set_loop_region: [['enabled', 'start', 'end'], []],
  // mixer
  set_lane_eq: [['lane_id'], ['low', 'mid', 'high']],
  set_lane_comp: [['lane_id', 'threshold', 'ratio'], []],
  set_lane_reverb: [['lane_id', 'mix'], []],
  set_lane_effect: [['lane_id', 'effect', 'enabled'], ['filter_type', 'frequency', 'resonance', 'amount', 'mix', 'time', 'feedback', 'rate', 'depth', 'bits']],
  set_lane_gate: [['lane_id', 'enabled'], ['threshold', 'ratio', 'range', 'attack', 'hold', 'release']],
  set_lane_sidechain: [['lane_id', 'enabled'], ['source_lane_id', 'threshold', 'ratio', 'attack', 'release', 'makeup']],
  set_lane_bypass: [['lane_id', 'stage', 'bypassed'], []],
  set_insert_order: [['lane_id', 'order'], []],
  add_bus: [['bus_id', 'name'], []],
  set_bus_volume: [['bus_id', 'gain'], []],
  set_bus_muted: [['bus_id', 'muted'], []],
  set_lane_send: [['lane_id', 'bus_id', 'level'], []],
  set_lane_route: [['lane_id', 'route'], []],
  set_master_limiter: [['enabled'], ['ceiling_db', 'release_ms']],
}
export const OP_NAMES = Object.keys(OPS)

/**
 * The operation whitelist as plain JSON (backend/app/assistant_ops_spec.json is generated from it and a test fails on drift).
 * The backend's assistant inbox uses the copy to refuse an unknown or malformed plan before it is queued; this module stays
 * the authority: the editor validates again with validateOps and applies only after the user confirms.
 */
export function opsSpec(): Record<string, unknown> {
  const fields: Record<string, unknown> = {}
  for (const [k, r] of Object.entries(FIELD_RULES)) fields[k] = r.kind === 'num' ? { kind: 'num', lo: r.lo, hi: r.hi } : r.kind === 'enum' ? { kind: 'enum', values: [...r.values] } : r.kind === 'prompt' ? { kind: 'prompt', max: MAX_PROMPT } : { kind: r.kind }
  const ops: Record<string, unknown> = {}
  for (const [k, [req, opt]] of Object.entries(OPS)) ops[k] = { required: [...req], optional: [...opt] }
  return { version: 1, max_ops: MAX_OPS, id_pattern: ID.source, insert_stages: [...INSERT_STAGES], ops, fields }
}

export type Op = { op: string } & Record<string, unknown>

export const MAX_PROMPT = 400
/** Anywhere in a prompt (the backend inbox uses the same idea): a path, a file or web address is never accepted as a prompt. */
const PATHLIKE_ANY = /(https?:\/\/|\bfile:|[a-z]:[\\/]|\\\\|(?<![\w.:])\/(?:home|users|volumes|mnt|tmp|var|opt|etc|root|data)\/)/i
const PATHLIKE = /(^[a-z]:[\\/]|^\\\\|^\/(home|users|mnt|tmp|var|etc|root)\/|^file:\/\/|^https?:\/\/)/i

function cleanField(op: string, f: string, v: unknown): unknown {
  const rule = FIELD_RULES[f]
  const bad = (why: string): never => { throw new PlanError('INVALID_OP', `${op}: ${f} ${why}`) }
  switch (rule.kind) {
    case 'id': if (typeof v !== 'string' || !ID.test(v)) bad('must be an id'); return v
    case 'idOrNull': if (v === null) return null; if (typeof v !== 'string' || !ID.test(v)) bad('must be an id or null'); return v
    case 'name': {
      if (typeof v !== 'string') return bad('must be text')
      const s = v.replace(/[\u0000-\u001f]/g, '').trim()
      if (!s || s.length > 60) bad('must be 1 to 60 characters')
      if (PATHLIKE.test(s)) bad('looks like a path or URL, which is not accepted')
      return s
    }
    case 'prompt': {
      if (typeof v !== 'string') return bad('must be text')
      const s = v.replace(/[\u0000-\u001f]/g, ' ').replace(/\s+/g, ' ').trim()
      if (!s || s.length > MAX_PROMPT) bad(`must be 1 to ${MAX_PROMPT} characters`)
      if (PATHLIKE_ANY.test(s)) bad('looks like a path or URL, which is not accepted')
      return s
    }
    case 'bool': if (typeof v !== 'boolean') bad('must be true or false'); return v
    case 'num': if (typeof v !== 'number' || !Number.isFinite(v) || v < rule.lo || v > rule.hi) bad(`must be a number from ${rule.lo} to ${rule.hi}`); return v
    case 'enum': if (typeof v !== 'string' || !rule.values.includes(v)) bad(`must be one of ${rule.values.join(', ')}`); return v
    case 'order': {
      if (!Array.isArray(v) || normalizeInsertOrderOrNull(v) === null) bad(`must list each of ${INSERT_STAGES.join(', ')} once`)
      return v
    }
  }
}

/** The operations of a plan from untrusted JSON: only the whitelisted ops, exactly their fields, every value in range. */
export function validateOps(raw: unknown): Op[] {
  if (!Array.isArray(raw) || raw.length < 1 || raw.length > MAX_OPS) throw new PlanError('INVALID_OP', `a plan has 1 to ${MAX_OPS} operations`)
  return raw.map((r): Op => {
    if (typeof r !== 'object' || r === null || Array.isArray(r) || typeof (r as Op).op !== 'string') throw new PlanError('INVALID_OP', 'each operation is an object with an "op" name')
    const o = r as Op
    if (!Object.hasOwn(OPS, o.op)) throw new PlanError('INVALID_OP', `operation "${o.op}" is not supported (supported: ${OP_NAMES.join(', ')})`)
    const [req, opt] = OPS[o.op]
    const extra = Object.keys(o).filter((k) => k !== 'op' && !req.includes(k) && !opt.includes(k))
    if (extra.length) throw new PlanError('INVALID_OP', `${o.op} does not accept ${extra.join(', ')}`)
    const out: Op = { op: o.op }
    for (const f of req) {
      if (!(f in o)) throw new PlanError('INVALID_OP', `${o.op} needs ${f}`)
      out[f] = cleanField(o.op, f, o[f])
    }
    for (const f of opt) if (f in o && o[f] !== undefined) out[f] = cleanField(o.op, f, o[f])
    return out
  })
}

// ---- applying operations to a project copy ----

function stretch(c: Clip, bpm: number): number {
  return c.warpEnabled && c.originalBpm ? c.originalBpm / (bpm || 120) : 1
}
const isNoteClip = (c: Clip): boolean => c.type === 'midi' || Array.isArray(c.notes)

function clone<T>(v: T): T { return JSON.parse(JSON.stringify(v)) as T }

/** Applies `ops` to `p` (a copy) in place. Throws PlanError for a missing lane / clip or an impossible edit. */
export function applyOps(p: TimelineProject, ops: readonly Op[], deps: AssistantDeps): void {
  const lanes = p.lanes
  const laneOf = (id: unknown): TimelineLane => {
    const l = lanes.find((x) => x.id === id)
    if (!l) throw new PlanError('NOT_FOUND', `lane "${String(id)}" does not exist in this project`)
    return l
  }
  const clipOf = (lid: unknown, cid: unknown): Clip => {
    const c = laneOf(lid).clips.find((x) => x.id === cid)
    if (!c) throw new PlanError('NOT_FOUND', `clip "${String(cid)}" does not exist in lane "${String(lid)}"`)
    return c
  }
  const allIds = (): Set<string> => new Set(lanes.flatMap((l) => l.clips.map((c) => c.id)))
  const freshClip = (id: unknown): void => { if (allIds().has(id as string)) throw new PlanError('CONFLICT', `clip id "${String(id)}" is already used`) }
  const laneIds = (): string[] => lanes.map((l) => l.id)
  let touched = false
  const generating = new Set<string>()
  const pm = (): ProMixState => {
    touched = true
    p.proMix = normalizeProMix(p.proMix, laneIds(), deps.busBase, deps.sanitize)
    return p.proMix
  }
  const lp = (id: unknown): LaneProState => {
    laneOf(id)
    const s = pm()
    return (s.lanes[id as string] ??= defaultLanePro())
  }
  const busOf = (s: ProMixState, id: unknown) => {
    const b = s.buses.find((x) => x.id === id)
    if (!b) throw new PlanError('NOT_FOUND', `bus "${String(id)}" does not exist`)
    return b
  }
  const renorm = (): void => { if (touched) p.proMix = normalizeProMix(p.proMix, laneIds(), deps.busBase, deps.sanitize) }

  for (const o of ops) {
    const num = (k: string): number => o[k] as number
    switch (o.op) {
      case 'rename_lane': laneOf(o.lane_id).name = o.name as string; break
      case 'move_clip': clipOf(o.lane_id, o.clip_id).timelineStart = num('timeline_start'); break
      case 'trim_clip': {
        const c = clipOf(o.lane_id, o.clip_id)
        if (num('trim_end') <= num('trim_start')) throw new PlanError('INVALID_OP', 'trim_end must be greater than trim_start')
        c.trimStart = num('trim_start'); c.trimEnd = num('trim_end')
        break
      }
      case 'set_clip_fades': { const c = clipOf(o.lane_id, o.clip_id); c.fadeInDuration = num('fade_in'); c.fadeOutDuration = num('fade_out'); break }
      case 'set_clip_muted': clipOf(o.lane_id, o.clip_id).muted = o.muted as boolean; break
      case 'remove_clip': {
        const l = laneOf(o.lane_id)
        clipOf(o.lane_id, o.clip_id)
        l.clips = l.clips.filter((c) => c.id !== o.clip_id)
        break
      }
      case 'split_clip': {
        const l = laneOf(o.lane_id), c = clipOf(o.lane_id, o.clip_id)
        if (isNoteClip(c)) throw new PlanError('UNSUPPORTED', 'splitting note clips is not available in the assistant; use the Scissors tool in the editor')
        freshClip(o.new_clip_id)
        const sf = stretch(c, p.bpm), offset = num('at') - c.timelineStart, length = (c.trimEnd - c.trimStart) * sf
        if (!(offset > 0 && offset < length)) throw new PlanError('INVALID_OP', `the split point must be inside the clip (it spans ${length.toFixed(3)} s from its start)`)
        const cut = c.trimStart + offset / sf
        const right: Clip = clone(c)
        right.id = o.new_clip_id as string; right.timelineStart = num('at'); right.trimStart = cut
        c.trimEnd = cut
        if ('fadeOutDuration' in c) c.fadeOutDuration = 0
        if ('fadeInDuration' in right) right.fadeInDuration = 0
        l.clips.splice(l.clips.indexOf(c) + 1, 0, right)
        break
      }
      case 'duplicate_clip': {
        const l = laneOf(o.lane_id), src = clipOf(o.lane_id, o.clip_id)
        freshClip(o.new_clip_id)
        const dup: Clip = clone(src)
        delete dup.linkId
        dup.id = o.new_clip_id as string; dup.timelineStart = num('timeline_start')
        l.clips.splice(l.clips.indexOf(src) + 1, 0, dup)
        break
      }
      case 'set_lane_gain': laneOf(o.lane_id).settings.volume = num('gain'); break
      case 'set_lane_pan': laneOf(o.lane_id).settings.pan = num('pan'); break
      case 'set_lane_muted': laneOf(o.lane_id).settings.muted = o.muted as boolean; break
      case 'set_tempo': p.bpm = num('bpm'); break
      case 'set_loop_region':
        if (num('end') <= num('start')) throw new PlanError('INVALID_OP', 'the loop end must be after its start')
        p.loopRegion = { start: num('start'), end: num('end'), enabled: o.enabled as boolean }
        break
      case 'set_lane_eq': {
        const s = laneOf(o.lane_id).settings
        s.eq = { low: (o.low as number | undefined) ?? s.eq.low, mid: (o.mid as number | undefined) ?? s.eq.mid, high: (o.high as number | undefined) ?? s.eq.high }
        break
      }
      case 'set_lane_comp': { const s = laneOf(o.lane_id).settings; s.comp = { threshold: num('threshold'), ratio: num('ratio') }; break }
      case 'set_lane_reverb': laneOf(o.lane_id).settings.reverb = { mix: num('mix') }; break
      case 'set_lane_effect': {
        const l = laneOf(o.lane_id)
        const fx = o.effect as (typeof EFFECTS)[number]
        const allowed = EFFECT_FIELDS[fx]
        const stray = Object.keys(o).filter((k) => !['op', 'lane_id', 'effect', 'enabled'].includes(k) && !allowed.includes(k))
        if (stray.length) throw new PlanError('INVALID_OP', `${fx} does not take ${stray.join(', ')} (it takes ${allowed.join(', ')})`)
        const cur = { ...(l.settings[fx] as unknown as Record<string, unknown>) }
        cur.enabled = o.enabled as boolean
        for (const k of allowed) {
          if (k in o) cur[k === 'filter_type' ? 'type' : k] = o[k]
        }
        if (o.enabled && !('mix' in o) && 'mix' in cur && cur.mix === 0) cur.mix = DEFAULT_MIX[fx] ?? 0.5
        l.settings = deps.sanitize({ ...l.settings, [fx]: cur }, l.settings)
        break
      }
      case 'add_lane': {
        if (lanes.length >= 32) throw new PlanError('LIMIT', 'at most 32 lanes')
        if (lanes.some((x) => x.id === o.lane_id) || (p.proMix?.buses ?? []).some((b) => b.id === o.lane_id) || o.lane_id === MASTER_ROUTE) throw new PlanError('CONFLICT', `the id "${String(o.lane_id)}" is already used`)
        const kind = o.kind as 'instrument' | 'drums'
        lanes.push({ id: o.lane_id as string, name: o.name as string, clips: [], settings: deps.busBase(), kind, sound: newLaneSound(kind) })
        break
      }
      case 'add_note_clip': {
        const l = laneOf(o.lane_id)
        if (l.kind !== 'instrument' && l.kind !== 'drums') throw new PlanError('UNSUPPORTED', `"${l.name}" is an audio lane: note clips go on an instrument or drum lane`)
        if (l.frozen) throw new PlanError('UNSUPPORTED', `"${l.name}" is frozen: unfreeze it first`)
        freshClip(o.new_clip_id)
        const pattern = o.pattern as (typeof PATTERNS)[number]
        if (isDrumPattern(pattern) !== (l.kind === 'drums')) throw new PlanError('INVALID_OP', `the pattern ${pattern} needs a${isDrumPattern(pattern) ? ' drum' : 'n instrument'} lane`)
        const bpm = p.bpm || 120
        const bars = Math.round(num('bars'))
        const root = Math.round((o.root as number | undefined) ?? (pattern === 'bass' ? 40 : 60))
        const notes = generatePattern(pattern, root, (o.mode as 'major' | 'minor' | undefined) ?? 'major', bars, bpm)
        l.clips.push({ id: o.new_clip_id as string, type: 'midi', sourceLabel: pattern.replace('_', ' '), timelineStart: num('timeline_start'), trimStart: 0,
          trimEnd: bars * 4 * 60 / bpm, warpEnabled: true, originalBpm: bpm, notes, bars })
        break
      }
      case 'generate_clip': {
        // A dry run only: the project does not change here. The audio is made by the GPU queue after Confirm and
        // placed as its own undoable step (generateClip.ts); this checks that the place it will go is still valid.
        const l = laneOf(o.lane_id)
        if (l.kind === 'instrument' || l.kind === 'drums') throw new PlanError('UNSUPPORTED', `"${l.name}" is a note lane: a generated clip goes on an audio lane`)
        if (l.frozen) throw new PlanError('UNSUPPORTED', `"${l.name}" is frozen: unfreeze it first`)
        freshClip(o.new_clip_id)
        if (generating.has(o.new_clip_id as string)) throw new PlanError('CONFLICT', `clip id "${String(o.new_clip_id)}" is already used`)
        if (generating.size >= MAX_GENERATE_PER_PLAN) throw new PlanError('LIMIT', `at most ${MAX_GENERATE_PER_PLAN} generated clip per plan (one GPU job at a time)`)
        generating.add(o.new_clip_id as string)
        break
      }
      case 'set_lane_gate': {
        const g = lp(o.lane_id).gate
        g.enabled = o.enabled as boolean
        for (const [k, f] of [['threshold', 'threshold'], ['ratio', 'ratio'], ['range', 'range'], ['attack', 'attack'], ['hold', 'hold'], ['release', 'release']] as const) if (f in o) g[k] = o[f] as number
        renorm()
        break
      }
      case 'set_lane_sidechain': {
        const s = lp(o.lane_id).sidechain
        s.enabled = o.enabled as boolean
        if ('source_lane_id' in o) {
          if (o.source_lane_id !== null) {
            laneOf(o.source_lane_id)
            if (o.source_lane_id === o.lane_id) throw new PlanError('INVALID_OP', 'a lane cannot be its own sidechain source (leave the source empty to compress on its own signal)')
          }
          s.sourceLaneId = o.source_lane_id as string | null
        }
        for (const k of ['threshold', 'ratio', 'attack', 'release', 'makeup'] as const) if (k in o) s[k] = o[k] as number
        renorm()
        if (s.enabled && o.source_lane_id && p.proMix!.lanes[o.lane_id as string].sidechain.sourceLaneId !== o.source_lane_id) {
          throw new PlanError('INVALID_OP', 'that would make a sidechain loop (the source lane is already keyed by this lane)')
        }
        break
      }
      case 'set_lane_bypass': {
        const l = lp(o.lane_id)
        if (o.bypassed) l.bypass[o.stage as BypassKey] = true
        else delete l.bypass[o.stage as BypassKey]
        break
      }
      case 'set_insert_order': {
        const order = normalizeInsertOrderOrNull(o.order)
        if (!order) throw new PlanError('INVALID_OP', 'the order must list every stage once')
        lp(o.lane_id).insertOrder = order as InsertStage[]
        break
      }
      case 'add_bus': {
        const s = pm()
        if (s.buses.length >= MAX_BUSES) throw new PlanError('LIMIT', `at most ${MAX_BUSES} buses`)
        if (s.buses.some((b) => b.id === o.bus_id) || laneIds().includes(o.bus_id as string) || o.bus_id === MASTER_ROUTE) throw new PlanError('CONFLICT', `the id "${String(o.bus_id)}" is already used`)
        s.buses.push({ id: o.bus_id as string, name: o.name as string, settings: deps.busBase() })
        renorm()
        break
      }
      case 'set_bus_volume': busOf(pm(), o.bus_id).settings.volume = num('gain'); break
      case 'set_bus_muted': busOf(pm(), o.bus_id).settings.muted = o.muted as boolean; break
      case 'set_lane_send': {
        const s = pm(); busOf(s, o.bus_id)
        const l = lp(o.lane_id)
        l.sends = l.sends.filter((x) => x.busId !== o.bus_id)
        if (num('level') > 0) l.sends.push({ busId: o.bus_id as string, level: num('level') })
        break
      }
      case 'set_lane_route': {
        const s = pm()
        if (o.route !== MASTER_ROUTE) busOf(s, o.route)
        lp(o.lane_id).route = o.route as string
        break
      }
      case 'set_master_limiter': {
        const m = pm().master.limiter
        m.enabled = o.enabled as boolean
        if ('ceiling_db' in o) m.ceilingDb = num('ceiling_db')
        if ('release_ms' in o) m.releaseMs = num('release_ms')
        break
      }
      default: throw new PlanError('INVALID_OP', `unknown operation ${o.op}`)
    }
  }
  renorm()
}

// ---- plans ----

export interface PlanLine { op: string; params: Record<string, string | number | boolean> }
export interface Plan {
  id: string
  /** What the project was when the plan was made (its hash): applying needs the project to still be exactly that. */
  revision: string
  ops: Op[]
  lines: PlanLine[]
  /** sha256 of {revision, ops}: the confirmation must carry exactly this. */
  hash: string
  createdAt: number
  expiresAt: number
  state: 'pending' | 'applied' | 'cancelled' | 'undone'
  /** Set on a plan that came from the user's connected Claude client through the backend inbox (assistantInbox.ts). */
  source?: 'claude'
  inboxId?: string
  summary?: string
  /** After applying: the project's hash then, so an undo can tell whether the project moved on. */
  afterRevision?: string
}

function canonical(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(canonical).join(',')}]`
  if (v && typeof v === 'object') {
    const o = v as Record<string, unknown>
    return `{${Object.keys(o).sort().map((k) => `${JSON.stringify(k)}:${canonical(o[k])}`).join(',')}}`
  }
  return JSON.stringify(v)
}
export async function sha256(text: string): Promise<string> {
  const d = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text))
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('')
}
/** The hash of a project as the undo history sees it (the zoom is view state). */
export function projectRevision(p: TimelineProject): Promise<string> {
  const { pxPerSecond: _zoom, ...rest } = p
  return sha256(canonical(rest))
}
export const planHash = (revision: string, ops: readonly Op[]): Promise<string> => sha256(canonical({ revision, ops }))

function describe(o: Op, p: TimelineProject, all: readonly Op[] = []): PlanLine {
  // a lane the plan itself adds is named by its add_lane operation
  const lane = (id: unknown): string => p.lanes.find((l) => l.id === id)?.name || (all.find((x) => x.op === 'add_lane' && x.lane_id === id)?.name as string | undefined) || String(id)
  const clip = (lid: unknown, cid: unknown): string => {
    const c = p.lanes.find((l) => l.id === lid)?.clips.find((x) => x.id === cid)
    return c?.sourceLabel || String(cid)
  }
  const params: PlanLine['params'] = {}
  for (const [k, v] of Object.entries(o)) {
    if (k === 'op') continue
    params[k] = Array.isArray(v) ? v.join(' > ') : v === null ? '' : (v as string | number | boolean)
  }
  if ('lane_id' in o) params.lane = lane(o.lane_id)
  if ('clip_id' in o) params.clip = clip(o.lane_id, o.clip_id)
  if ('source_lane_id' in o) params.source = o.source_lane_id ? lane(o.source_lane_id) : ''
  if (o.op === 'set_lane_route' && o.route !== MASTER_ROUTE) params.routeName = String(o.route)
  if (o.op === 'set_lane_effect') params.detail = Object.entries(o).filter(([k]) => !['op', 'lane_id', 'effect', 'enabled'].includes(k)).map(([k, v]) => `${k} ${String(v)}`).join(', ') || 'default settings'
  return { op: o.op, params }
}

/** A plan made by a dry run on a copy of the project: nothing in the project changes here. */
export async function buildPlan(project: TimelineProject, rawOps: unknown, deps: AssistantDeps): Promise<Plan> {
  const ops = validateOps(rawOps)
  const trial = clone(project)
  applyOps(trial, ops, deps)
  const revision = await projectRevision(project)
  const now = deps.now()
  return {
    id: 'plan_' + deps.newId().replace(/[^A-Za-z0-9]/g, '').slice(0, 16), revision, ops, lines: ops.map((o) => describe(o, project, ops)),
    hash: await planHash(revision, ops), createdAt: now, expiresAt: now + PLAN_TTL_MS, state: 'pending',
  }
}

export class PlanStore {
  private plans = new Map<string, Plan>()
  add(plan: Plan): void {
    while (this.plans.size >= 50) this.plans.delete(this.plans.keys().next().value as string)
    this.plans.set(plan.id, plan)
  }
  get(id: string): Plan | undefined { return this.plans.get(id) }
}

/**
 * Confirms a plan: the stored plan, its pending state, its age, the hash the user confirmed (it must be the plan's own
 * hash, recomputed here from the stored operations) and the project still being the revision it was made on. Returns
 * the new project; the caller commits it as one undo step. Nothing is changed on a refusal.
 */
export async function confirmPlan(store: PlanStore, planId: string, expectedHash: string, project: TimelineProject, deps: AssistantDeps): Promise<{ project: TimelineProject; plan: Plan }> {
  const plan = store.get(planId)
  if (!plan) throw new PlanError('NOT_FOUND', 'this plan is not known (plans are kept in memory only)')
  if (plan.state !== 'pending') throw new PlanError('USED', `this plan was already ${plan.state}`)
  if (deps.now() > plan.expiresAt) throw new PlanError('EXPIRED', 'this plan has expired; ask again')
  if (typeof expectedHash !== 'string' || expectedHash !== plan.hash || expectedHash !== (await planHash(plan.revision, plan.ops))) {
    throw new PlanError('HASH_MISMATCH', 'the confirmation does not match this plan; nothing was applied')
  }
  if ((await projectRevision(project)) !== plan.revision) throw new PlanError('STALE_REVISION', 'the project changed after this plan was made; ask again')
  const next = clone(project)
  applyOps(next, validateOps(plan.ops), deps)
  plan.state = 'applied'
  plan.afterRevision = await projectRevision(next)
  return { project: next, plan }
}

export function cancelPlan(store: PlanStore, planId: string): void {
  const p = store.get(planId)
  if (p && p.state === 'pending') p.state = 'cancelled'
}

/** Whether the editor's undo would take back exactly this plan: it was applied and nothing has changed since. */
export async function canUndoPlan(plan: Plan, project: TimelineProject): Promise<boolean> {
  return plan.state === 'applied' && !!plan.afterRevision && (await projectRevision(project)) === plan.afterRevision
}
