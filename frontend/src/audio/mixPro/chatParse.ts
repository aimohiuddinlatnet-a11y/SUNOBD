/**
 * Turns a chat message into assistant operations (assistantOps.ts). A fixed grammar, no model: each sentence is
 * matched against the verbs the operations have, lanes and clips are found by name or number in the open project, and
 * anything that cannot be resolved without guessing is reported back instead of planned. A message that is a JSON list
 * of operations is passed on as it is (it still goes through the same whitelist).
 */
import type { TimelineProject, TimelineLane, Clip } from '../timelineTypes'
import { BYPASS_KEYS, INSERT_STAGES } from './proMix.ts'
import type { Op } from './assistantOps.ts'

export interface ChatContext {
  project: TimelineProject
  selectedLaneId: string | null
  selectedClipId: string | null
  newId(): string
}
export interface ChatResult {
  ops: Op[]
  /** Sentences that could not be turned into operations: a key for the message and its values. */
  problems: { key: string; params: Record<string, string | number> }[]
}

const NUM = String.raw`-?\d+(?:[.,]\d+)?`
const toNum = (s: string): number => Number(s.replace(',', '.'))

interface LaneHit { lane: TimelineLane; at: number; len: number }

function lanesIn(text: string, lanes: readonly TimelineLane[]): LaneHit[] {
  const low = text.toLowerCase()
  const hits: LaneHit[] = []
  for (const lane of lanes) {
    const name = lane.name.trim().toLowerCase()
    if (!name) continue
    let from = 0
    for (;;) {
      const at = low.indexOf(name, from)
      if (at < 0) break
      const before = at === 0 ? ' ' : low[at - 1], after = at + name.length >= low.length ? ' ' : low[at + name.length]
      if (!/[\p{L}\p{N}]/u.test(before) && !/[\p{L}\p{N}]/u.test(after)) hits.push({ lane, at, len: name.length })
      from = at + 1
    }
  }
  for (const m of low.matchAll(/\b(?:lane|track)\s+(\d{1,3})\b/g)) {
    const lane = lanes[Number(m[1]) - 1]
    if (lane) hits.push({ lane, at: m.index ?? 0, len: m[0].length })
  }
  hits.sort((a, b) => a.at - b.at || b.len - a.len)
  const out: LaneHit[] = []
  for (const h of hits) if (!out.some((o) => h.at < o.at + o.len && o.at < h.at + h.len)) out.push(h)
  return out
}

type Fail = { key: string; params: Record<string, string | number> }

export function parseChat(raw: string, ctx: ChatContext): ChatResult {
  const text = raw.trim()
  if (!text) return { ops: [], problems: [{ key: 'empty', params: {} }] }
  if (text.startsWith('[') || text.startsWith('{')) {
    try {
      const j = JSON.parse(text) as unknown
      return { ops: (Array.isArray(j) ? j : [j]) as Op[], problems: [] }
    } catch {
      return { ops: [], problems: [{ key: 'badJson', params: {} }] }
    }
  }
  const ops: Op[] = []
  const problems: Fail[] = []
  const sentences = text.split(/[;\n]+|\s+then\s+|\.\s+(?=[A-Za-z])/i).map((s) => s.trim().replace(/[.!]+$/, '')).filter(Boolean)
  for (const s of sentences) {
    const r = sentence(s, ctx)
    if (Array.isArray(r)) ops.push(...r)
    else problems.push(r)
  }
  return { ops, problems }
}

const STAGE_WORDS: Record<string, string> = {
  eq: 'eq', equalizer: 'eq', equaliser: 'eq', compressor: 'comp', compression: 'comp', comp: 'comp', reverb: 'reverb', filter: 'filter', delay: 'delay', echo: 'delay',
  chorus: 'chorus', distortion: 'dist', dist: 'dist', overdrive: 'dist', bitcrusher: 'bitcrush', bitcrush: 'bitcrush',
}
const stageIn = (s: string): string | null => {
  for (const m of s.toLowerCase().matchAll(/[a-z]+/g)) if (STAGE_WORDS[m[0]]) return STAGE_WORDS[m[0]]
  return null
}
const dbFrom = (s: string): number | null => {
  const m = s.match(new RegExp(String.raw`(${NUM})\s*db\b`, 'i'))
  return m ? toNum(m[1]) : null
}
const dbToGain = (d: number): number => Math.pow(10, d / 20)
const round = (x: number, d = 4): number => Math.round(x * 10 ** d) / 10 ** d

/** Seconds from "2 s", "1.5 seconds", "250 ms", "bar 3" (bar n starts at (n-1) bars), "2 bars". */
function secondsFrom(s: string, bpm: number): number | null {
  const bar = 4 * 60 / (bpm || 120)
  let m = s.match(new RegExp(String.raw`bar\s+(\d+)\b`, 'i'))
  if (m) return (Number(m[1]) - 1) * bar
  m = s.match(new RegExp(String.raw`(${NUM})\s*bars?\b`, 'i'))
  if (m) return toNum(m[1]) * bar
  m = s.match(new RegExp(String.raw`(${NUM})\s*ms\b`, 'i'))
  if (m) return toNum(m[1]) / 1000
  m = s.match(new RegExp(String.raw`(${NUM})\s*(?:s|sec|secs|seconds?)\b`, 'i'))
  return m ? toNum(m[1]) : null
}

function sentence(s: string, ctx: ChatContext): Op[] | Fail {
  const p = ctx.project
  const low = s.toLowerCase()
  const hits = lanesIn(s, p.lanes)
  const lane0: TimelineLane | null = hits[0]?.lane ?? (ctx.selectedLaneId ? p.lanes.find((l) => l.id === ctx.selectedLaneId) ?? null : null)
  const need = (what: string): Fail => ({ key: 'which', params: { what } })
  const needLane = (): Fail => need('lane')

  /** The clip a sentence means: "clip 2 on <lane>", "first/last clip on <lane>", or the selected clip. */
  const clipRef = (): { lane: TimelineLane; clip: Clip } | Fail => {
    const sel = ctx.selectedClipId ? p.lanes.flatMap((l) => l.clips.map((c) => ({ lane: l, clip: c }))).find((x) => x.clip.id === ctx.selectedClipId) : undefined
    const lane = hits[0]?.lane ?? sel?.lane ?? (ctx.selectedLaneId ? p.lanes.find((l) => l.id === ctx.selectedLaneId) ?? null : null)
    if (!lane) return need('clip')
    const n = low.match(/\bclip\s+(\d{1,3})\b/)
    const sorted = [...lane.clips].sort((a, b) => a.timelineStart - b.timelineStart)
    if (n) {
      const c = sorted[Number(n[1]) - 1]
      return c ? { lane, clip: c } : { key: 'noClip', params: { n: Number(n[1]), lane: lane.name } }
    }
    if (/\bfirst clip\b/.test(low)) return sorted[0] ? { lane, clip: sorted[0] } : { key: 'noClips', params: { lane: lane.name } }
    if (/\blast clip\b/.test(low)) return sorted.length ? { lane, clip: sorted[sorted.length - 1] } : { key: 'noClips', params: { lane: lane.name } }
    if (sel && sel.lane === lane) return sel
    if (lane.clips.length === 1) return { lane, clip: lane.clips[0] }
    return need('clip')
  }
  const isFail = (x: unknown): x is Fail => !!x && typeof x === 'object' && 'key' in x

  // ---- note lanes and note clips (DAW-027 / STU-035): "add a drum lane called Beat", "add chords on Keys for 4 bars in A minor" ----
  const laneWord = /\b(lane|track)\b/.test(low)
  if (/\b(add|create|new)\b/.test(low) && laneWord && !/\b(mute|volume|gain|louder|quieter|reverb|send)\b/.test(low) && /\b(drums?|instrument|keys|synth|piano|bass)\b/.test(low) && !/\b(chords?|arpeggio|beat|bassline|bass line)\b/.test(low)) {
    const drums = /\bdrums?\b/.test(low)
    const nm = s.match(/(?:called|named)\s+["']?([^"']+?)["']?\s*$/i)?.[1]?.trim() ?? (drums ? 'Drums' : 'Instrument')
    return [{ op: 'add_lane', lane_id: 'l' + ctx.newId(), name: nm.slice(0, 60), kind: drums ? 'drums' : 'instrument' }]
  }
  const pat = /\bchord(?:s| progression)?\b/.test(low) ? 'chords' : /\barpeggio\b/.test(low) ? 'arpeggio' : /\bbass\s?line\b/.test(low) ? 'bass'
    : /\b(four on the floor|four-on-the-floor)\b/.test(low) ? 'drums_four' : /\b(drum beat|drum pattern|beat|drums)\b/.test(low) ? 'drums_basic' : null
  if (pat && /\b(add|create|write|generate|make|put)\b/.test(low) && !/\b(volume|gain|reverb|eq|pan|mute)\b/.test(low)) {
    const drums = pat.startsWith('drums_')
    const noteLane = (l: TimelineLane | null | undefined): l is TimelineLane => !!l && l.kind === (drums ? 'drums' : 'instrument') && !l.frozen
    const found = hits.map((h) => h.lane).find(noteLane) ?? (noteLane(lane0) ? lane0 : null) ?? p.lanes.find(noteLane) ?? null
    const out: Op[] = []
    let laneId = found?.id ?? ''
    if (!found) {
      laneId = 'l' + ctx.newId()
      out.push({ op: 'add_lane', lane_id: laneId, name: drums ? 'Drums' : pat === 'bass' ? 'Bass' : 'Keys', kind: drums ? 'drums' : 'instrument' })
    }
    const bars = Math.min(32, Math.max(1, Math.round(Number(low.match(/\b(\d{1,2})\s*bars?\b/)?.[1] ?? 4))))
    const at = low.match(/\bat\s+bar\s+(\d{1,3})\b/) ? (Number(low.match(/\bat\s+bar\s+(\d{1,3})\b/)![1]) - 1) * 4 * 60 / (p.bpm || 120) : secondsFrom(low.replace(/\b\d+\s*bars?\b/, ''), p.bpm) ?? 0
    const keyM = s.match(/\bin\s+([A-Ga-g])\s*(#|sharp|b|flat)?\s*(major|minor|min|maj)?\b/)
    const op: Op = { op: 'add_note_clip', lane_id: laneId, new_clip_id: 'c' + ctx.newId(), timeline_start: round(Math.max(0, at)), bars, pattern: pat }
    if (keyM && !drums) {
      const semis: Record<string, number> = { c: 0, d: 2, e: 4, f: 5, g: 7, a: 9, b: 11 }
      const acc = keyM[2] ? (/^(#|sharp)/i.test(keyM[2]) ? 1 : -1) : 0
      op.root = (pat === 'bass' ? 36 : 60) + semis[keyM[1].toLowerCase()] + acc
      op.mode = /^min/i.test(keyM[3] ?? '') ? 'minor' : 'major'
    }
    return [...out, op]
  }
  if (/\brepeat\b/.test(low) && /\bclip\b/.test(low)) {
    const c = clipRef()
    if (isFail(c)) return c
    const n = Math.min(16, Math.max(1, Math.round(Number(low.match(/\b(\d{1,2})\s*(?:times|x|more times)\b/)?.[1] ?? 1))))
    const dur = (c.clip.trimEnd - c.clip.trimStart) * (c.clip.warpEnabled && c.clip.originalBpm ? c.clip.originalBpm / (p.bpm || 120) : 1)
    const outs: Op[] = []
    for (let i = 1; i <= n; i++) outs.push({ op: 'duplicate_clip', lane_id: c.lane.id, clip_id: c.clip.id, timeline_start: round(c.clip.timelineStart + i * dur), new_clip_id: 'c' + ctx.newId() })
    return outs
  }

  // ---- mixer ----
  if (/\blimiter\b|\bceiling\b/.test(low)) {
    const off = /\b(off|disable|turn off|bypass)\b/.test(low)
    const c = dbFrom(s)
    const op: Op = { op: 'set_master_limiter', enabled: !off }
    if (c !== null && c <= 0) op.ceiling_db = c
    return [op]
  }
  if (/\bbus\b/.test(low) && /\b(add|create|new|make)\b/.test(low)) {
    const nm = s.match(/(?:called|named)\s+["']?([^"']+?)["']?\s*$/i)?.[1] ?? s.match(/\bbus\s+["']?([A-Za-z0-9 _-]{1,40})["']?\s*$/i)?.[1] ?? 'Bus'
    const used = new Set<string>([...p.lanes.map((l) => l.id), ...(p.proMix?.buses.map((b) => b.id) ?? [])])
    let id = 'bus1'
    for (let i = 1; used.has(id); i++) id = `bus${i + 1}`
    return [{ op: 'add_bus', bus_id: id, name: nm.trim() }]
  }
  const busNamed = (): string | null => {
    for (const b of p.proMix?.buses ?? []) if (low.includes(b.name.toLowerCase()) || new RegExp(`\\b${b.id}\\b`).test(low)) return b.id
    return null
  }
  if (/\bsend\b/.test(low) && busNamed()) {
    if (!lane0) return needLane()
    const pct = low.match(new RegExp(String.raw`(${NUM})\s*%`))
    const lv = pct ? toNum(pct[1]) / 100 : (() => { const d = dbFrom(s); return d !== null ? dbToGain(d) : /\boff|remove\b/.test(low) ? 0 : 0.5 })()
    return [{ op: 'set_lane_send', lane_id: lane0.id, bus_id: busNamed()!, level: round(Math.min(2, Math.max(0, lv))) }]
  }
  if (/\b(route|group)\b/.test(low) && (busNamed() || /\bmaster\b/.test(low))) {
    if (!lane0) return needLane()
    return [{ op: 'set_lane_route', lane_id: lane0.id, route: busNamed() ?? 'master' }]
  }
  if (/\b(sidechain|side-chain|duck)\w*\b/.test(low)) {
    if (!lane0) return needLane()
    const off = /\b(off|disable|remove|stop)\b/.test(low)
    const op: Op = { op: 'set_lane_sidechain', lane_id: lane0.id, enabled: !off }
    const src = hits.find((h) => h.lane.id !== lane0.id)
    if (!off) {
      if (!src) return { key: 'needSource', params: { lane: lane0.name } }
      op.source_lane_id = src.lane.id
    }
    const th = low.match(new RegExp(String.raw`(?:threshold|at)\s*(${NUM})\s*(?:db)?`))
    if (th && toNum(th[1]) <= 0) op.threshold = toNum(th[1])
    const rt = low.match(new RegExp(String.raw`ratio\s*(?:of|to)?\s*(${NUM})`))
    if (rt) op.ratio = toNum(rt[1])
    return [op]
  }
  if (/\bgate\b/.test(low) || /\bnoise\s+gate\b/.test(low)) {
    if (!lane0) return needLane()
    const off = /\b(off|disable|remove|stop)\b/.test(low)
    const op: Op = { op: 'set_lane_gate', lane_id: lane0.id, enabled: !off }
    const th = dbFrom(s)
    if (th !== null && th <= 0) op.threshold = th
    return [op]
  }
  if (/\bbypass\b/.test(low) || /\bun-?bypass\b/.test(low)) {
    const st = stageIn(s)
    if (!st) return need('effect')
    if (!lane0) return needLane()
    return [{ op: 'set_lane_bypass', lane_id: lane0.id, stage: st, bypassed: !/\bun-?bypass|enable|restore\b/.test(low) }]
  }
  if (/\b(first|last|before|after)\b/.test(low) && /\b(move|put|place)\b/.test(low) && stageIn(s) && !/\bclip\b/.test(low)) {
    if (!lane0) return needLane()
    const words = [...low.matchAll(/[a-z]+/g)].map((m) => STAGE_WORDS[m[0]]).filter(Boolean)
    const moving = words[0]
    if (!moving || moving === 'reverb') return { key: 'orderStages', params: {} }
    const cur = p.proMix?.lanes[lane0.id]?.insertOrder ?? [...INSERT_STAGES]
    const rest = cur.filter((x) => x !== moving)
    let order: string[]
    if (/\bfirst\b/.test(low)) order = [moving, ...rest]
    else if (/\blast\b/.test(low)) order = [...rest, moving]
    else {
      const other = words[1]
      if (!other || other === 'reverb' || other === moving) return { key: 'orderStages', params: {} }
      const i = rest.indexOf(other as never)
      order = [...rest.slice(0, /\bafter\b/.test(low) ? i + 1 : i), moving, ...rest.slice(/\bafter\b/.test(low) ? i + 1 : i)]
    }
    return [{ op: 'set_insert_order', lane_id: lane0.id, order }]
  }
  if (/\breverb\b/.test(low) && !/\bbypass\b/.test(low)) {
    if (!lane0) return needLane()
    const pct = low.match(new RegExp(String.raw`(${NUM})\s*%`))
    const v = pct ? toNum(pct[1]) / 100 : /\b(off|remove|none)\b/.test(low) ? 0 : null
    if (v === null) return { key: 'needAmount', params: { what: 'reverb' } }
    return [{ op: 'set_lane_reverb', lane_id: lane0.id, mix: round(Math.min(1, Math.max(0, v))) }]
  }
  if (/\b(eq|equali[sz]e?r?)\b/.test(low)) {
    if (!lane0) return needLane()
    const op: Op = { op: 'set_lane_eq', lane_id: lane0.id }
    let any = false
    for (const band of ['low', 'mid', 'high'] as const) {
      const m = low.match(new RegExp(String.raw`\b${band}(?:s)?\s*(?:to|by|at)?\s*(${NUM})`))
      if (m) { op[band] = toNum(m[1]); any = true }
    }
    if (/\b(flat|reset)\b/.test(low)) { op.low = 0; op.mid = 0; op.high = 0; any = true }
    return any ? [op] : { key: 'needAmount', params: { what: 'eq' } }
  }
  if (/\b(compress\w*)\b/.test(low) && !/\bsidechain\b/.test(low)) {
    if (!lane0) return needLane()
    const th = low.match(new RegExp(String.raw`threshold\s*(?:to|at)?\s*(${NUM})`))
    const rt = low.match(new RegExp(String.raw`ratio\s*(?:of|to)?\s*(${NUM})`))
    if (!th || !rt) return { key: 'needAmount', params: { what: 'compressor' } }
    return [{ op: 'set_lane_comp', lane_id: lane0.id, threshold: toNum(th[1]), ratio: toNum(rt[1]) }]
  }

  // ---- bounded effect design (DAW-026 / STU-034): named recipes and single effects with typed parameters, each a set_lane_effect ----
  const fxRecipe = ((): Op[] | null | Fail => {
    const wantsFx = /\b(telephone|lo-?fi|slap(?:back)?|wide chorus|chorus|delay|echo|distort\w*|overdrive|bit-?crush\w*|low-?pass|high-?pass|filter)\b/.test(low)
    if (!wantsFx) return null
    if (!lane0) return needLane()
    const lid = lane0.id
    const off = /\b(off|disable|remove|turn off)\b/.test(low)
    const fx = (effect: string, enabled: boolean, extra: Record<string, number | string> = {}): Op => ({ op: 'set_lane_effect', lane_id: lid, effect, enabled, ...extra })
    const pct = (re: RegExp): number | null => { const m = low.match(re); return m ? toNum(m[1]) / 100 : null }
    const hz = low.match(new RegExp(String.raw`(${NUM})\s*(k)?hz\b`))
    const freq = hz ? Math.round(toNum(hz[1]) * (hz[2] ? 1000 : 1)) : null
    if (/\btelephone\b/.test(low)) return [fx('filter', true, { filter_type: 'lowpass', frequency: 3000, resonance: 1.5 }), fx('distortion', true, { amount: 0.25, mix: 0.35 })]
    if (/\blo-?fi\b/.test(low)) return [fx('bitcrusher', true, { bits: 8, mix: 0.6 }), fx('filter', true, { filter_type: 'lowpass', frequency: 6000, resonance: 1 })]
    if (/\bslap/.test(low)) return [fx('delay', true, { time: 0.12, feedback: 0.15, mix: 0.3 })]
    if (/\b(low-?pass|high-?pass)\b/.test(low) || (/\bfilter\b/.test(low) && freq !== null)) {
      if (off) return [fx('filter', false)]
      if (freq === null) return { key: 'needAmount', params: { what: 'filter frequency' } }
      return [fx('filter', true, { filter_type: /high-?pass/.test(low) ? 'highpass' : 'lowpass', frequency: Math.min(20000, Math.max(20, freq)) })]
    }
    if (/\b(delay|echo)\b/.test(low)) {
      if (off) return [fx('delay', false)]
      const ms = low.match(new RegExp(String.raw`(${NUM})\s*ms\b`))
      const extra: Record<string, number> = { time: ms ? Math.min(1.5, Math.max(0.01, toNum(ms[1]) / 1000)) : 0.3 }
      const fb = pct(new RegExp(String.raw`feedback\s*(?:of|at|to)?\s*(${NUM})\s*%`)), mx = pct(new RegExp(String.raw`mix\s*(?:of|at|to)?\s*(${NUM})\s*%`))
      if (fb !== null) extra.feedback = Math.min(0.9, fb)
      if (mx !== null) extra.mix = Math.min(1, mx)
      return [fx('delay', true, extra)]
    }
    if (/\bchorus\b/.test(low)) return off ? [fx('chorus', false)] : [fx('chorus', true, { rate: 0.8, depth: 0.004, mix: pct(new RegExp(String.raw`(${NUM})\s*%`)) ?? 0.5 })]
    if (/\bbit-?crush\w*\b/.test(low)) {
      if (off) return [fx('bitcrusher', false)]
      const b = low.match(new RegExp(String.raw`(${NUM})\s*-?\s*bits?\b`))
      return [fx('bitcrusher', true, { bits: b ? Math.min(16, Math.max(1, Math.round(toNum(b[1])))) : 8 })]
    }
    if (/\b(distort\w*|overdrive)\b/.test(low)) {
      if (off) return [fx('distortion', false)]
      return [fx('distortion', true, { amount: pct(new RegExp(String.raw`(${NUM})\s*%`)) ?? 0.5 })]
    }
    return null
  })()
  if (fxRecipe) return fxRecipe

  // ---- timeline ----
  if (/\b(unmute|mute)\b/.test(low) && !/\bclip\b/.test(low)) {
    if (!lane0) return needLane()
    return [{ op: 'set_lane_muted', lane_id: lane0.id, muted: !/\bunmute\b/.test(low) }]
  }
  if (/\b(unmute|mute)\b/.test(low)) {
    const c = clipRef()
    if (isFail(c)) return c
    return [{ op: 'set_clip_muted', lane_id: c.lane.id, clip_id: c.clip.id, muted: !/\bunmute\b/.test(low) }]
  }
  if (/\b(tempo|bpm)\b/.test(low)) {
    const m = low.match(new RegExp(String.raw`(${NUM})\s*bpm`)) ?? low.match(new RegExp(String.raw`tempo\s*(?:to|at|of)?\s*(${NUM})`))
    return m ? [{ op: 'set_tempo', bpm: toNum(m[1]) }] : { key: 'needAmount', params: { what: 'tempo' } }
  }
  if (/\bloop\b/.test(low)) {
    const off = /\b(off|disable|stop)\b/.test(low)
    const cur = p.loopRegion
    if (off) return cur ? [{ op: 'set_loop_region', enabled: false, start: cur.start, end: cur.end }] : { key: 'noLoop', params: {} }
    const m = s.match(/from\s+(.+?)\s+to\s+(.+)$/i) ?? s.match(/between\s+(.+?)\s+and\s+(.+)$/i)
    if (!m) return { key: 'needAmount', params: { what: 'loop' } }
    const unit = (x: string, other: string): string => (/[a-z]/i.test(x) ? x : x + (/\bbars?\b/i.test(other) ? ' bars' : /\bms\b/i.test(other) ? ' ms' : ' s'))
    const a = secondsFrom(unit(m[1], m[2]), p.bpm), b = secondsFrom(unit(m[2], m[1]), p.bpm)
    return a !== null && b !== null ? [{ op: 'set_loop_region', enabled: true, start: round(a), end: round(b) }] : { key: 'needAmount', params: { what: 'loop' } }
  }
  if (/\bpan\b/.test(low)) {
    if (!lane0) return needLane()
    const pct = low.match(new RegExp(String.raw`(${NUM})\s*%`))
    let v: number | null = null
    if (/\b(centre|center|middle)\b/.test(low)) v = 0
    else if (/\bleft\b/.test(low)) v = -(pct ? toNum(pct[1]) / 100 : 1)
    else if (/\bright\b/.test(low)) v = pct ? toNum(pct[1]) / 100 : 1
    else { const n = low.match(new RegExp(String.raw`to\s*(${NUM})`)); if (n) v = toNum(n[1]) }
    return v === null ? { key: 'needAmount', params: { what: 'pan' } } : [{ op: 'set_lane_pan', lane_id: lane0.id, pan: round(Math.max(-1, Math.min(1, v))) }]
  }
  if (/\b(volume|gain|level|louder|quieter|softer)\b/.test(low) || /\b(turn|bring)\b.*\b(up|down)\b/.test(low)) {
    if (!lane0) return needLane()
    const cur = lane0.settings.volume
    const pct = low.match(new RegExp(String.raw`(${NUM})\s*%`))
    const d = dbFrom(s)
    const rel = /\b(by|up|down|louder|quieter|softer|raise|lower|increase|decrease|reduce)\b/.test(low) && !/\bto\b/.test(low)
    let g: number | null = null
    if (pct) g = toNum(pct[1]) / 100
    else if (d !== null) {
      const sign = /\b(down|quieter|softer|lower|decrease|reduce)\b/.test(low) && d > 0 ? -1 : 1
      g = rel ? cur * dbToGain(sign * d) : dbToGain(d)
    } else { const n = low.match(new RegExp(String.raw`to\s*(${NUM})\b`)); if (n) g = toNum(n[1]) }
    return g === null ? { key: 'needAmount', params: { what: 'gain' } } : [{ op: 'set_lane_gain', lane_id: lane0.id, gain: round(Math.max(0, Math.min(2, g))) }]
  }
  if (/\bfade\b/.test(low)) {
    const c = clipRef()
    if (isFail(c)) return c
    const sec = secondsFrom(s, p.bpm)
    if (sec === null) return { key: 'needAmount', params: { what: 'fade' } }
    const both = !/\bfade[- ]?(in|out)\b/.test(low)
    const wantIn = both || /\bfade[- ]?in\b/.test(low), wantOut = both || /\bfade[- ]?out\b/.test(low)
    return [{ op: 'set_clip_fades', lane_id: c.lane.id, clip_id: c.clip.id, fade_in: wantIn ? sec : c.clip.fadeInDuration ?? 0, fade_out: wantOut ? sec : c.clip.fadeOutDuration ?? 0 }]
  }
  if (/\bsplit\b|\bcut\b/.test(low)) {
    const c = clipRef()
    if (isFail(c)) return c
    const at = secondsFrom(s.replace(/\bclip\s+\d+\b/i, ''), p.bpm)
    return at === null ? { key: 'needAmount', params: { what: 'split' } } : [{ op: 'split_clip', lane_id: c.lane.id, clip_id: c.clip.id, at, new_clip_id: ctx.newId() }]
  }
  if (/\b(duplicate|copy|clone)\b/.test(low)) {
    const c = clipRef()
    if (isFail(c)) return c
    const dur = (c.clip.trimEnd - c.clip.trimStart) * (c.clip.warpEnabled && c.clip.originalBpm ? c.clip.originalBpm / (p.bpm || 120) : 1)
    const at = secondsFrom(s.replace(/\bclip\s+\d+\b/i, ''), p.bpm) ?? c.clip.timelineStart + dur
    return [{ op: 'duplicate_clip', lane_id: c.lane.id, clip_id: c.clip.id, timeline_start: round(at), new_clip_id: ctx.newId() }]
  }
  if (/\bmove\b/.test(low)) {
    const c = clipRef()
    if (isFail(c)) return c
    const at = secondsFrom(s.replace(/\bclip\s+\d+\b/i, ''), p.bpm)
    return at === null ? { key: 'needAmount', params: { what: 'move' } } : [{ op: 'move_clip', lane_id: c.lane.id, clip_id: c.clip.id, timeline_start: round(at) }]
  }
  if (/\btrim\b/.test(low)) {
    const c = clipRef()
    if (isFail(c)) return c
    const m = s.match(/from\s+(.+?)\s+to\s+(.+)$/i)
    if (!m) return { key: 'needAmount', params: { what: 'trim' } }
    const a = secondsFrom(/[a-z]/i.test(m[1]) ? m[1] : m[1] + ' s', p.bpm), b = secondsFrom(/[a-z]/i.test(m[2]) ? m[2] : m[2] + ' s', p.bpm)
    return a !== null && b !== null ? [{ op: 'trim_clip', lane_id: c.lane.id, clip_id: c.clip.id, trim_start: a, trim_end: b }] : { key: 'needAmount', params: { what: 'trim' } }
  }
  if (/\b(remove|delete)\b/.test(low) && /\bclip\b/.test(low)) {
    const c = clipRef()
    if (isFail(c)) return c
    return [{ op: 'remove_clip', lane_id: c.lane.id, clip_id: c.clip.id }]
  }
  if (/\brename\b/.test(low)) {
    if (!lane0) return needLane()
    const nm = s.match(/(?:to|as)\s+["']?(.+?)["']?\s*$/i)?.[1]
    return nm ? [{ op: 'rename_lane', lane_id: lane0.id, name: nm }] : { key: 'needAmount', params: { what: 'name' } }
  }
  void BYPASS_KEYS
  return { key: 'unknown', params: { text: s.slice(0, 80) } }
}
