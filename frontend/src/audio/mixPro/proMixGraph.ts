/**
 * The pro mixer on the Web Audio graph. The same `attachProMix` builds the live graph (an AudioContext) and the export
 * render (an OfflineAudioContext), so the exported mix is the live mix: lane dynamics (gate + sidechain compressor,
 * AudioWorklet), user buses with sends and group routing, insert reorder for the fixed effect chain, a user impulse
 * response for every reverb, and the master chain's limiter with a ceiling plus the loudness / true-peak meter.
 *
 * Nothing here runs unless the project asks for it (isProActive) or the meter is open: a plain project keeps exactly
 * the graph it had.
 */
import { LIMITER, applyChannelSettings, buildChannel, defaultChannelSettings, defaultMasterSettings, disconnectChannel, effectTailSeconds, getReverbImpulse } from '../mixerEngine'
import { hardKneeMakeup, stripKnee } from '../dynamicsCurve'
import type { BuiltChannel, ChannelSettings } from '../mixerEngine'
import type { TimelineGraph } from '../timelineEngine'
import { primeDynamics, LIVE_SETTLE_SEC } from '../timelineEngine'
import { DYN_PARAM_DEFS, MASTER_PARAM_DEFS, proWorkletSource } from './proDsp'
import {
  INSERT_STAGES, MASTER_ROUTE, applyBypass, busPathDelayFrames, busesInUse, defaultProMix, dynParamsFor, isProActive, laneNeedsDynamics, normalizeProMix, proExtraTailSeconds,
  proLatencyFrames, sanitizeSettings,
} from './proMix'
import type { InsertStage, ProMixState } from './proMix'

/** A project's state made safe for the graph: lanes that are gone dropped, every value in range, no sidechain loop. */
export function normalizeProState(raw: unknown, laneIds: readonly string[]): ProMixState {
  return normalizeProMix(raw, laneIds, defaultChannelSettings, sanitizeSettings)
}

export interface MasterMeter { m: number; s: number; i: number; tp: number; sp: number; gr: number }
export interface LaneGr { gate: number; comp: number }

const workletLoads = new WeakMap<BaseAudioContext, Promise<void>>()
const workletReady = new WeakSet<BaseAudioContext>()
/** Loads the dynamics / master processors into a context (once per context). */
export function loadProWorklet(ctx: BaseAudioContext): Promise<void> {
  let p = workletLoads.get(ctx)
  if (!p) {
    if (!ctx.audioWorklet) return Promise.reject(new Error('AudioWorklet is not available'))
    const url = URL.createObjectURL(new Blob([proWorkletSource()], { type: 'text/javascript' }))
    p = ctx.audioWorklet.addModule(url).then(() => { workletReady.add(ctx) }).finally(() => URL.revokeObjectURL(url))
    p.catch(() => workletLoads.delete(ctx))
    workletLoads.set(ctx, p)
  }
  return p
}
export const proWorkletLoaded = (ctx: BaseAudioContext): boolean => workletReady.has(ctx)

function setParams(node: AudioWorkletNode, values: Record<string, number>): void {
  for (const [k, v] of Object.entries(values)) {
    const p = node.parameters.get(k)
    if (p && p.value !== v) p.value = v
  }
}

// ---- insert order ----

const appliedOrder = new WeakMap<BuiltChannel, string>()

/**
 * Mute-ramp length around an insert-order rewire. It must outlast the strip's own signal delay (three compressor look-aheads,
 * chorus and delay lines: about 20 ms), or the new order's start-up transient is let through by the gate: measured with an
 * offline render of the live path (qa/evidence/5090/audit/batchU_fx/t6_reorder_offline.mjs, active stages swapped under a
 * 440 Hz tone) the largest second difference was 0.0345 with 8 ms (a click), 0.0009 with 60 ms and 0.0005 with 75 ms
 * (the tone's own curvature is 0.0002). 75 ms each way: a 150 ms dip on a deliberate edit.
 */
export const REORDER_RAMP_SEC = 0.075

export interface InsertOrderOptions {
  /** Rewire at once, no fade (teardown, an idle graph). */
  immediate?: boolean
  /** Runs `fn` after `delaySec` seconds of the context's own time (an offline render: `ctx.suspend`). Default: a timer on a running live context. */
  defer?: (delaySec: number, fn: () => void) => void
  rampSec?: number
}

/** A half-cosine fade, slope 0 at both ends (a linear ramp has kinks at its corners, which are small clicks of their own). */
function fadeCurve(from: number, to: number, points = 64): Float32Array {
  const c = new Float32Array(points)
  for (let i = 0; i < points; i++) c[i] = to + (from - to) * 0.5 * (1 + Math.cos((Math.PI * i) / (points - 1)))
  return c
}

/** The fade gate of a strip that was reordered while audio ran: it sits between the last stage and the strip's tail. */
const reorderGates = new WeakMap<BuiltChannel, GainNode>()
/** The newest order asked for while a fade is under way (one rewire at the bottom of the fade, to the latest request). */
const pendingOrder = new WeakMap<BuiltChannel, readonly InsertStage[]>()

function rewire(ch: BuiltChannel, order: readonly InsertStage[]): void {
  const { head, tail, fxOutput } = ch.chain!
  const end: AudioNode = reorderGates.get(ch) ?? tail
  head.disconnect()
  fxOutput.disconnect()
  for (const s of INSERT_STAGES) for (const o of ch.stageIO[s].outputs) o.disconnect()
  head.connect(ch.stageIO[order[0]].input)
  for (let i = 0; i < order.length; i++) {
    const next = i + 1 < order.length ? ch.stageIO[order[i + 1]].input : end
    for (const o of ch.stageIO[order[i]].outputs) o.connect(next)
  }
  appliedOrder.set(ch, order.join(','))
}

/** Puts a unity gain between the strip's last stage and its tail; transparent (a GainNode of 1 adds no delay), made only when first needed. */
function ensureGate(ch: BuiltChannel): GainNode {
  let gate = reorderGates.get(ch)
  if (gate) return gate
  const { tail } = ch.chain!
  const current = (appliedOrder.get(ch) ?? INSERT_STAGES.join(',')).split(',') as InsertStage[]
  gate = ch.output.context.createGain()
  gate.connect(tail)
  for (const o of ch.stageIO[current[current.length - 1]].outputs) {
    try { o.disconnect(tail) } catch { /* not connected to it */ }
    o.connect(gate)
  }
  reorderGates.set(ch, gate)
  return gate
}

/**
 * Rewires a lane strip's seven fixed stages into `order` (filter, bitcrush, dist, chorus, delay, eq, comp in any
 * sequence). The chain runs head -> stages -> tail; every stage keeps its own nodes and settings. Master has no
 * reorderable chain.
 *
 * While audio runs, the rewire is not made under the signal: the strip fades to silence over `rampSec`, is rewired
 * at the bottom of the fade and fades back in (a hard cut between two different effect orders is a click). A context
 * that is not running (an export render, a paused graph) is rewired at once, so a render is bit-exact as before.
 */
export function applyInsertOrder(ch: BuiltChannel, order: readonly InsertStage[], opts: InsertOrderOptions = {}): boolean {
  if (!ch.chain) return false
  const key = order.join(',')
  if (pendingOrder.has(ch)) { pendingOrder.set(ch, order); return true }
  if ((appliedOrder.get(ch) ?? INSERT_STAGES.join(',')) === key) return false
  const ctx = ch.output.context
  const live = typeof AudioContext !== 'undefined' && ctx instanceof AudioContext && ctx.state === 'running'
  const defer = opts.immediate ? null : opts.defer ?? (live ? (sec: number, fn: () => void) => { setTimeout(fn, sec * 1000 + 3) } : null)
  if (!defer) { rewire(ch, order); return true }
  const ramp = opts.rampSec ?? REORDER_RAMP_SEC
  const gain = ensureGate(ch).gain
  const t = ctx.currentTime
  pendingOrder.set(ch, order)
  gain.cancelScheduledValues(t)
  gain.setValueCurveAtTime(fadeCurve(gain.value, 0), t, ramp)
  defer(ramp, () => {
    const latest = pendingOrder.get(ch) ?? order
    pendingOrder.delete(ch)
    if (latest.join(',') !== (appliedOrder.get(ch) ?? INSERT_STAGES.join(','))) rewire(ch, latest)
    const t2 = ctx.currentTime
    gain.cancelScheduledValues(t2)
    gain.setValueCurveAtTime(fadeCurve(0, 1), t2, ramp)
    gain.setValueAtTime(1, t2 + ramp)
  })
  return true
}

// ---- the master strip's built-in limiter (threshold -2 dB, then a soft clip at -0.9 dB) ----

const legacyCurve = new WeakMap<BuiltChannel, Float32Array | null>()
const legacyState = new WeakMap<BuiltChannel, boolean>()
/** The built-in limiter steps aside (neutral) while the pro limiter is on, so its ceiling is the one that holds; it comes back with it off. */
export function setLegacyLimiter(master: BuiltChannel, on: boolean): void {
  const { limiterComp: c, limiterTrim: t, limiterShaper: s } = master
  if (!c || !t || !s || (legacyState.get(master) ?? true) === on) return
  legacyState.set(master, on)
  if (on) {
    c.threshold.value = LIMITER.threshold; c.knee.value = LIMITER.knee; c.ratio.value = LIMITER.ratio
    t.gain.value = 1 / hardKneeMakeup(LIMITER.threshold, LIMITER.ratio)
    s.curve = (legacyCurve.get(master) ?? null) as never
  } else {
    legacyCurve.set(master, s.curve)
    c.threshold.value = 0; c.knee.value = stripKnee(1); c.ratio.value = 1
    t.gain.value = 1 / hardKneeMakeup(0, 1)
    s.curve = null
  }
}

// ---- impulse response ----

const appliedImpulse = new WeakMap<BuiltChannel, AudioBuffer>()
/** A new impulse for one strip's reverb (a ConvolverNode keeps its buffer, so it is replaced by a fresh one). */
export function setChannelImpulse(ch: BuiltChannel, buf: AudioBuffer): void {
  if (appliedImpulse.get(ch) === buf) return
  appliedImpulse.set(ch, buf)
  ch.reverbImpulse = buf
  const old = ch.convolver
  if (!old) return
  const fresh = ch.reverbSend.context.createConvolver()
  fresh.buffer = buf
  ch.reverbSend.connect(fresh)
  fresh.connect(ch.wetGain)
  try { ch.reverbSend.disconnect(old) } catch { /* gone */ }
  try { old.disconnect() } catch { /* gone */ }
  ch.convolver = fresh
}

// ---- the runtime ----

interface LaneRoute {
  out: GainNode
  /** Delays the direct (non-bus) path by one compressor look-ahead while buses are in use, so it lines up with the bus paths. */
  align: DelayNode | null
  dyn: AudioWorkletNode | null
  sends: Map<string, GainNode>
  keyFrom: BuiltChannel | null
  wired: string
}

export interface ProMixHandle {
  /** Brings the graph in line with the project's state; false while the worklet is not loaded yet (nothing was touched). */
  update(state: ProMixState | undefined | null, laneIds: readonly string[]): boolean
  setImpulse(buf: AudioBuffer | null): void
  resetMeter(): void
  onMeter: ((m: MasterMeter) => void) | null
  onLaneGr: ((laneId: string, gr: LaneGr) => void) | null
  /** The channel of a bus, for level meters. */
  bus(id: string): BuiltChannel | null
  /** Where the final mix leaves the graph (after the master limiter when it is on): a tap for a capture or an analyser. */
  tap(): AudioNode
  dispose(): void
}

export function attachProMix(graph: TimelineGraph, opts: { meter: boolean } = { meter: false }): ProMixHandle {
  const ctx = graph.ctx
  const isLive = typeof AudioContext !== 'undefined' && ctx instanceof AudioContext
  const routes = new Map<BuiltChannel, LaneRoute>()
  const buses = new Map<string, BuiltChannel>()
  let masterNode: AudioWorkletNode | null = null
  let impulse: AudioBuffer | null = null
  let laneIdOf = new Map<BuiltChannel, string>()
  const handle: ProMixHandle = { update, setImpulse, resetMeter, onMeter: null, onLaneGr: null, bus: (id) => buses.get(id) ?? null, tap: () => masterNode ?? graph.master.output, dispose }

  const node = (name: string, inputs: number): AudioWorkletNode =>
    new AudioWorkletNode(ctx, name, { numberOfInputs: inputs, numberOfOutputs: 1, outputChannelCount: [2], channelCount: 2, channelCountMode: 'explicit', channelInterpretation: 'speakers' })

  function teardownLane(ch: BuiltChannel, r: LaneRoute): void {
    try { ch.output.disconnect(graph.master.input) } catch { /* not connected */ }
    if (r.dyn) {
      try { ch.output.disconnect(r.dyn) } catch { /* not connected */ }
      if (r.keyFrom) { try { r.keyFrom.output.disconnect(r.dyn) } catch { /* not connected */ } }
      r.dyn.disconnect()
    }
    for (const b of buses.values()) { try { ch.output.disconnect(b.input) } catch { /* not connected */ } }
    if (r.align) { try { ch.output.disconnect(r.align) } catch { /* not connected */ } r.align.disconnect(); r.align = null }
    r.out.disconnect()
    for (const s of r.sends.values()) s.disconnect()
    r.sends.clear()
    r.keyFrom = null
  }

  function setMaster(state: ProMixState): void {
    const lim = state.master.limiter
    if (lim.enabled || opts.meter) {
      if (!masterNode) {
        masterNode = node('l23-master', 1)
        masterNode.port.onmessage = (e: MessageEvent<MasterMeter>) => handle.onMeter?.(e.data)
        try { graph.master.output.disconnect(ctx.destination) } catch { /* not connected */ }
        graph.master.output.connect(masterNode)
        masterNode.connect(ctx.destination)
      }
      setParams(masterNode, { limiterOn: lim.enabled ? 1 : 0, ceilingDb: lim.ceilingDb, releaseMs: lim.releaseMs, tpDetect: 1 })
    } else if (masterNode) {
      graph.master.output.disconnect(masterNode)
      masterNode.disconnect()
      graph.master.output.connect(ctx.destination)
      masterNode = null
    }
    setLegacyLimiter(graph.master, !lim.enabled && state.master.builtInLimiter)
    graph.master.comp.attack.value = state.master.compAttackMs / 1000
    graph.master.comp.release.value = state.master.compReleaseMs / 1000
  }

  function setBuses(state: ProMixState): void {
    const wanted = new Set(state.buses.map((b) => b.id))
    for (const [id, ch] of buses) {
      if (wanted.has(id)) continue
      for (const [lane, r] of routes) { teardownLane(lane, r); r.wired = '' }
      try { ch.output.disconnect() } catch { /* gone */ }
      disconnectChannel(ch)
      buses.delete(id)
    }
    for (const b of state.buses) {
      let ch = buses.get(b.id)
      if (!ch) {
        ch = buildChannel(ctx, false, impulse ?? getReverbImpulse(ctx.sampleRate))
        ch.output.connect(graph.master.input)
        buses.set(b.id, ch)
        if (isLive) primeDynamics(graph, [ch], ctx.currentTime + LIVE_SETTLE_SEC)
      }
      const s = b.settings
      applyChannelSettings(ch, s, s.muted ? 0 : s.volume)
      if (ch.panner) ch.panner.pan.value = s.pan
    }
  }

  function wireLane(ch: BuiltChannel, id: string, state: ProMixState, byId: Map<string, BuiltChannel>, alignDirect: boolean): void {
    const lp = state.lanes[id]
    let r = routes.get(ch)
    if (!r) {
      r = { out: ctx.createGain(), align: null, dyn: null, sends: new Map(), keyFrom: null, wired: '' }
      routes.set(ch, r)
    }
    const needsDyn = laneNeedsDynamics(lp)
    const keyCh = needsDyn && lp?.sidechain.enabled && lp.sidechain.sourceLaneId ? byId.get(lp.sidechain.sourceLaneId) ?? null : null
    const route = lp && lp.route !== MASTER_ROUTE && buses.has(lp.route) ? lp.route : MASTER_ROUTE
    const sends = (lp?.sends ?? []).filter((s) => buses.has(s.busId))
    const align = alignDirect && route === MASTER_ROUTE
    const sig = JSON.stringify([needsDyn, keyCh ? laneIdOf.get(keyCh) : null, route, sends.map((s) => s.busId), align])
    if (r.wired !== sig) {
      teardownLane(ch, r)
      const dest = route === MASTER_ROUTE ? graph.master.input : buses.get(route)!.input
      if (needsDyn) {
        r.dyn = node('l23-dyn', 2)
        r.dyn.port.onmessage = (e: MessageEvent<LaneGr>) => handle.onLaneGr?.(id, e.data)
        ch.output.connect(r.dyn, 0, 0)
        if (keyCh) { keyCh.output.connect(r.dyn, 0, 1); r.keyFrom = keyCh }
      } else r.dyn = null
      if (align) {
        r.align = ctx.createDelay(0.05)
        r.align.delayTime.value = busPathDelayFrames(ctx.sampleRate) / ctx.sampleRate
        r.align.connect(dest)
      }
      const direct = r.align ?? dest
      if (!needsDyn && !sends.length) {
        ch.output.connect(direct)
      } else {
        ;(r.dyn ?? ch.output).connect(r.out)
        r.out.connect(direct)
        for (const s of sends) {
          const g = ctx.createGain()
          r.out.connect(g)
          g.connect(buses.get(s.busId)!.input)
          r.sends.set(s.busId, g)
        }
      }
      r.wired = sig
    }
    if (r.dyn && lp) setParams(r.dyn, dynParamsFor(lp))
    for (const s of sends) r.sends.get(s.busId)!.gain.value = s.level
    applyInsertOrder(ch, lp?.insertOrder ?? INSERT_STAGES)
  }

  function update(state: ProMixState | undefined | null, laneIds: readonly string[]): boolean {
    const st = state ?? defaultProMix()
    const needsWorklet = isProActive(st) || opts.meter
    if (needsWorklet && !workletReady.has(ctx)) return false
    laneIdOf = new Map(graph.lanes.map((ch, i) => [ch, laneIds[i]]))
    const byId = new Map(graph.lanes.map((ch, i) => [laneIds[i], ch]))
    // lanes that left the graph
    for (const ch of [...routes.keys()]) if (!laneIdOf.has(ch)) { teardownLane(ch, routes.get(ch)!); routes.delete(ch) }
    setBuses(st)
    setMaster(st)
    const alignDirect = busesInUse(st)
    graph.lanes.forEach((ch, i) => wireLane(ch, laneIds[i], st, byId, alignDirect))
    if (impulse) for (const ch of [...graph.lanes, graph.master, ...buses.values()]) setChannelImpulse(ch, impulse)
    return true
  }

  function setImpulse(buf: AudioBuffer | null): void {
    impulse = buf
    const use = buf ?? getReverbImpulse(ctx.sampleRate)
    for (const ch of [...graph.lanes, graph.master, ...buses.values()]) setChannelImpulse(ch, use)
  }

  function resetMeter(): void { masterNode?.port.postMessage({ reset: true }) }

  function dispose(): void {
    setLegacyLimiter(graph.master, true)
    for (const [ch, r] of routes) {
      teardownLane(ch, r)
      ch.output.connect(graph.master.input)
      applyInsertOrder(ch, INSERT_STAGES, { immediate: true })
    }
    routes.clear()
    for (const ch of buses.values()) { try { ch.output.disconnect() } catch { /* gone */ } disconnectChannel(ch) }
    buses.clear()
    if (masterNode) {
      graph.master.output.disconnect(masterNode)
      masterNode.disconnect()
      graph.master.output.connect(ctx.destination)
      masterNode = null
    }
  }
  return handle
}

/** The effective settings of a lane for the graph: its own, with the bypassed stages made neutral. */
export function effectiveLaneSettings(state: ProMixState | undefined | null, laneId: string, settings: ChannelSettings): ChannelSettings {
  return state ? applyBypass(settings, state.lanes[laneId]?.bypass) : settings
}

/** What an offline render needs from the pro mixer: the worklet, the graph attachment, the extra tail and the added delay. */
export interface ProRenderHook {
  prepare(ctx: BaseAudioContext): Promise<void>
  attach(graph: TimelineGraph): void
  tailSec: number
  latencyFrames: number
}

export function makeRenderHook(state: ProMixState | undefined | null, laneIds: readonly string[], impulse: AudioBuffer | null, sampleRate: number): ProRenderHook | null {
  if (!isProActive(state)) return null
  const st = normalizeProState(state, laneIds)
  return {
    prepare: (ctx) => loadProWorklet(ctx),
    attach(graph) {
      const h = attachProMix(graph, { meter: false })
      if (impulse) h.setImpulse(impulse)
      h.update(st, laneIds)
    },
    tailSec: proExtraTailSeconds(st, effectTailSeconds),
    latencyFrames: proLatencyFrames(st, sampleRate),
  }
}

export { DYN_PARAM_DEFS, MASTER_PARAM_DEFS, defaultMasterSettings }
