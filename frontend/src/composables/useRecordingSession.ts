/**
 * Recording a take into a lane (STU-014/016, DAW-008): count-in of 1, 2 or 4 bars (or none), a pre-roll before the
 * punch-in point, latency compensation from the calibration, and loop recording that keeps one take per pass in the
 * lane's take set (the lane's clips are then the comp, audio/takes.ts).
 *
 * The transport (EditorPage's own play/stop and its audio clock) comes in through `RecTransport`; saving (the local
 * library upload) and the project through `RecDeps`, so this is tested in Node with fakes. The audio is only ever
 * written to the project's own backend on this machine.
 */
import { ref } from 'vue'
import type { useAudioInput } from './useAudioInput.ts'
import { clampCountIn, clampPreRoll, loopTakes, peakOf, pcmToWav, takeFrames } from '../audio/recordingMath.ts'
import type { CountInBars } from '../audio/recordingMath.ts'
import { addTake, compClips } from '../audio/takes.ts'
import type { Take } from '../audio/takes.ts'
import type { Clip, TimelineLane, TimelineProject } from '../audio/timelineTypes.ts'

export interface RecTransport {
  ctx(): AudioContext
  /** The count-in clicks from context time `at`; returns when the last bar ends. */
  countIn(bars: number, bpm: number, at: number): number
  /** Plays from `fromSec`, not audible before `notBefore`; resolves the context time `fromSec` is heard, null if superseded. */
  start(fromSec: number, notBefore: number): Promise<number | null>
  stop(): void
  playheadSec(): number
  /** How much later than the audio clock the project's own sound is heard (the strips' dynamics look-ahead), seconds. */
  chainLatencySec?(): number
}

export interface RecStore {
  project: TimelineProject
  selectedLaneId: string | null
  addClip(laneId: string, clip: Clip): void
  insertLanes(specs: { name: string; clips: Clip[] }[]): string[]
  snapshot(): void
}

export interface RecDeps {
  input: ReturnType<typeof useAudioInput>
  transport: RecTransport
  store: RecStore
  /** Saves the take's WAV in the local library; resolves its url. */
  save(file: File, title: string): Promise<{ url: string; title: string }>
  /** The decoded audio of the saved take, for the editor's buffer map. */
  register(url: string, buffer: AudioBuffer): void
  /** Names the take ("Recording 3"). */
  name?(n: number): string
  /** Time source in ms for the session's own waits (tests). */
  now?(): number
}

export type RecState = 'idle' | 'countin' | 'recording' | 'saving'

export interface RecResult {
  /** One entry per clip/take saved. */
  takes: { url: string; timelineStart: number; durationSec: number; peak: number; samples: number }[]
  laneId: string
  latencySec: number
  loop: boolean
}

export function useRecordingSession(deps: RecDeps) {
  const state = ref<RecState>('idle')
  const countInBars = ref<CountInBars>(1)
  const preRollSec = ref(0)
  const loopRecord = ref(false)
  const message = ref('')
  const warning = ref('')
  const result = ref<RecResult | null>(null)

  let punchCtx = 0
  let fromSec = 0
  let loopSpan: { start: number; end: number } | null = null
  let targetLane: string | null = null
  let takeCounter = 0
  /** Bumped by start() and cancel(): an older call's late answer does nothing. */
  let gen = 0

  /** The delay of what is heard and then played back into the input: the calibrated roundtrip or the browser's report. */
  function latencySec(): number {
    // the calibration's clicks go straight to the output; the project's sound passes the strips first
    const chain = Math.max(0, deps.transport.chainLatencySec?.() ?? 0)
    const cal = deps.input.latencyMs.value
    if (cal != null) return cal / 1000 + chain
    const ctx = deps.transport.ctx()
    const est = (ctx.outputLatency || 0) + (ctx.baseLatency || 0)
    return (Number.isFinite(est) ? Math.max(0, Math.min(0.5, est)) : 0) + chain
  }

  function pickLane(): TimelineLane | null {
    const wanted = deps.input.armedLaneId.value
    const lane = wanted ? deps.store.project.lanes.find((l) => l.id === wanted) : undefined
    return lane && (lane.kind === undefined || lane.kind === 'audio') && !lane.frozen ? lane : null
  }

  /** Starts recording: count-in, then playback from the playhead (minus the pre-roll) with the capture running. */
  async function start(): Promise<boolean> {
    if (state.value !== 'idle') return false
    const input = deps.input
    if (!input.active.value) { message.value = 'The input is not open.'; return false }
    if (!input.armed.value) { message.value = 'Arm a track first.'; return false }
    const my = ++gen
    message.value = ''
    warning.value = ''
    result.value = null
    const ctx = deps.transport.ctx()
    await ctx.resume()
    if (my !== gen) return false
    const project = deps.store.project
    const bpm = project.bpm || 120
    fromSec = Math.max(0, deps.transport.playheadSec())
    const lr = project.loopRegion
    loopSpan = loopRecord.value && lr?.enabled && lr.end > lr.start ? { start: lr.start, end: lr.end } : null
    if (loopSpan && (fromSec < loopSpan.start || fromSec >= loopSpan.end)) fromSec = loopSpan.start
    targetLane = pickLane()?.id ?? null
    const pre = loopSpan ? 0 : clampPreRoll(preRollSec.value)
    const playFrom = Math.max(0, fromSec - pre)
    const bars = clampCountIn(countInBars.value)
    const t0 = ctx.currentTime + 0.1
    state.value = bars > 0 ? 'countin' : 'recording'
    const countEnd = bars > 0 ? deps.transport.countIn(bars, bpm, t0) : 0
    input.beginCapture()
    const audibleAt = await deps.transport.start(playFrom, countEnd)
    if (my !== gen || audibleAt == null) { input.endCapture(); state.value = 'idle'; return false }
    punchCtx = audibleAt + (fromSec - playFrom)
    state.value = 'recording'
    return true
  }

  /** Stops, cuts the take(s) out of the capture and puts them in the lane. */
  async function stop(): Promise<RecResult | null> {
    if (state.value === 'idle' || state.value === 'saving') return null
    const my = ++gen
    const ctx = deps.transport.ctx()
    const wasCountIn = state.value === 'countin' || ctx.currentTime <= punchCtx
    const stopCtx = ctx.currentTime
    deps.transport.stop()
    if (wasCountIn) { deps.input.endCapture(); state.value = 'idle'; message.value = 'Stopped before the recording began.'; return null }
    state.value = 'saving'
    const lat = latencySec()
    const sr = ctx.sampleRate
    const windows = loopSpan
      ? loopTakes(fromSec, loopSpan.start, loopSpan.end, punchCtx, stopCtx).map((t) => ({ ...t }))
      : [{ index: 0, timelineStart: fromSec, startCtx: punchCtx, endCtx: stopCtx }]
    try {
      const saved: RecResult['takes'] = []
      const clips: { clip: Clip; peak: number }[] = []
      for (const w of windows) {
        const { startFrame, endFrame } = takeFrames(w.startCtx, w.endCtx, lat, sr)
        if (endFrame - startFrame < sr * 0.05) continue
        const data = await deps.input.collect(startFrame, endFrame)
        if (my !== gen) return null
        const peak = peakOf(data)
        const n = ++takeCounter
        const title = deps.name ? deps.name(n) : `Recording ${n}`
        const file = new File([pcmToWav(data, sr)], `${title}.wav`, { type: 'audio/wav' })
        const up = await deps.save(file, title)
        const buf = new AudioBuffer({ length: data.length, numberOfChannels: 1, sampleRate: sr })
        buf.copyToChannel(data as Float32Array<ArrayBuffer>, 0)
        deps.register(up.url, buf)
        clips.push({
          peak,
          clip: { id: crypto.randomUUID(), type: 'audio', sourceUrl: up.url, sourceLabel: up.title || title, timelineStart: w.timelineStart, trimStart: 0, trimEnd: data.length / sr },
        })
        saved.push({ url: up.url, timelineStart: w.timelineStart, durationSec: data.length / sr, peak, samples: data.length })
      }
      deps.input.endCapture()
      if (!clips.length) { message.value = 'Nothing was recorded.'; state.value = 'idle'; return null }
      const laneId = place(clips.map((c) => c.clip), !!loopSpan)
      if (clips.every((c) => c.peak < 0.002)) warning.value = 'Nothing was heard on the input (silent take). Check the input and its level.'
      const r: RecResult = { takes: saved, laneId, latencySec: lat, loop: !!loopSpan }
      result.value = r
      message.value = loopSpan ? `${saved.length} take${saved.length === 1 ? '' : 's'} recorded.` : 'Recorded.'
      state.value = 'idle'
      return r
    } catch (e) {
      deps.input.endCapture()
      message.value = `The take could not be saved: ${e instanceof Error ? e.message : String(e)}`
      state.value = 'idle'
      return null
    }
  }

  /** Puts the clips in the target lane (or a new one) as one undo step. */
  function place(clips: Clip[], asTakes: boolean): string {
    const store = deps.store
    let laneId = targetLane && store.project.lanes.some((l) => l.id === targetLane) ? targetLane : null
    if (!asTakes) {
      if (laneId) store.addClip(laneId, clips[0])
      else laneId = store.insertLanes([{ name: 'Recording', clips: [clips[0]] }])[0]
    } else {
      if (!laneId) laneId = store.insertLanes([{ name: 'Recording', clips: [] }])[0]
      const lane = store.project.lanes.find((l) => l.id === laneId)!
      let set = lane.takeSet
      // clips already on a lane that has no take set yet: they become its first take, kept in the comp
      if (!set && lane.clips.length) {
        for (const c of lane.clips) set = addTake(set, { id: crypto.randomUUID(), name: c.sourceLabel, clip: { ...c } } satisfies Take)
      }
      clips.forEach((c) => {
        const take: Take = { id: crypto.randomUUID(), name: `${c.sourceLabel} (take ${(set?.takes.length ?? 0) + 1})`, clip: c }
        // each take is heard over the span it covers, a later one over an earlier (the newest pass wins); every take stays to be picked
        set = addTake(set, take, true)
      })
      lane.takeSet = set
      lane.clips = set ? compClips(set) : []
      store.snapshot()
    }
    store.selectedLaneId = laneId
    return laneId!
  }

  function cancel(): void {
    gen++
    if (state.value !== 'idle') deps.transport.stop()
    deps.input.endCapture()
    state.value = 'idle'
  }

  return { state, countInBars, preRollSec, loopRecord, message, warning, result, start, stop, cancel, latencySec }
}
