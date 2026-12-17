/**
 * Audio input for recording (STU-013, DAW-008): the microphone / line input picked by the user, a level meter, an
 * input monitor with a feedback guard, and the capture the recording takes are cut from.
 *
 * Nothing starts by itself: `open()` is what asks the browser for the microphone, and the page calls it from a click,
 * after saying what will happen. The audio is only ever held in this page (and later saved to the local library).
 *
 * The Web Audio / media pieces come in through `deps`, so the state machine (permission, devices, arming, the monitor
 * and its guard) is tested in Node with fakes.
 */
import { computed, getCurrentInstance, onBeforeUnmount, ref } from 'vue'
import { startCapture as realStartCapture } from '../audio/captureWorklet.ts'
import type { Capture } from '../audio/captureWorklet.ts'
import { assembleCapture, coveredUntil, detectFeedback, looksLikeHeadphones, readLatencyMs, writeLatencyMs } from '../audio/recordingMath.ts'
import type { CaptureChunk, KeyValueStore } from '../audio/recordingMath.ts'

export type InputPermission = 'idle' | 'asking' | 'granted' | 'denied' | 'unsupported' | 'error'
export type FeedbackWarning = '' | 'headphones' | 'runaway'

export interface InputDevice { id: string; label: string }

export interface AudioInputDeps {
  getCtx: () => AudioContext
  mediaDevices?: Pick<MediaDevices, 'getUserMedia' | 'enumerateDevices'>
  startCapture?: (ctx: AudioContext, source: AudioNode, onChunk: (c: CaptureChunk) => void) => Promise<Capture>
  storage?: KeyValueStore
}

/** Longest take kept in memory (frames are 1024 per chunk): 20 minutes at 48 kHz. */
const MAX_RETAINED_SEC = 20 * 60

export function useAudioInput(deps: AudioInputDeps) {
  const permission = ref<InputPermission>('idle')
  const error = ref('')
  const inputs = ref<InputDevice[]>([])
  const outputs = ref<InputDevice[]>([])
  const deviceId = ref('')
  /** The lane a take goes to; null = a new lane is made for it. */
  const armedLaneId = ref<string | null>(null)
  const armed = ref(false)
  const monitoring = ref(false)
  const monitorGain = ref(0.6)
  const headphonesConfirmed = ref(false)
  const feedbackWarning = ref<FeedbackWarning>('')
  const level = ref(0)
  const clipping = ref(false)
  const active = ref(false)
  const latencyMs = ref<number | null>(null)
  const sampleRate = ref(0)
  const capturedFrames = ref(0)

  const md = (): Pick<MediaDevices, 'getUserMedia' | 'enumerateDevices'> | undefined =>
    deps.mediaDevices ?? (typeof navigator !== 'undefined' ? navigator.mediaDevices : undefined)
  const supported = computed(() => !!md() && typeof md()!.getUserMedia === 'function')
  const storage = (): KeyValueStore | undefined => deps.storage ?? (typeof localStorage !== 'undefined' ? localStorage : undefined)

  let stream: MediaStream | null = null
  let source: MediaStreamAudioSourceNode | null = null
  let monitorNode: GainNode | null = null
  let capture: Capture | null = null
  let retained: CaptureChunk[] = []
  let retaining = false
  let retainedFrames = 0
  const peaks: number[] = []
  /** Bumped by close() and every open(): a late permission answer from an older call binds nothing. */
  let gen = 0

  async function refreshDevices(): Promise<void> {
    const m = md()
    if (!m?.enumerateDevices) return
    try {
      const all = await m.enumerateDevices()
      inputs.value = all.filter((d) => d.kind === 'audioinput').map((d, i) => ({ id: d.deviceId, label: d.label || `Input ${i + 1}` }))
      outputs.value = all.filter((d) => d.kind === 'audiooutput').map((d, i) => ({ id: d.deviceId, label: d.label || `Output ${i + 1}` }))
    } catch { /* the list stays as it was */ }
  }

  function updateGuard(): void {
    const outHint = outputs.value.some((o) => looksLikeHeadphones(o.label))
    if (feedbackWarning.value === 'runaway') return
    feedbackWarning.value = monitoring.value && !headphonesConfirmed.value && !outHint ? 'headphones' : ''
  }

  function onChunk(c: CaptureChunk): void {
    let p = 0
    const d = c.data
    for (let i = 0; i < d.length; i++) { const a = d[i] < 0 ? -d[i] : d[i]; if (a > p) p = a }
    level.value = Math.max(p, level.value * 0.9)
    clipping.value = p >= 0.99
    peaks.push(p)
    if (peaks.length > 200) peaks.shift()
    capturedFrames.value = c.frame + d.length
    if (monitoring.value && detectFeedback(peaks)) {
      // the microphone is hearing its own monitor: cut it before it screams
      setMonitor(false)
      feedbackWarning.value = 'runaway'
    }
    if (retaining) {
      retained.push(c)
      retainedFrames += d.length
      if (sampleRate.value && retainedFrames > MAX_RETAINED_SEC * sampleRate.value) { retainedFrames -= retained[0].data.length; retained.shift() }
    }
  }

  /** Asks the browser for the input (the permission prompt) and starts the meter. Call it from a click. */
  async function open(wanted?: string): Promise<boolean> {
    const m = md()
    if (!m || typeof m.getUserMedia !== 'function') { permission.value = 'unsupported'; return false }
    const my = ++gen
    permission.value = 'asking'
    error.value = ''
    closeStream()
    try {
      const id = wanted ?? deviceId.value
      const s = await m.getUserMedia({
        audio: {
          ...(id ? { deviceId: { exact: id } } : {}),
          // a recording is the sound as it is: no echo cancelling, noise gate or automatic gain
          echoCancellation: false, noiseSuppression: false, autoGainControl: false,
        },
      })
      if (my !== gen) { s.getTracks().forEach((t) => t.stop()); return false }
      stream = s
      const ctx = deps.getCtx()
      await ctx.resume()
      sampleRate.value = ctx.sampleRate
      source = ctx.createMediaStreamSource(s)
      monitorNode = ctx.createGain()
      monitorNode.gain.value = monitorGain.value
      if (monitoring.value) monitorNode.connect(ctx.destination)
      source.connect(monitorNode)
      capture = await (deps.startCapture ?? realStartCapture)(ctx, source, onChunk)
      if (my !== gen) { closeStream(); return false }
      const track = s.getAudioTracks()[0]
      const used = (track?.getSettings?.().deviceId as string | undefined) ?? id
      deviceId.value = used || ''
      const st = storage()
      latencyMs.value = st ? readLatencyMs(st, deviceId.value) : null
      permission.value = 'granted'
      active.value = true
      await refreshDevices()
      updateGuard()
      return true
    } catch (e) {
      if (my !== gen) return false
      const name = (e as { name?: string })?.name ?? ''
      permission.value = name === 'NotAllowedError' || name === 'SecurityError' ? 'denied' : 'error'
      error.value = permission.value === 'denied' ? '' : (e instanceof Error ? e.message : String(e))
      closeStream()
      return false
    }
  }

  function closeStream(): void {
    try { capture?.stop() } catch { /* gone */ }
    capture = null
    try { monitorNode?.disconnect() } catch { /* gone */ }
    try { source?.disconnect() } catch { /* gone */ }
    monitorNode = null
    source = null
    stream?.getTracks().forEach((t) => t.stop())
    stream = null
    active.value = false
    level.value = 0
    clipping.value = false
    peaks.length = 0
  }

  /** Releases the microphone (the browser's recording indicator goes off). */
  function close(): void {
    gen++
    closeStream()
    retained = []
    retaining = false
    armed.value = false
    monitoring.value = false
    feedbackWarning.value = ''
    if (permission.value !== 'denied' && permission.value !== 'unsupported') permission.value = 'idle'
  }

  /** Switches to another input: the stream is opened again on it. */
  async function selectDevice(id: string): Promise<boolean> {
    deviceId.value = id
    return active.value ? open(id) : true
  }

  function arm(laneId: string | null): void {
    armedLaneId.value = laneId
    armed.value = true
  }
  function disarm(): void {
    armed.value = false
    armedLaneId.value = null
    if (monitoring.value) setMonitor(false)
  }

  function setMonitor(on: boolean): void {
    if (on && !active.value) return
    monitoring.value = on
    if (on && feedbackWarning.value === 'runaway') feedbackWarning.value = ''
    if (monitorNode) {
      try {
        if (on) monitorNode.connect(deps.getCtx().destination)
        else monitorNode.disconnect()
      } catch { /* already in that state */ }
    }
    updateGuard()
  }
  function setMonitorGain(g: number): void {
    monitorGain.value = Math.max(0, Math.min(1, g))
    if (monitorNode) monitorNode.gain.value = monitorGain.value
  }
  function confirmHeadphones(yes: boolean): void {
    headphonesConfirmed.value = yes
    if (yes && feedbackWarning.value === 'runaway') feedbackWarning.value = ''
    updateGuard()
  }

  function setLatencyMs(ms: number): void {
    latencyMs.value = ms
    const st = storage()
    if (st) writeLatencyMs(st, deviceId.value, ms)
  }

  /** Starts keeping the chunks (a take or a calibration is being recorded). */
  function beginCapture(): void {
    retained = []
    retainedFrames = 0
    retaining = true
  }
  function endCapture(): void { retaining = false }

  /**
   * The input samples [startFrame, endFrame) (context frames), waiting up to `timeoutMs` for the capture to reach
   * `endFrame` (the worklet reports in 1024-frame chunks).
   */
  async function collect(startFrame: number, endFrame: number, timeoutMs = 1500): Promise<Float32Array> {
    const t0 = Date.now()
    while (coveredUntil(retained, startFrame) < endFrame && Date.now() - t0 < timeoutMs) await new Promise((r) => setTimeout(r, 15))
    return assembleCapture(retained, startFrame, endFrame)
  }
  /** What has been captured so far from the first retained chunk (for a calibration's first frame). */
  function firstRetainedFrame(): number { return retained.length ? Math.min(...retained.map((c) => c.frame)) : 0 }

  if (getCurrentInstance()) onBeforeUnmount(close)

  return {
    permission, error, inputs, outputs, deviceId, armed, armedLaneId, monitoring, monitorGain, headphonesConfirmed, feedbackWarning,
    level, clipping, active, latencyMs, sampleRate, capturedFrames, supported,
    refreshDevices, open, close, selectDevice, arm, disarm, setMonitor, setMonitorGain, confirmHeadphones, setLatencyMs,
    beginCapture, endCapture, collect, firstRetainedFrame,
  }
}
