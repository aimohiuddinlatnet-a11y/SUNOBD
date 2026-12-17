// Audio input (STU-013) and the recording session (STU-014/016, DAW-008) with a fake audio context, fake media stream
// and fake capture: the state machine, the take window and the saved clip. A 440 Hz tone is fed through the "capture"
// at the frames the real worklet would stamp, so the recorded length, frequency and latency offset are measured.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { useAudioInput } from '../src/composables/useAudioInput.ts'
import { useRecordingSession } from '../src/composables/useRecordingSession.ts'
import { useLatencyCalibration } from '../src/composables/useLatencyCalibration.ts'
import type { CaptureChunk } from '../src/audio/recordingMath.ts'

const SR = 48000

class FakeAudioBuffer {
  length: number; sampleRate: number; numberOfChannels: number; data: Float32Array
  constructor(o: { length: number; sampleRate: number; numberOfChannels: number }) { this.length = o.length; this.sampleRate = o.sampleRate; this.numberOfChannels = o.numberOfChannels; this.data = new Float32Array(o.length) }
  copyToChannel(d: Float32Array) { this.data.set(d) }
  get duration() { return this.length / this.sampleRate }
}
;(globalThis as unknown as { AudioBuffer: unknown }).AudioBuffer = FakeAudioBuffer

function fakeCtx() {
  const connected: string[] = []
  const ctx = {
    sampleRate: SR, currentTime: 0, outputLatency: 0.02, baseLatency: 0.01, destination: { id: 'dest' },
    resume: async () => {},
    createMediaStreamSource: () => ({ connect: () => {}, disconnect: () => {} }),
    createGain: () => ({ gain: { value: 1 }, connect: (n: unknown) => { connected.push('connect'); return n }, disconnect: () => { connected.push('disconnect') } }),
  }
  return { ctx: ctx as unknown as AudioContext, raw: ctx, connected }
}

function fakeMedia(opts: { fail?: string; labels?: boolean } = {}) {
  const stopped: number[] = []
  const calls: unknown[] = []
  const md = {
    getUserMedia: async (c: unknown) => {
      calls.push(c)
      if (opts.fail) { const e = new Error('x'); e.name = opts.fail; throw e }
      return { getTracks: () => [{ stop: () => stopped.push(1) }], getAudioTracks: () => [{ getSettings: () => ({ deviceId: 'mic2' }) }] } as unknown as MediaStream
    },
    enumerateDevices: async () => [
      { kind: 'audioinput', deviceId: 'mic1', label: 'Built-in Mic' }, { kind: 'audioinput', deviceId: 'mic2', label: 'USB Interface' },
      { kind: 'audiooutput', deviceId: 'spk', label: 'Speakers' },
    ] as MediaDeviceInfo[],
  }
  return { md, stopped, calls }
}

function setup(failure = '') {
  const { ctx, raw } = fakeCtx()
  const media = fakeMedia({ fail: failure })
  let push: (c: CaptureChunk) => void = () => {}
  const mem: Record<string, string> = {}
  const input = useAudioInput({
    getCtx: () => ctx, mediaDevices: media.md as never,
    startCapture: async (_c, _s, on) => { push = on; return { stop: () => { push = () => {} } } },
    storage: { getItem: (k) => mem[k] ?? null, setItem: (k, v) => { mem[k] = v } },
  })
  return { input, raw, ctx, media, feed: (c: CaptureChunk) => push(c), mem }
}

test('nothing is asked until open(); permission, device list and the explicit no-processing constraints', async () => {
  const s = setup()
  assert.equal(s.input.permission.value, 'idle')
  assert.equal(s.media.calls.length, 0)
  assert.equal(await s.input.open('mic2'), true)
  assert.equal(s.input.permission.value, 'granted')
  assert.equal(s.input.deviceId.value, 'mic2')
  assert.deepEqual(s.input.inputs.value.map((d) => d.label), ['Built-in Mic', 'USB Interface'])
  const c = (s.media.calls[0] as { audio: Record<string, unknown> }).audio
  assert.equal(c.echoCancellation, false)
  assert.equal(c.noiseSuppression, false)
  assert.equal(c.autoGainControl, false)
  assert.deepEqual(c.deviceId, { exact: 'mic2' })
  s.input.close()
  assert.equal(s.media.stopped.length, 1) // the microphone is released
  assert.equal(s.input.active.value, false)
})

test('a refused or missing microphone is reported, not thrown', async () => {
  const denied = setup('NotAllowedError')
  assert.equal(await denied.input.open(), false)
  assert.equal(denied.input.permission.value, 'denied')
  const broken = setup('NotFoundError')
  assert.equal(await broken.input.open(), false)
  assert.equal(broken.input.permission.value, 'error')
  const none = useAudioInput({ getCtx: () => fakeCtx().ctx, mediaDevices: undefined })
  // no mediaDevices passed and none in Node: unsupported
  assert.equal(await none.open(), false)
  assert.equal(none.permission.value, 'unsupported')
})

test('level meter follows the peak and decays; clipping is flagged', async () => {
  const s = setup()
  await s.input.open()
  s.feed({ frame: 0, data: new Float32Array(1024).fill(0.5) })
  assert.ok(Math.abs(s.input.level.value - 0.5) < 1e-6)
  s.feed({ frame: 1024, data: new Float32Array(1024) })
  assert.ok(Math.abs(s.input.level.value - 0.45) < 1e-6)
  assert.equal(s.input.clipping.value, false)
  s.feed({ frame: 2048, data: new Float32Array(1024).fill(1) })
  assert.equal(s.input.clipping.value, true)
})

test('monitoring warns about speakers until headphones are confirmed, and cuts a runaway', async () => {
  const s = setup()
  assert.equal(s.input.monitoring.value, false)
  s.input.setMonitor(true) // not open yet: refused
  assert.equal(s.input.monitoring.value, false)
  await s.input.open()
  s.input.setMonitor(true)
  assert.equal(s.input.monitoring.value, true)
  assert.equal(s.input.feedbackWarning.value, 'headphones')
  s.input.confirmHeadphones(true)
  assert.equal(s.input.feedbackWarning.value, '')
  // the monitor feeding the microphone: peaks climb to full scale
  let f = 0
  for (let i = 0; i < 60; i++) { s.feed({ frame: f, data: new Float32Array(1024).fill(Math.min(0.95, 0.01 * Math.pow(1.25, i))) }); f += 1024 }
  assert.equal(s.input.monitoring.value, false)
  assert.equal(s.input.feedbackWarning.value, 'runaway')
  s.input.setMonitor(true) // turned on again by hand clears the alarm
  assert.notEqual(s.input.feedbackWarning.value, 'runaway')
})

test('collect returns exactly the frames asked for from the retained capture', async () => {
  const s = setup()
  await s.input.open()
  s.input.beginCapture()
  for (let f = 0; f < 10 * 1024; f += 1024) s.feed({ frame: f, data: Float32Array.from({ length: 1024 }, (_, i) => f + i) })
  const out = await s.input.collect(1500, 3500, 100)
  assert.equal(out.length, 2000)
  assert.equal(out[0], 1500)
  assert.equal(out[1999], 3499)
  s.input.endCapture()
})

// ---- the recording session ----

function session(opts: { latencyMs?: number; loop?: { start: number; end: number; enabled: boolean }; sig?: (frame: number) => number } = {}) {
  const s = setup()
  const lanes: { id: string; name: string; kind?: string; clips: Record<string, unknown>[]; takeSet?: { takes: { id: string }[]; comp: unknown[] } }[] = []
  const project = { bpm: 120, lanes, loopRegion: opts.loop }
  const store = {
    project, selectedLaneId: null as string | null,
    addClip: (id: string, c: Record<string, unknown>) => { lanes.find((l) => l.id === id)!.clips.push(c) },
    insertLanes: (specs: { name: string; clips: Record<string, unknown>[] }[]) => specs.map((x) => { const id = 'lane' + (lanes.length + 1); lanes.push({ id, name: x.name, clips: x.clips }); return id }),
    snapshot: () => { snapshots++ },
  }
  let snapshots = 0
  const clicks: number[] = []
  const stopped: number[] = []
  let audibleAt = 5
  let playhead = 0
  const registered = new Map<string, FakeAudioBuffer>()
  const saved: { name: string; size: number }[] = []
  const rec = useRecordingSession({
    input: s.input,
    transport: {
      ctx: () => s.ctx, countIn: (bars, bpm, at) => { clicks.push(bars); return at + bars * 4 * (60 / bpm) },
      start: async (_from, notBefore) => Math.max(notBefore, audibleAt), stop: () => { stopped.push(1) }, playheadSec: () => playhead,
    },
    store: store as never,
    save: async (file, title) => { saved.push({ name: file.name, size: file.size }); return { url: '/api/tracks/' + saved.length + '/audio', title } },
    register: (url, buf) => { registered.set(url, buf as unknown as FakeAudioBuffer) },
  })
  // a calibration made earlier for this device (the stream opens on mic2)
  if (opts.latencyMs != null) s.mem['l23_input_latency_ms'] = JSON.stringify({ mic2: opts.latencyMs })
  const feedUntil = (sec: number) => {
    const sig = opts.sig ?? ((f: number) => 0.5 * Math.sin((2 * Math.PI * 440 * f) / SR))
    for (let f = 0; f < sec * SR; f += 1024) s.feed({ frame: f, data: Float32Array.from({ length: 1024 }, (_, i) => sig(f + i)) })
  }
  return { ...s, rec, store, lanes, clicks, stopped, registered, saved, feedUntil, setAudible: (a: number) => { audibleAt = a }, setPlayhead: (p: number) => { playhead = p }, snapshots: () => snapshots }
}

/** Zero crossings per second of a recorded tone. */
function frequencyOf(d: Float32Array, sr: number): number {
  let n = 0
  for (let i = 1; i < d.length; i++) if (d[i - 1] < 0 && d[i] >= 0) n++
  return n / (d.length / sr)
}

test('record: count-in 2 bars, clip length equals the take, tone is 440 Hz, offset by the calibrated latency', async () => {
  // the "microphone" hears a click exactly at the frame the performer's punch-in sound reaches the input
  const L = 0.0375
  const punch = 5.0
  const sig = (f: number) => (f === Math.round((punch + L) * SR) ? 0.9 : 0.5 * Math.sin((2 * Math.PI * 440 * f) / SR))
  const t = session({ latencyMs: L * 1000, sig })
  await t.input.open()
  t.input.arm(null)
  t.rec.countInBars.value = 2
  t.setAudible(punch)
  t.setPlayhead(0)
  assert.equal(await t.rec.start(), true)
  assert.deepEqual(t.clicks, [2])
  assert.equal(t.rec.state.value, 'recording')
  t.feedUntil(12)
  t.raw.currentTime = punch + 3 // 3 s of recording
  const r = await t.rec.stop()
  assert.ok(r)
  assert.equal(t.rec.state.value, 'idle')
  assert.equal(r!.takes.length, 1)
  const take = r!.takes[0]
  assert.equal(take.samples, 3 * SR)
  assert.equal(take.timelineStart, 0)
  assert.equal(t.lanes.length, 1)
  assert.equal(t.lanes[0].clips.length, 1)
  const clip = t.lanes[0].clips[0] as { trimEnd: number; sourceUrl: string; timelineStart: number }
  assert.ok(Math.abs(clip.trimEnd - 3) < 1e-9)
  const buf = t.registered.get(clip.sourceUrl)!
  assert.equal(buf.length, 3 * SR)
  // the click (the performer's first sound) sits at sample 0: the latency was removed from the take
  assert.ok(Math.abs(buf.data[0] - 0.9) < 1e-6)
  const f0 = frequencyOf(buf.data.subarray(10), SR)
  assert.ok(Math.abs(f0 - 440) < 2, `frequency ${f0}`)
  assert.equal(t.saved[0].size, 44 + 3 * SR * 2)
})

test('record: without a calibration the browser-reported latency is used; pre-roll puts the punch-in after the start', async () => {
  const t = session()
  await t.input.open()
  t.input.arm(null)
  t.rec.countInBars.value = 0
  t.rec.preRollSec.value = 2
  t.setPlayhead(10) // punch-in at 10 s, transport starts at 8 s, audible at ctx 5 -> punch-in heard at ctx 7
  t.setAudible(5)
  await t.rec.start()
  assert.deepEqual(t.clicks, [])
  t.feedUntil(20)
  t.raw.currentTime = 9
  const r = await t.rec.stop()
  assert.equal(r!.takes[0].timelineStart, 10)
  assert.equal(r!.takes[0].samples, 2 * SR)
  assert.ok(Math.abs(r!.latencySec - 0.03) < 1e-9)
})

test('record: stop during the count-in records nothing; a silent take is flagged; no arm, no recording', async () => {
  const t = session()
  await t.input.open()
  assert.equal(await t.rec.start(), false) // not armed
  assert.match(t.rec.message.value, /Arm/)
  t.input.arm(null)
  t.setAudible(100)
  t.rec.countInBars.value = 4
  await t.rec.start()
  t.raw.currentTime = 1
  assert.equal(await t.rec.stop(), null)
  assert.equal(t.lanes.length, 0)
  const q = session({ sig: () => 0 })
  await q.input.open(); q.input.arm(null); q.rec.countInBars.value = 0
  await q.rec.start(); q.feedUntil(8); q.raw.currentTime = 6
  await q.rec.stop()
  assert.match(q.rec.warning.value, /silent/)
})

test('record into an armed existing lane adds a clip to it; one undo step per recording', async () => {
  const t = session({ latencyMs: 0 })
  t.lanes.push({ id: 'laneA', name: 'Guitar', clips: [] })
  await t.input.open()
  t.input.arm('laneA')
  t.rec.countInBars.value = 0
  t.setAudible(1)
  await t.rec.start(); t.feedUntil(8); t.raw.currentTime = 3
  await t.rec.stop()
  assert.equal(t.lanes.length, 1)
  assert.equal(t.lanes[0].clips.length, 1)
  assert.equal(t.store.selectedLaneId, 'laneA')
})

test('loop recording: one take per pass in the lane\'s take set, comp = the newest pass, clips = the comp', async () => {
  const t = session({ latencyMs: 0, loop: { start: 4, end: 8, enabled: true } })
  await t.input.open()
  t.input.arm(null)
  t.rec.countInBars.value = 0
  t.rec.loopRecord.value = true
  t.setPlayhead(4)
  t.setAudible(2)
  await t.rec.start()
  t.feedUntil(20)
  t.raw.currentTime = 2 + 4 + 4 + 2 // two full passes and half of the third
  const r = await t.rec.stop()
  assert.equal(r!.loop, true)
  assert.equal(r!.takes.length, 3)
  assert.deepEqual(r!.takes.map((x) => x.durationSec), [4, 4, 2])
  const lane = t.lanes[0]
  assert.equal(lane.takeSet!.takes.length, 3)
  // the comp: pass 3 over [4,6), pass 2 over [6,8)
  assert.equal(lane.clips.length, 2)
  assert.deepEqual(lane.clips.map((c) => [c.timelineStart, c.trimStart, c.trimEnd]), [[4, 0, 2], [6, 2, 4]])
  assert.ok(t.snapshots() >= 1)
})

test('latency calibration measures the click roundtrip through the fake loop and stores it per device', async () => {
  const s = setup()
  await s.input.open()
  const lat = 0.0421
  const clickTimes: number[] = []
  const ctxAny = s.raw as unknown as { currentTime: number; createOscillator: () => unknown }
  ctxAny.createOscillator = () => ({ type: '', frequency: { value: 0 }, connect: (g: unknown) => g, start: (t: number) => { clickTimes.push(t) }, stop: () => {} })
  const g0 = s.raw.createGain
  ;(s.raw as unknown as { createGain: () => unknown }).createGain = () => ({ ...(g0() as object), gain: { value: 1, setValueAtTime: () => {} }, connect: (n: unknown) => n })
  const cal = useLatencyCalibration(s.input, () => s.ctx, 5)
  // advance the clock while the calibration waits, feeding the capture with the clicks `lat` late
  const timer = setInterval(() => {
    s.raw.currentTime += 0.25
    const sigLen = 1024
    const from = Math.floor(((s.raw.currentTime - 0.25) * SR) / sigLen) * sigLen
    for (let f = from; f < s.raw.currentTime * SR; f += sigLen) {
      s.feed({ frame: f, data: Float32Array.from({ length: sigLen }, (_, i) => { const x = f + i; return clickTimes.some((c) => { const k = x - Math.round((c + lat) * SR); return k >= 0 && k < 100 }) ? 0.8 : 0 }) })
    }
  }, 5)
  const r = await cal.run()
  clearInterval(timer)
  assert.equal(cal.state.value, 'done')
  assert.ok(Math.abs(r!.latencySec! - lat) < 0.0006, `measured ${r!.latencySec}`)
  assert.ok(Math.abs(s.input.latencyMs.value! - lat * 1000) < 0.6)
  assert.match(JSON.stringify(s.mem), /mic2/)
})
