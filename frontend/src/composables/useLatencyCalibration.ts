/**
 * Latency calibration (STU-015): clicks are played through the output while the input is captured; the delay between
 * a click's scheduled time and its arrival in the capture is the roundtrip (output + input), measured in the audio
 * clock's own frames. The offset is kept per input device (recordingMath.writeLatencyMs) and every take is moved by
 * it. Needs a loopback: a cable from the output to the input, or the microphone hearing the speaker.
 */
import { ref } from 'vue'
import { measureLatency } from '../audio/recordingMath.ts'
import type { LatencyResult } from '../audio/recordingMath.ts'
import type { useAudioInput } from './useAudioInput.ts'

export type CalibrationState = 'idle' | 'running' | 'done' | 'failed'

/** A short loud click straight to the output at context time `when`. */
export function playClick(ctx: AudioContext, when: number): void {
  const o = ctx.createOscillator()
  const g = ctx.createGain()
  o.type = 'square'
  o.frequency.value = 1800
  g.gain.setValueAtTime(0.9, when)
  g.gain.setValueAtTime(0, when + 0.004)
  o.connect(g).connect(ctx.destination)
  o.start(when)
  o.stop(when + 0.01)
}

export function useLatencyCalibration(input: ReturnType<typeof useAudioInput>, getCtx: () => AudioContext, clicks = 5) {
  const state = ref<CalibrationState>('idle')
  const result = ref<LatencyResult | null>(null)

  async function run(): Promise<LatencyResult | null> {
    if (!input.active.value || state.value === 'running') return null
    state.value = 'running'
    result.value = null
    const ctx = getCtx()
    await ctx.resume()
    try {
      input.beginCapture()
      const first = ctx.currentTime + 0.4
      const times = Array.from({ length: clicks }, (_, i) => first + i * 0.5)
      for (const t of times) playClick(ctx, t)
      const endCtx = times[times.length - 1] + 0.7
      const startFrame = Math.round((first - 0.1) * ctx.sampleRate)
      // wait on the audio clock, not on a timer: a suspended context would otherwise "finish" at once
      while (ctx.currentTime < endCtx) await new Promise((r) => setTimeout(r, 50))
      const data = await input.collect(startFrame, Math.round(endCtx * ctx.sampleRate))
      const r = measureLatency(data, startFrame, times, ctx.sampleRate)
      result.value = r
      if (r.latencySec != null && r.problem !== 'none') {
        input.setLatencyMs(r.latencySec * 1000)
        state.value = 'done'
      } else state.value = 'failed'
      return r
    } finally {
      input.endCapture()
      if (state.value === 'running') state.value = 'failed'
    }
  }

  return { state, result, run }
}
