/**
 * The capture side of audio input: an AudioWorklet that hands the input's samples, stamped with the context frame of
 * their first sample, to the page. Loaded from a Blob URL made here, so there is no extra file to serve and nothing
 * leaves the page. Mono (the channels are averaged): a take is one voice or one instrument.
 */
import type { CaptureChunk } from './recordingMath.ts'

export const CAPTURE_PROCESSOR = 'l23-capture'

const SOURCE = `
class L23Capture extends AudioWorkletProcessor {
  constructor() { super(); this.size = 1024; this.buf = new Float32Array(this.size); this.n = 0; this.start = 0 }
  process(inputs) {
    const inp = inputs[0]
    if (!inp || !inp.length) return true
    const ch = inp.length, len = inp[0].length
    for (let i = 0; i < len; i++) {
      if (this.n === 0) this.start = currentFrame + i
      let s = 0
      for (let c = 0; c < ch; c++) s += inp[c][i]
      this.buf[this.n++] = s / ch
      if (this.n === this.size) {
        const data = this.buf
        this.port.postMessage({ frame: this.start, data }, [data.buffer])
        this.buf = new Float32Array(this.size)
        this.n = 0
      }
    }
    return true
  }
}
registerProcessor('${CAPTURE_PROCESSOR}', L23Capture)
`

const loaded = new WeakSet<BaseAudioContext>()

export async function loadCaptureWorklet(ctx: BaseAudioContext): Promise<void> {
  if (loaded.has(ctx)) return
  const url = URL.createObjectURL(new Blob([SOURCE], { type: 'text/javascript' }))
  try {
    await ctx.audioWorklet.addModule(url)
    loaded.add(ctx)
  } finally {
    URL.revokeObjectURL(url)
  }
}

/** A running capture: stops it (and disconnects it) with `stop()`. */
export interface Capture { stop(): void }

/** Starts capturing `source`; every chunk goes to `onChunk`. The worklet's output is silent (it only needs to be pulled). */
export async function startCapture(ctx: AudioContext, source: AudioNode, onChunk: (c: CaptureChunk) => void): Promise<Capture> {
  await loadCaptureWorklet(ctx)
  const node = new AudioWorkletNode(ctx, CAPTURE_PROCESSOR, { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] })
  node.port.onmessage = (e: MessageEvent<CaptureChunk>) => onChunk(e.data)
  const mute = ctx.createGain()
  mute.gain.value = 0
  source.connect(node)
  node.connect(mute).connect(ctx.destination)
  return {
    stop() {
      node.port.onmessage = null
      try { source.disconnect(node) } catch { /* already */ }
      try { node.disconnect(); mute.disconnect() } catch { /* already */ }
    },
  }
}
