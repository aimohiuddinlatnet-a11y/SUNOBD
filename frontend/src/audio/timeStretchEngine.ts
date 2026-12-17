import { stretchPcm } from './wsolaStretch.ts'

/**
 * Time-stretches an AudioBuffer by `tempoFactor` (> 1 shorter and faster, < 1 longer) without changing its pitch.
 *
 * Runs wsolaStretch (transient-aware WSOLA, pure PCM): the result is exactly round(length / tempoFactor) frames, every
 * detected onset lands within about a millisecond of its ideal position, and nothing is dropped at the end. The old
 * SoundTouch chain (A-D01 / B-D4) displaced transients by up to a frame, lost a click at 150 BPM and ended 41 ms
 * short at 90 BPM. Mono stays mono; buffers with more than two channels keep their first two, which the mixer plays.
 */
export async function timeStretchBuffer(
  buffer: AudioBuffer,
  tempoFactor: number
): Promise<AudioBuffer> {
  if (tempoFactor === 1.0) return buffer
  const outChannels = Math.min(buffer.numberOfChannels, 2)
  const planar: Float32Array[] = []
  for (let c = 0; c < outChannels; c++) planar.push(buffer.getChannelData(c))
  // let the UI paint before the (synchronous, about 0.5 s per 100 s of stereo) stretch
  await new Promise((r) => setTimeout(r, 0))
  const out = stretchPcm(planar, buffer.sampleRate, tempoFactor)
  const result = new AudioBuffer({ numberOfChannels: outChannels, length: out[0].length, sampleRate: buffer.sampleRate })
  for (let c = 0; c < outChannels; c++) result.copyToChannel(out[c] as Float32Array<ArrayBuffer>, c)
  return result
}
