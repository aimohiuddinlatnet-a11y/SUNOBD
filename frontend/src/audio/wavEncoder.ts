/** Encodes an AudioBuffer as a PCM WAV Blob (16-bit with TPDF dither, or true 24-bit) - no dependency needed,
 * this is the standard interleave + 44-byte RIFF/WAVE header technique.
 *
 * 16-bit: the float samples are scaled to +-32768 LSB and rounded after adding TPDF dither (the difference of two
 * uniform random numbers, +-1 LSB peak). Plain truncation leaves an error that follows the signal (harmonic distortion
 * on quiet passages, and sounds below 1 LSB vanish); dither turns it into a constant, signal-independent noise floor
 * (error variance 0.25 LSB^2, i.e. about -98 dBFS RMS). 24-bit needs no dither: its own rounding error (-146 dBFS)
 * is far below any source's noise. */

export type WavBitDepth = 16 | 24

export interface WavOptions {
  bitDepth?: WavBitDepth
  /** 'tpdf' (default for 16-bit) or 'none' (round to nearest, no noise). 24-bit is never dithered. */
  dither?: 'tpdf' | 'none'
  /** Seed of the dither noise: the same seed gives the same bytes (tests, reproducible exports). Default: random per call. */
  seed?: number
}

/** mulberry32: a small, fast, deterministic uniform [0, 1) generator. */
export function makeRng(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Interleaved PCM WAV bytes of per-channel float data. */
export function encodeWavBytes(channelData: Float32Array[], sampleRate: number, opts: WavOptions = {}): Uint8Array<ArrayBuffer> {
  const bitDepth: WavBitDepth = opts.bitDepth === 24 ? 24 : 16
  const numChannels = channelData.length
  const numFrames = numChannels ? channelData[0].length : 0
  const bytesPerSample = bitDepth / 8
  const blockAlign = numChannels * bytesPerSample
  const dataSize = numFrames * blockAlign

  const arrayBuffer = new ArrayBuffer(44 + dataSize)
  const view = new DataView(arrayBuffer)

  writeString(view, 0, 'RIFF')
  view.setUint32(4, 36 + dataSize, true)
  writeString(view, 8, 'WAVE')
  writeString(view, 12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true) // PCM
  view.setUint16(22, numChannels, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * blockAlign, true)
  view.setUint16(32, blockAlign, true)
  view.setUint16(34, bitDepth, true)
  writeString(view, 36, 'data')
  view.setUint32(40, dataSize, true)

  const full = bitDepth === 24 ? 8388608 : 32768
  const dither = bitDepth === 16 && opts.dither !== 'none'
  const rand = dither ? makeRng(opts.seed ?? Math.floor(Math.random() * 4294967296)) : null
  let offset = 44
  for (let i = 0; i < numFrames; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      const x = Math.max(-1, Math.min(1, channelData[ch][i])) * full
      const q = Math.round(rand ? x + rand() - rand() : x)
      const v = q > full - 1 ? full - 1 : q < -full ? -full : q
      if (bitDepth === 16) {
        view.setInt16(offset, v, true)
      } else {
        view.setUint8(offset, v & 0xff)
        view.setUint8(offset + 1, (v >> 8) & 0xff)
        view.setUint8(offset + 2, (v >> 16) & 0xff)
      }
      offset += bytesPerSample
    }
  }
  return new Uint8Array(arrayBuffer)
}

export function encodeWav(buffer: AudioBuffer, opts: WavOptions = {}): Blob {
  const channelData: Float32Array[] = []
  for (let ch = 0; ch < buffer.numberOfChannels; ch++) channelData.push(buffer.getChannelData(ch))
  return new Blob([encodeWavBytes(channelData, buffer.sampleRate, opts)], { type: 'audio/wav' })
}

function writeString(view: DataView, offset: number, str: string): void {
  for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i))
}
