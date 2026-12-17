/**
 * Pitch-preserving time stretch of PCM (pure, no Web Audio): WSOLA inside transient-delimited segments.
 *
 * Why not one WSOLA pass over the whole clip (the old SoundTouch pipeline): every overlap-add frame moves the
 * material inside it by (1 - 1/factor) x its frame position plus the waveform-search offset, so an impulse lands up to
 * a frame (17-32 ms at 90 BPM) away from where it belongs, a click can fall into a window gap and vanish (A-D01), and
 * the stretched buffer ended short because the FIFO output was read before it was flushed.
 *
 * Here the clip is cut at detected onsets. Segment i covers source [b_i, b_i+1) and is written to exactly
 * output [round(b_i / f), round(b_i+1 / f)): the onset sample is at its ideal place to within one sample, and the
 * output length is exactly round(N / f). Inside a segment WSOLA (Hann frames, normalised overlap-add, a coarse then
 * fine waveform-similarity search) stretches the sustained material without changing its pitch. The first frame of a
 * segment starts exactly on its first sample, with no fade-in, so the attack is kept whole.
 *
 * `factor` is the speed factor: output length = input length / factor (the old `tempoFactor`).
 */

export interface StretchOptions {
  /** Onset sensitivity: a hop is an onset when its energy exceeds `sensitivity` x the preceding energy. */
  sensitivity?: number
  /** Skip onset detection (one segment): then the result is a plain WSOLA stretch. */
  noTransients?: boolean
}

/** Source sample positions where a new sound begins (always includes 0 and never within `minGap` of each other). */
export function detectOnsets(x: Float32Array, sampleRate: number, sensitivity = 6): number[] {
  const hop = Math.max(16, Math.round(sampleRate * 0.0015))
  const nHops = Math.floor(x.length / hop)
  if (nHops < 8) return [0]
  const energy = new Float64Array(nHops)
  let peak = 0
  for (let h = 0; h < nHops; h++) {
    let e = 0
    for (let i = h * hop; i < (h + 1) * hop; i++) { const v = x[i]; e += v * v }
    energy[h] = e / hop
    if (energy[h] > peak) peak = energy[h]
  }
  if (peak <= 0) return [0]
  const floor = peak * 1e-4 // -40 dB below the loudest hop: below it nothing is an onset
  const minGapHops = Math.max(1, Math.round((sampleRate * 0.05) / hop))
  const back = Math.max(4, Math.round((sampleRate * 0.02) / hop))
  const onsets: number[] = [0]
  let last = -minGapHops
  for (let h = 1; h < nHops; h++) {
    if (h - last < minGapHops) continue
    let prev = 0
    const from = Math.max(0, h - back)
    for (let k = from; k < h; k++) prev += energy[k]
    prev /= Math.max(1, h - from)
    if (energy[h] > floor && energy[h] > sensitivity * prev + floor * 0.1) {
      // the first sample of the previous and this hop that clears a tenth of this hop's peak is where the attack begins
      const lim = Math.max(0, h * hop - hop)
      const stop = Math.min(x.length, (h + 1) * hop)
      let hi = 0
      for (let i = h * hop; i < stop; i++) hi = Math.max(hi, Math.abs(x[i]))
      let start = h * hop
      for (let i = lim; i < stop; i++) if (Math.abs(x[i]) >= hi * 0.1) { start = i; break }
      const pos = Math.max(0, start - Math.round(sampleRate * 0.00025))
      if (pos > (onsets[onsets.length - 1] ?? 0) + hop) { onsets.push(pos); last = h }
    }
  }
  return onsets
}

function hann(n: number): Float32Array {
  const w = new Float32Array(n)
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * (i + 0.5)) / n)
  return w
}

/**
 * WSOLA stretch of x[start, end) to exactly `outLen` samples, written into out[outStart, outStart + outLen).
 * Reads of x are limited to the segment (zero outside), so a neighbouring transient never leaks in.
 */
function wsolaSegment(
  chans: Float32Array[], mono: Float32Array, start: number, end: number,
  outs: Float32Array[], outStart: number, outLen: number, sampleRate: number,
): void {
  const segLen = end - start
  if (outLen <= 0 || segLen <= 0) return
  const nCh = chans.length
  // frame / hop (Hs: synthesis hop); short segments use a smaller frame
  let hs = Math.max(64, Math.round(sampleRate * 0.0116))
  while (hs > 64 && 4 * hs > Math.max(segLen, outLen)) hs = Math.floor(hs / 2)
  const frame = 2 * hs
  const win = hann(frame)
  const factor = segLen / outLen // input samples per output sample
  const ha = hs * factor // nominal analysis hop
  const delta = Math.max(8, Math.floor(hs * 0.5)) // search radius
  const acc: Float32Array[] = chans.map(() => new Float32Array(outLen + frame))
  const wsum = new Float32Array(outLen + frame)
  const at = (arr: Float32Array, i: number): number => (i >= start && i < end ? arr[i] : 0)
  let prev = -1 // chosen start of the previous frame
  const nFrames = Math.ceil(outLen / hs) + 1
  for (let k = 0; k < nFrames; k++) {
    const outPos = k * hs
    const nominal = start + Math.round(k * ha)
    let s = nominal
    if (k > 0 && prev >= 0) {
      // the natural continuation of the previous frame is x[prev + hs, prev + 2 hs): match it with the frame head
      const tgt = prev + hs
      const lo = Math.max(start, nominal - delta)
      const hi = Math.min(end - 1, nominal + delta)
      let bestC = -Infinity
      let best = Math.min(Math.max(nominal, lo), hi)
      const corr = (c: number, stride: number): number => {
        let dot = 0, e1 = 0, e2 = 0
        for (let i = 0; i < hs; i += stride) {
          const a = at(mono, tgt + i), b = at(mono, c + i)
          dot += a * b; e1 += a * a; e2 += b * b
        }
        return dot / Math.sqrt(e1 * e2 + 1e-12)
      }
      const coarse = 4
      for (let c = lo; c <= hi; c += coarse) {
        const v = corr(c, coarse)
        if (v > bestC) { bestC = v; best = c }
      }
      bestC = -Infinity
      const fl = Math.max(lo, best - coarse), fh = Math.min(hi, best + coarse)
      let fine = best
      for (let c = fl; c <= fh; c++) {
        const v = corr(c, 1)
        if (v > bestC) { bestC = v; fine = c }
      }
      s = fine
    } else if (k === 0) {
      s = start // the first frame begins on the segment's first sample: the attack is not displaced
    }
    prev = s
    for (let i = 0; i < frame; i++) {
      const o = outPos + i
      if (o >= outLen) break
      // no fade-in on the first frame: the segment starts at full weight
      const w = k === 0 && i < hs ? 1 : win[i]
      wsum[o] += w
      for (let c = 0; c < nCh; c++) acc[c][o] += w * at(chans[c], s + i)
    }
    if (outPos >= outLen) break
  }
  for (let c = 0; c < nCh; c++) {
    for (let o = 0; o < outLen; o++) outs[c][outStart + o] = wsum[o] > 1e-6 ? acc[c][o] / wsum[o] : 0
  }
}

/**
 * Stretches planar PCM: result length is exactly Math.round(length / factor); factor > 1 is faster/shorter.
 * Pitch is unchanged. Transients stay within one sample of start / factor.
 */
export function stretchPcm(channels: Float32Array[], sampleRate: number, factor: number, opts: StretchOptions = {}): Float32Array[] {
  const n = channels[0]?.length ?? 0
  const outLen = Math.max(1, Math.round(n / factor))
  const outs = channels.map(() => new Float32Array(outLen))
  if (n === 0 || factor === 1) { return factor === 1 ? channels.map((c) => c.slice()) : outs }
  const mono = new Float32Array(n)
  for (let i = 0; i < n; i++) { let s = 0; for (const c of channels) s += c[i]; mono[i] = s / channels.length }
  const onsets = opts.noTransients ? [0] : detectOnsets(mono, sampleRate, opts.sensitivity ?? 6)
  const bounds = [...onsets, n]
  const XF = Math.round(sampleRate * 0.004) // fade-out ahead of the next onset
  for (let i = 0; i < bounds.length - 1; i++) {
    const a = bounds[i], b = bounds[i + 1]
    const oa = i === 0 ? 0 : Math.round(a / factor)
    const ob = i === bounds.length - 2 ? outLen : Math.round(b / factor)
    wsolaSegment(channels, mono, a, b, outs, oa, ob - oa, sampleRate)
    if (i < bounds.length - 2) {
      const f = Math.min(XF, ob - oa)
      for (const o of outs) for (let k = 0; k < f; k++) o[ob - f + k] *= 1 - (k + 1) / (f + 1)
    }
  }
  return outs
}
