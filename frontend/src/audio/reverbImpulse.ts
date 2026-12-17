/**
 * The mixer's reverb impulse response as deterministic data (E-02): decaying noise from a seeded generator, so the
 * same project renders the same reverb tail in every session and export (it used Math.random: impulse correlation
 * between two sessions was 0.016). Pure, so it is checked under Node.
 */

/** mulberry32: a small seeded generator with a full 2^32 period. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Fixed seeds per channel (left, right differ so the tail is stereo). */
export const REVERB_SEEDS = [0x4c323301, 0x4c323302] as const

export function seededReverbData(length: number, decay: number, channel: number): Float32Array {
  const rnd = mulberry32(REVERB_SEEDS[channel % 2])
  const data = new Float32Array(length)
  for (let i = 0; i < length; i++) data[i] = (rnd() * 2 - 1) * Math.pow(1 - i / length, decay)
  return data
}
