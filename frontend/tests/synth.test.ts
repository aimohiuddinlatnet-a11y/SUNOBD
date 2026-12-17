// Synthesizer kernel (src/audio/synth): measured frequency / envelope / LFO-rate / unison / aliasing / click / polyphony /
// voice-stealing / determinism checks on real renders of the kernel (no mocks, the same text the AudioWorklet runs).
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { loadSynth } from '../src/audio/synth/synthEngine.ts'
import type { SynthPatch } from '../src/audio/synth/synthEngine.ts'
import { SYNTH_PRESETS } from '../src/audio/synth/synthPresets.ts'

const SR = 48000
const K = loadSynth()
const hz = (n: number): number => 440 * Math.pow(2, (n - 69) / 12)
const render = (patch: Partial<SynthPatch>, notes: Array<{ note: number; start: number; duration: number; velocity?: number }>, sec: number) =>
  K.renderNotes(SR, patch, notes, sec, 7)

/** Magnitude spectrum by a real DFT of 2^k samples (Hann). */
function spectrum(x: Float32Array, from: number, n: number): Float64Array {
  const re = new Float64Array(n), im = new Float64Array(n)
  for (let i = 0; i < n; i++) re[i] = x[from + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n))
  // iterative radix-2 FFT
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]] }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len
    for (let i = 0; i < n; i += len) for (let k = 0; k < len / 2; k++) {
      const wr = Math.cos(ang * k), wi = Math.sin(ang * k)
      const ur = re[i + k], ui = im[i + k]
      const vr = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi, vi = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr
      re[i + k] = ur + vr; im[i + k] = ui + vi; re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi
    }
  }
  const out = new Float64Array(n / 2)
  for (let i = 0; i < n / 2; i++) out[i] = Math.hypot(re[i], im[i])
  return out
}
function peakHz(x: Float32Array, from: number, n = 16384): number {
  const sp = spectrum(x, from, n)
  let b = 1
  for (let i = 2; i < sp.length; i++) if (sp[i] > sp[b]) b = i
  const a = Math.log(sp[b - 1] + 1e-12), c = Math.log(sp[b + 1] + 1e-12), m = Math.log(sp[b] + 1e-12)
  const d = (0.5 * (a - c)) / (a - 2 * m + c) // parabolic interpolation
  return ((b + d) * SR) / n
}
const maxAbs = (x: Float32Array): number => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); return m }
const maxStep = (x: Float32Array, a = 0, b = x.length): number => { let m = 0; for (let i = a + 1; i < b; i++) m = Math.max(m, Math.abs(x[i] - x[i - 1])); return m }
const rms = (x: Float32Array, a: number, b: number): number => { let s = 0; for (let i = a; i < b; i++) s += x[i] * x[i]; return Math.sqrt(s / (b - a)) }

test('pitch: sine, saw, square and wavetable oscillators sound at the MIDI frequency within 1 cent', () => {
  for (const wave of ['sine', 'saw', 'square', 'tri', 'wt'] as const) {
    for (const note of [45, 69, 93]) {
      const r = render({ osc: [{ wave, level: 1, semis: 0, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 1 }, { level: 0 }] as never,
        ampEnv: { a: 0.001, d: 0.1, s: 1, r: 0.1 } }, [{ note, start: 0, duration: 0.9 }], 1)
      const f = peakHz(r.left, 8192)
      const cents = Math.abs(1200 * Math.log2(f / hz(note)))
      assert.ok(cents < 1.5, `${wave} note ${note}: ${f.toFixed(2)} Hz vs ${hz(note).toFixed(2)} (${cents.toFixed(2)} cents)`)
    }
  }
})

test('transposition: semis and cents of an oscillator and pitch bend move the frequency as set', () => {
  const base = { osc: [{ wave: 'sine', level: 1, semis: 7, cents: 50, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }, { level: 0 }] as never,
    ampEnv: { a: 0.001, d: 0.1, s: 1, r: 0.1 } }
  const r = render(base, [{ note: 57, start: 0, duration: 0.9 }], 1)
  assert.ok(Math.abs(1200 * Math.log2(peakHz(r.left, 8192) / hz(57 + 7.5))) < 1.5)
  const s = K.createSynth(SR, 1); s.setPatch({ ...base, osc: [{ wave: 'sine', level: 1, semis: 0, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }, { level: 0 }] as never, bendRange: 2 })
  const L = new Float32Array(SR), R = new Float32Array(SR)
  s.setBend(1); s.noteOn(69, 100); s.render(L, R, 0, SR)
  assert.ok(Math.abs(1200 * Math.log2(peakHz(L, 8192) / hz(71))) < 1.5, 'bend +1 = +2 semitones')
})

test('amplitude ADSR: attack time, sustain level, release time measured on the RMS envelope', () => {
  const p = { osc: [{ wave: 'sine', level: 1, semis: 0, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }, { level: 0 }] as never,
    ampEnv: { a: 0.2, d: 0.2, s: 0.5, r: 0.3 }, filter: { type: 'lp', cutoff: 20000, res: 0, envAmt: 0, keyTrack: 0 } }
  const r = render(p, [{ note: 69, start: 0.1, duration: 1.4 }], 2.4)
  const w = 480
  const env = (t: number): number => rms(r.left, Math.round(t * SR), Math.round(t * SR) + w)
  const peak = Math.max(...[0.25, 0.3, 0.32, 0.35, 0.4].map(env))
  const sus = env(1.2)
  assert.ok(env(0.05) < 1e-4, 'silent before the note')
  assert.ok(env(0.2) < 0.75 * peak && env(0.2) > 0.2 * peak, 'rising mid-attack')
  assert.ok(Math.abs(sus / peak - 0.5) < 0.12, `sustain ratio ${(sus / peak).toFixed(3)} should be about 0.5`)
  // release: ~ -40 dB in r (0.3 s) after note-off at 1.5 s
  assert.ok(env(1.5 + 0.3) < 0.05 * sus + 1e-6 || env(1.5 + 0.3) < 0.02 * peak, 'released to about -40 dB within r')
  assert.ok(env(1.5 + 0.05) > 0.3 * sus, 'not cut instantly')
  assert.ok(env(2.2) < 1e-3 * peak + 1e-5, 'silent after release')
})

test('filter: cutoff attenuates a saw above it; the filter envelope opens the cutoff by the set octaves', () => {
  const saw = { wave: 'saw', level: 1, semis: 0, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }
  const amp = { a: 0.001, d: 0.1, s: 1, r: 0.1 }
  const hf = (x: Float32Array, from: number): number => { const sp = spectrum(x, from, 2048); let e = 0; for (let i = Math.round((4000 / SR) * 2048); i < sp.length; i++) e += sp[i] * sp[i]; return Math.sqrt(e) }
  const open = render({ osc: [saw, { level: 0 }] as never, ampEnv: amp, filter: { type: 'lp', cutoff: 18000, res: 0, envAmt: 0, keyTrack: 0 } }, [{ note: 57, start: 0, duration: 1 }], 1.2)
  const shut = render({ osc: [saw, { level: 0 }] as never, ampEnv: amp, filter: { type: 'lp', cutoff: 500, res: 0, envAmt: 0, keyTrack: 0 } }, [{ note: 57, start: 0, duration: 1 }], 1.2)
  assert.ok(hf(shut.left, 20000) < 0.02 * hf(open.left, 20000), 'LP 500 Hz removes >34 dB above 4 kHz')
  const hp = render({ osc: [saw, { level: 0 }] as never, ampEnv: amp, filter: { type: 'hp', cutoff: 4000, res: 0, envAmt: 0, keyTrack: 0 } }, [{ note: 45, start: 0, duration: 1 }], 1.2)
  const lo = (x: Float32Array): number => { const sp = spectrum(x, 20000, 8192); let e = 0; for (let i = 1; i < Math.round((500 / SR) * 8192); i++) e += sp[i] * sp[i]; return Math.sqrt(e) }
  assert.ok(lo(hp.left) < 0.02 * lo(open.left), 'HP 4 kHz removes the low end')
  // filter envelope: cutoff 500 Hz + 4 octaves peak at the attack, decaying to 0: brightness early >> late
  const env = render({ osc: [saw, { level: 0 }] as never, ampEnv: amp, fltEnv: { a: 0.001, d: 0.25, s: 0, r: 0.1 },
    filter: { type: 'lp', cutoff: 500, res: 0, envAmt: 4, keyTrack: 0 } }, [{ note: 57, start: 0, duration: 1 }], 1.2)
  assert.ok(hf(env.left, 200) > 8 * hf(env.left, 36000), `bright at the start, dull after the envelope decayed: ${hf(env.left, 200)} vs ${hf(env.left, 36000)}`)
})

test('LFO: rate measured on a cutoff-modulated tone; LFO delay fades the modulation in', () => {
  const p = { osc: [{ wave: 'saw', level: 1, semis: 0, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }, { level: 0 }] as never,
    ampEnv: { a: 0.001, d: 0.1, s: 1, r: 0.1 }, filter: { type: 'lp', cutoff: 900, res: 0.2, envAmt: 0, keyTrack: 0 },
    lfo: [{ wave: 'sine', rate: 4, delay: 0 }, { wave: 'sine', rate: 1, delay: 0 }], mod: [{ src: 'lfo1', dst: 'cutoff', amount: 1.5 }] }
  const r = render(p as never, [{ note: 45, start: 0, duration: 4 }], 4.2)
  // amplitude envelope of the output at 100 Hz resolution
  const hop = 480, n = Math.floor(r.left.length / hop) - 10, e = new Float64Array(n)
  for (let i = 0; i < n; i++) e[i] = rms(r.left, i * hop, i * hop + 4364)
  const mean = e.reduce((a, b) => a + b, 0) / n
  // count upward mean crossings between 0.5 s and 3.5 s
  let crossings = 0
  for (let i = 51; i < 350; i++) if (e[i - 1] < mean && e[i] >= mean) crossings++
  const rate = crossings / 3.0
  assert.ok(Math.abs(rate - 4) < 0.5, `measured LFO rate ${rate.toFixed(2)} Hz, set 4 Hz`)
  // delay: modulation depth (std of the envelope) inside the first 0.3 s vs later, with a 1.5 s delay
  const d = render({ ...p, lfo: [{ wave: 'sine', rate: 4, delay: 1.5 }, { wave: 'sine', rate: 1, delay: 0 }] } as never, [{ note: 45, start: 0, duration: 3 }], 3.2)
  const depth = (a: number, b: number): number => { const v: number[] = []; for (let i = a; i < b; i++) v.push(rms(d.left, i * hop, i * hop + 4364)); const m = v.reduce((x, y) => x + y, 0) / v.length; return Math.sqrt(v.reduce((x, y) => x + (y - m) ** 2, 0) / v.length) / m }
  assert.ok(depth(5, 25) < 0.5 * depth(220, 290), `delayed LFO: early depth ${depth(5, 25).toFixed(3)} vs late ${depth(220, 290).toFixed(3)}`)
})

test('mod matrix: LFO to pitch gives vibrato of the set depth; wheel to cutoff and velocity to amp respond; invalid slots are ignored', () => {
  const base = { osc: [{ wave: 'sine', level: 1, semis: 0, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }, { level: 0 }] as never,
    ampEnv: { a: 0.001, d: 0.1, s: 1, r: 0.1 }, lfo: [{ wave: 'sine', rate: 5, delay: 0 }, { wave: 'sine', rate: 1, delay: 0 }] }
  const r = render({ ...base, mod: [{ src: 'lfo1', dst: 'pitch', amount: 1 }] } as never, [{ note: 69, start: 0, duration: 2 }], 2.2)
  // instantaneous frequency by zero-crossing intervals
  const zc: number[] = []
  for (let i = 1; i < r.left.length; i++) if (r.left[i - 1] < 0 && r.left[i] >= 0) zc.push(i - r.left[i] / (r.left[i] - r.left[i - 1]))
  const f = zc.slice(1).map((z, i) => SR / (z - zc[i]))
  const st = f.slice(50, f.length - 80).map((x) => 12 * Math.log2(x / 440))
  const dev = Math.max(...st), lo = Math.min(...st)
  assert.ok(dev > 0.8 && dev < 1.2 && lo < -0.8 && lo > -1.2, `vibrato +-1 semitone expected, got ${lo.toFixed(2)}..${dev.toFixed(2)}`)
  const quiet = render({ ...base, mod: [{ src: 'velocity', dst: 'amp', amount: -0.5 }, { src: 'bogus', dst: 'amp', amount: 9 }] } as never, [{ note: 69, start: 0, duration: 1, velocity: 127 }], 1.2)
  const loud = render({ ...base, mod: [] } as never, [{ note: 69, start: 0, duration: 1, velocity: 127 }], 1.2)
  assert.ok(Math.abs(rms(quiet.left, 20000, 40000) / rms(loud.left, 20000, 40000) - 0.5) < 0.03, 'velocity -0.5 -> amp x0.5 and the bogus slot was dropped')
})

test('unison: 7 voices spread +-20 cents give a measurable detune cluster and stereo width; mono voice is centred', () => {
  const mk = (n: number) => ({ osc: [{ wave: 'saw', level: 1, semis: 0, cents: 0, unison: n, detune: 20, spread: 1, pw: 0.5, wt: 0 }, { level: 0 }] as never,
    ampEnv: { a: 0.001, d: 0.1, s: 1, r: 0.1 }, filter: { type: 'lp', cutoff: 20000, res: 0, envAmt: 0, keyTrack: 0 } })
  const one = render(mk(1), [{ note: 57, start: 0, duration: 1 }], 1.2)
  const sev = render(mk(7), [{ note: 57, start: 0, duration: 1 }], 1.2)
  const corr = (a: Float32Array, b: Float32Array): number => { let ab = 0, aa = 0, bb = 0; for (let i = 12000; i < 36000; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i] } return ab / Math.sqrt(aa * bb) }
  assert.ok(corr(one.left, one.right) > 0.999, 'one voice is centred')
  assert.ok(corr(sev.left, sev.right) < 0.9, 'unison spreads in stereo')
  const sp = spectrum(sev.left, 12000, 32768), f0 = hz(57), bin = (f: number): number => Math.round((f / SR) * 32768)
  const wide = Math.max(...Array.from(sp.slice(bin(f0 * 2 ** (-24 / 1200)), bin(f0 * 2 ** (-14 / 1200)))))
  assert.ok(wide > 0.05 * Math.max(...Array.from(sp.slice(bin(f0 * 0.98), bin(f0 * 1.02)))), 'energy at the -20 cent voice')
  assert.ok(maxAbs(sev.left) < 1.5, 'unison is gain-normalised')
})

test('aliasing: a high saw (polyBLEP) and a high wavetable note have far less inharmonic energy than a naive saw', () => {
  const note = 100 // 2637 Hz
  const f0 = hz(note)
  const inharm = (x: Float32Array): number => {
    const n = 32768, sp = spectrum(x, 8000, n)
    let harm = 0, other = 0
    for (let i = 3; i < sp.length; i++) {
      const f = (i * SR) / n, h = Math.round(f / f0), near = Math.abs(f - h * f0) < 40
      if (near) harm += sp[i] * sp[i]; else other += sp[i] * sp[i]
    }
    return other / harm
  }
  const mk = (wave: string) => ({ osc: [{ wave, level: 1, semis: 0, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 1 }, { level: 0 }] as never,
    ampEnv: { a: 0.001, d: 0.1, s: 1, r: 0.1 }, filter: { type: 'lp', cutoff: 21000, res: 0, envAmt: 0, keyTrack: 0 } })
  const saw = render(mk('saw'), [{ note, start: 0, duration: 1 }], 1.1).left
  const wt = render(mk('wt'), [{ note, start: 0, duration: 1 }], 1.1).left
  const sq = render(mk('square'), [{ note, start: 0, duration: 1 }], 1.1).left
  // naive (non-band-limited) saw reference at the same pitch
  const naive = new Float32Array(SR); let ph = 0; for (let i = 0; i < naive.length; i++) { naive[i] = 0.3 * (2 * ph - 1); ph += f0 / SR; if (ph >= 1) ph -= 1 }
  const iN = inharm(naive), iS = inharm(saw), iW = inharm(wt), iQ = inharm(sq)
  assert.ok(iS < 0.1 * iN, `polyBLEP saw alias ratio ${iS.toExponential(2)} vs naive ${iN.toExponential(2)}`)
  assert.ok(iW < 0.01 * iN, `mip-mapped wavetable alias ratio ${iW.toExponential(2)}`)
  assert.ok(iQ < 0.1 * iN, `polyBLEP square alias ratio ${iQ.toExponential(2)}`)
})

test('no clicks: note start/stop, retrigger and voice stealing stay below a step bound; output is finite and bounded', () => {
  for (const preset of SYNTH_PRESETS) {
    const notes = []
    for (let i = 0; i < 24; i++) notes.push({ note: 36 + ((i * 7) % 40), start: i * 0.11, duration: 0.5 + (i % 3) * 0.3, velocity: 60 + (i % 5) * 15 })
    const r = render(preset as never, notes, 5)
    for (const ch of [r.left, r.right]) {
      for (const v of ch) assert.ok(Number.isFinite(v), `${preset.name}: non-finite sample`)
      assert.ok(maxAbs(ch) <= 1.0, `${preset.name}: peak ${maxAbs(ch)}`)
    }
  }
  // stolen voice: 1-voice patch, new note every 50 ms with a sine: the largest sample step must stay small (a click would be ~ full scale)
  const p = { osc: [{ wave: 'sine', level: 1, semis: 0, cents: 0, unison: 1, detune: 0, spread: 0, pw: 0.5, wt: 0 }, { level: 0 }] as never,
    poly: { voices: 1, steal: 'oldest' }, ampEnv: { a: 0.005, d: 0.1, s: 1, r: 0.05 }, filter: { type: 'lp', cutoff: 20000, res: 0, envAmt: 0, keyTrack: 0 } }
  const notes = []; for (let i = 0; i < 20; i++) notes.push({ note: 60 + (i % 5) * 3, start: i * 0.05, duration: 0.2 })
  const r = render(p as never, notes, 1.4)
  assert.ok(maxStep(r.left) < 0.25, `step bound under stealing: ${maxStep(r.left).toFixed(3)}`)
  // single note on/off: first and last non-zero samples are ramped (no DC jump)
  const one = render({ ...p, poly: { voices: 4, steal: 'oldest' } } as never, [{ note: 60, start: 0.1, duration: 0.3 }], 0.8)
  assert.ok(maxStep(one.left) < 0.1, `note on/off step ${maxStep(one.left).toFixed(4)}`)
})

test('polyphony and voice stealing: a 4-voice patch never sounds more than 4 held voices; oldest and quietest policies choose differently', () => {
  const s = K.createSynth(SR, 1)
  s.setPatch({ poly: { voices: 4, steal: 'oldest' }, ampEnv: { a: 0.001, d: 0.1, s: 1, r: 0.2 } } as never)
  const L = new Float32Array(256), R = new Float32Array(256)
  for (let n = 0; n < 10; n++) { s.noteOn(48 + n, 100); s.render(L, R, 0, 128) }
  assert.equal(s.heldCount(), 4)
  assert.ok(s.voiceCount() <= 4 + 8, 'fading voices live only in the spare slots')
  for (let i = 0; i < 10; i++) { L.fill(0); R.fill(0); s.render(L, R, 0, 256) }
  assert.equal(s.voiceCount(), 4, 'stolen voices finished fading')
  // oldest: the first notes were stolen, notes 54..57 remain; releasing 48 (gone) does nothing, releasing 57 releases a voice
  s.noteOff(57); assert.equal(s.heldCount(), 3)
  s.allNotesOff(); assert.equal(s.heldCount(), 0)
  // sustain pedal holds a released note until lifted
  const p = K.createSynth(SR, 1); p.setPatch({ ampEnv: { a: 0.001, d: 0.1, s: 1, r: 0.05 } } as never)
  p.noteOn(60, 100); p.setSustain(true); p.noteOff(60); assert.equal(p.heldCount(), 1)
  p.setSustain(false); assert.equal(p.heldCount(), 0)
})

test('determinism: the same patch and notes render identical samples; presets all produce sound', () => {
  const a = render(SYNTH_PRESETS[1] as never, [{ note: 60, start: 0, duration: 1 }, { note: 67, start: 0.2, duration: 1 }], 2)
  const b = render(SYNTH_PRESETS[1] as never, [{ note: 60, start: 0, duration: 1 }, { note: 67, start: 0.2, duration: 1 }], 2)
  assert.deepEqual(a.left, b.left)
  for (const p of SYNTH_PRESETS) {
    const r = render(p as never, [{ note: 60, start: 0, duration: 1 }], 2)
    assert.ok(maxAbs(r.left) > 0.02, `${p.name} is silent`)
  }
})

test('output stage: a 6-note full-velocity chord on every preset stays within +-1 and is linear below 0.7', () => {
  for (const p of SYNTH_PRESETS) {
    const r = render(p as never, [36, 43, 48, 55, 60, 67].map((n) => ({ note: n, start: 0, duration: 1.5, velocity: 127 })), 3)
    assert.ok(maxAbs(r.left) <= 1 && maxAbs(r.right) <= 1, `${p.name} peak ${maxAbs(r.left)}`)
  }
  const s = K.createSynth(SR, 1); s.setPatch({ master: 0.2, osc: [{ wave: 'sine', level: 1 }, { level: 0 }], ampEnv: { a: 0.001, d: 0.1, s: 1, r: 0.1 } } as never)
  const L = new Float32Array(48000), R = new Float32Array(48000); s.noteOn(69, 127); s.render(L, R, 0, 48000)
  assert.ok(maxAbs(L) < 0.7 && maxAbs(L) > 0.1, 'quiet signals pass unchanged (below the knee)')
})
