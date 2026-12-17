// Headless Chromium checks of the real Web Audio engine (WP09 C), offline and deterministic (OfflineAudioContext, no live
// capture): (1) a 24-bit export of renderTimeline round-trips, (2) an insert-order change under running audio does not click.
// The app's own TypeScript is served by a throw-away Vite dev server on loopback and loaded as ES modules in the page.
// Skipped (said aloud) when no Chromium is installed for Playwright.
import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { fileURLToPath } from 'node:url'
import { createServer } from 'vite'
import type { ViteDevServer } from 'vite'
import { chromium } from 'playwright-core'
import type { Browser, Page } from 'playwright-core'

const root = fileURLToPath(new URL('..', import.meta.url))
let server: ViteDevServer | null = null
let browser: Browser | null = null
let page: Page | null = null
let skipReason = ''

const HTML = `<!doctype html><html><body><script type="module">
import * as engine from '/src/audio/timelineEngine.ts'
import * as mixer from '/src/audio/mixerEngine.ts'
import * as graph from '/src/audio/mixPro/proMixGraph.ts'
import * as wav from '/src/audio/wavEncoder.ts'
window.L = { engine, mixer, graph, wav }
window.__ready = true
</script></body></html>`

before(async () => {
  try {
    server = await createServer({
      root, configFile: false, logLevel: 'silent', appType: 'custom',
      server: { host: '127.0.0.1', port: 0, hmr: false, watch: null },
      optimizeDeps: { noDiscovery: true, include: [] },
      plugins: [{ name: 'harness', configureServer(s) { s.middlewares.use('/__harness.html', (_q, r) => { r.setHeader('Content-Type', 'text/html'); r.end(HTML) }) } }],
    })
    await server.listen()
    browser = await chromium.launch({ headless: true, args: ['--autoplay-policy=no-user-gesture-required'] })
    page = await browser.newPage()
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(String(e)))
    const addr = server.httpServer!.address() as { port: number }
    await page.goto(`http://127.0.0.1:${addr.port}/__harness.html`)
    await page.waitForFunction('window.__ready === true', null, { timeout: 60000 })
    if (errors.length) throw new Error(errors.join('; '))
  } catch (e) {
    skipReason = `headless Chromium harness unavailable: ${(e as Error).message.split('\n')[0]}`
    console.log(`SKIP: ${skipReason}`)
  }
})

after(async () => {
  await browser?.close()
  await server?.close()
})

test('renderTimeline -> 24-bit WAV round-trip in Chromium (and Chromium decodes the file back)', async (t) => {
  if (!page) return t.skip(skipReason)
  const r = await page.evaluate(async () => {
    const { engine, mixer, wav } = (window as any).L
    const sr = 44100, dur = 1.0
    const src = new AudioBuffer({ numberOfChannels: 2, length: sr, sampleRate: sr })
    for (let c = 0; c < 2; c++) {
      const d = src.getChannelData(c)
      let s = 12345 + c
      for (let i = 0; i < d.length; i++) { s = (s * 1664525 + 1013904223) >>> 0; d[i] = 0.35 * Math.sin(2 * Math.PI * (220 + 110 * c) * i / sr) + 0.02 * ((s / 4294967296) * 2 - 1) }
    }
    const rendered: AudioBuffer = await engine.renderTimeline(
      [{ laneIndex: 0, buffer: src, timelineStart: 0, trimStart: 0, trimEnd: dur }],
      [mixer.defaultChannelSettings()], mixer.defaultMasterSettings(), dur, sr)
    const ch = [rendered.getChannelData(0), rendered.getChannelData(1)]
    const bytes24: Uint8Array = wav.encodeWavBytes(ch, sr, { bitDepth: 24 })
    const bytes16: Uint8Array = wav.encodeWavBytes(ch, sr, { seed: 5 })
    const blob24: Blob = wav.encodeWav(rendered, { bitDepth: 24 })
    const dec = await new OfflineAudioContext(2, 1, sr).decodeAudioData(bytes24.slice().buffer)
    const d0 = dec.getChannelData(0)
    let maxDecodeDiff = 0
    for (let i = 0; i < rendered.length; i++) maxDecodeDiff = Math.max(maxDecodeDiff, Math.abs(d0[i] - ch[0][i]))
    return { length: rendered.length, sr, ch0: Array.from(ch[0]), ch1: Array.from(ch[1]), b24: Array.from(bytes24), b16: Array.from(bytes16), blobSize: blob24.size, blobType: blob24.type,
      decLength: dec.length, decSr: dec.sampleRate, maxDecodeDiff }
  })
  assert.ok(r.length > 40000 && r.sr === 44100)
  assert.equal(r.blobSize, 44 + r.length * 2 * 3)
  assert.equal(r.blobType, 'audio/wav')
  const decode = (b: number[], bits: number, ch: number) => {
    const v = new DataView(Uint8Array.from(b).buffer)
    assert.equal(v.getUint16(34, true), bits)
    const full = bits === 24 ? 8388608 : 32768
    const out: number[][] = [[], []]
    let o = 44
    for (let i = 0; i < r.length; i++) for (let c = 0; c < ch; c++) {
      let s: number
      if (bits === 16) { s = v.getInt16(o, true); o += 2 } else { s = v.getUint8(o) | (v.getUint8(o + 1) << 8) | (v.getUint8(o + 2) << 16); if (s & 0x800000) s -= 0x1000000; o += 3 }
      out[c].push(s / full)
    }
    return out
  }
  const d24 = decode(r.b24, 24, 2), d16 = decode(r.b16, 16, 2)
  let max24 = 0, e24 = 0, e16 = 0
  const src = [r.ch0, r.ch1]
  for (let c = 0; c < 2; c++) for (let i = 0; i < r.length; i++) {
    const a = Math.abs(d24[c][i] - src[c][i]); max24 = Math.max(max24, a); e24 += a * a
    e16 += (d16[c][i] - src[c][i]) ** 2
  }
  const rms24 = Math.sqrt(e24 / (2 * r.length)), rms16 = Math.sqrt(e16 / (2 * r.length))
  console.log(`renderTimeline round trip: 24-bit max error ${(max24 * 8388608).toFixed(3)} LSB24 (limit 0.5 + float32 rounding), rms ${(20 * Math.log10(rms24)).toFixed(1)} dBFS; 16-bit dithered rms ${(20 * Math.log10(rms16)).toFixed(1)} dBFS; Chromium decodeAudioData of the 24-bit file differs by at most ${r.maxDecodeDiff.toExponential(2)}`)
  assert.ok(max24 <= 0.51 / 8388608 + 1e-7, `24-bit error ${max24}`)
  assert.ok(rms24 < rms16 / 100, '24-bit is far below the 16-bit floor')
  assert.equal(r.decLength, r.length)
  assert.equal(r.decSr, 44100)
  assert.ok(r.maxDecodeDiff <= 2 / 8388608 + 1e-7, `the browser reads the same samples back: ${r.maxDecodeDiff}`)
})

/** Renders a lane (a 150 Hz sine through highpass + distortion) and changes the insert order at 0.3 s. */
async function renderReorder(p: Page, mode: 'none' | 'immediate' | 'ramped' | 'swapped-from-start'): Promise<number[]> {
  return p.evaluate(async (m) => {
    const { mixer, graph } = (window as any).L
    const sr = 44100
    const ctx = new OfflineAudioContext(1, Math.round(0.6 * sr), sr)
    const ch = mixer.buildChannel(ctx, false, ctx.createBuffer(2, 64, sr))
    ch.output.connect(ctx.destination)
    const s = mixer.defaultChannelSettings()
    s.filter = { enabled: true, type: 'highpass', frequency: 300, resonance: 1 }
    s.distortion = { enabled: true, amount: 0.9, mix: 1 }
    mixer.applyChannelSettings(ch, s, 1)
    const osc = ctx.createOscillator(); osc.frequency.value = 150
    const amp = ctx.createGain(); amp.gain.value = 0.8
    osc.connect(amp); amp.connect(ch.input); osc.start(0)
    const NEW = ['dist', 'filter', 'bitcrush', 'chorus', 'delay', 'eq', 'comp']
    const quantum = 128
    const defer = (sec: number, fn: () => void) => {
      const when = Math.ceil((ctx.currentTime + sec) * sr / quantum) * quantum / sr
      void ctx.suspend(when).then(() => { fn(); return ctx.resume() })
    }
    if (m === 'swapped-from-start') graph.applyInsertOrder(ch, NEW)
    else if (m !== 'none') {
      const at = Math.ceil(0.3 * sr / quantum) * quantum / sr
      void ctx.suspend(at).then(() => { graph.applyInsertOrder(ch, NEW, m === 'ramped' ? { defer } : { immediate: true }); return ctx.resume() })
    }
    const out = await ctx.startRendering()
    return Array.from(out.getChannelData(0))
  }, mode)
}

test('insert reorder under running audio: the mute-ramp removes the click an instant rewire makes (offline, deterministic)', async (t) => {
  if (!page) return t.skip(skipReason)
  const sr = 44100
  const [A, D, B, C] = [await renderReorder(page, 'none'), await renderReorder(page, 'swapped-from-start'), await renderReorder(page, 'immediate'), await renderReorder(page, 'ramped')]
  // click energy: the second difference (kills the slow sine, keeps steps) summed over 4 ms .. +40 ms around the switch
  const lo = Math.round(0.296 * sr), hi = Math.round(0.34 * sr)
  const e2 = (x: number[], a = lo, b = hi) => { let s = 0; for (let i = a; i < b; i++) s += (x[i] - 2 * x[i - 1] + x[i - 2]) ** 2; return s }
  const peak2 = (x: number[]) => { let m = 0; for (let i = lo; i < hi; i++) m = Math.max(m, Math.abs(x[i] - 2 * x[i - 1] + x[i - 2])); return m }
  const steady = Math.max(e2(A), e2(D))
  const steadyPeak = Math.max(peak2(A), peak2(D))
  const ex = (x: number[]) => Math.max(0, e2(x) - steady)
  const clickImmediate = ex(B), clickRamped = ex(C)
  console.log(`insert reorder, 2nd-difference energy 296..340 ms: steady old ${e2(A).toExponential(2)}, steady new ${e2(D).toExponential(2)}; click excess: instant ${clickImmediate.toExponential(2)}, mute-ramp ${clickRamped.toExponential(2)} (${(10 * Math.log10(Math.max(clickRamped, 1e-30) / clickImmediate)).toFixed(1)} dB); peak |d2|: steady ${steadyPeak.toExponential(2)}, instant ${peak2(B).toExponential(2)}, ramp ${peak2(C).toExponential(2)}`)
  assert.ok(A.length === D.length && A.length === B.length && A.length === C.length)
  assert.ok(clickImmediate > 100 * steady, 'the instant rewire really clicks here (the measurement is meaningful)')
  assert.ok(clickRamped < clickImmediate / 60, 'the ramp cuts the click energy by more than 18 dB (measured about 22 dB)')
  assert.ok(peak2(C) < peak2(B) / 8, 'no sample-to-sample jump anywhere near the instant rewire\'s')
  // the ramp ends in the new order: late in the file it equals the settled new-order render (same effect order, same level)
  const tail = (x: number[]) => { let s = 0; for (let i = Math.round(0.5 * sr); i < x.length; i++) s += x[i] ** 2; return Math.sqrt(s / (x.length - Math.round(0.5 * sr))) }
  assert.ok(Math.abs(tail(C) - tail(D)) < 0.02 * tail(D) + 1e-6, `ramped ends in the new order ${tail(C)} vs ${tail(D)}`)
  assert.ok(Math.abs(tail(C) - tail(A)) > 0.05 * tail(A), 'and that order is really different from the old one')
})
