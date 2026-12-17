/**
 * The live synthesizer: loads the kernel as an AudioWorklet from a Blob URL (no extra file, nothing leaves the page),
 * sends it notes / patch / controller messages, and can bounce a phrase offline with the very same kernel.
 * One instance per page (the worklet node is kept on the shared audio context).
 */
import { ref, shallowRef } from 'vue'
import { getSharedAudioCtx } from './audioPlayback'
import { SYNTH_PROCESSOR_NAME, loadSynth, synthWorkletSource } from '../audio/synth/synthEngine'
import type { SynthNote, SynthPatch } from '../audio/synth/synthEngine'
import { SYNTH_PRESETS } from '../audio/synth/synthPresets'
import { useMidiInput } from './useMidiInput'

let node: AudioWorkletNode | null = null
let loading: Promise<AudioWorkletNode> | null = null

async function ensureNode(): Promise<AudioWorkletNode> {
  if (node) return node
  if (!loading) {
    loading = (async () => {
      const ctx = getSharedAudioCtx()
      if (!ctx.audioWorklet) throw new Error('AudioWorklet unavailable')
      const url = URL.createObjectURL(new Blob([synthWorkletSource()], { type: 'text/javascript' }))
      try { await ctx.audioWorklet.addModule(url) } finally { URL.revokeObjectURL(url) }
      const n = new AudioWorkletNode(ctx, SYNTH_PROCESSOR_NAME, { numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2] })
      n.connect(ctx.destination)
      node = n
      return n
    })().catch((e) => { loading = null; throw e })
  }
  return loading
}

export function fullPatch(p: Partial<SynthPatch>): SynthPatch {
  const d = loadSynth().defaultPatch()
  return JSON.parse(JSON.stringify({ ...d, ...p, osc: [{ ...d.osc[0], ...(p.osc?.[0] ?? {}) }, { ...d.osc[1], ...(p.osc?.[1] ?? {}) }],
    poly: { ...d.poly, ...(p.poly ?? {}) }, ampEnv: { ...d.ampEnv, ...(p.ampEnv ?? {}) }, fltEnv: { ...d.fltEnv, ...(p.fltEnv ?? {}) },
    filter: { ...d.filter, ...(p.filter ?? {}) }, lfo: [{ ...d.lfo[0], ...(p.lfo?.[0] ?? {}) }, { ...d.lfo[1], ...(p.lfo?.[1] ?? {}) }], mod: p.mod ?? [] })) as SynthPatch
}

export function useSynth() {
  const patch = ref<SynthPatch>(fullPatch(SYNTH_PRESETS[1]))
  const ready = ref(false)
  const failed = ref(false)
  const sounding = ref(0)
  const lastNode = shallowRef<AudioWorkletNode | null>(null)

  async function start(): Promise<boolean> {
    try {
      const ctx = getSharedAudioCtx()
      if (ctx.state === 'suspended') void ctx.resume()
      lastNode.value = await ensureNode()
      ready.value = true; failed.value = false
      send({ type: 'patch', patch: JSON.parse(JSON.stringify(patch.value)) })
      return true
    } catch { failed.value = true; return false }
  }
  function send(m: Record<string, unknown>): void { node?.port.postMessage(m) }
  function pushPatch(): void { send({ type: 'patch', patch: JSON.parse(JSON.stringify(patch.value)) }) }
  function setPreset(name: string): void {
    const p = SYNTH_PRESETS.find((x) => x.name === name)
    if (!p) return
    patch.value = fullPatch(p)
    pushPatch()
  }
  function noteOn(note: number, velocity = 100): void { void start().then((ok) => { if (ok) send({ type: 'on', note, velocity }) }) }
  function noteOff(note: number): void { send({ type: 'off', note }) }
  function panic(): void { send({ type: 'panic' }) }

  const midi = useMidiInput({
    noteOn: (n, v) => noteOn(n, v), noteOff: (n) => noteOff(n),
    pitchBend: (v) => send({ type: 'bend', value: v }), modWheel: (v) => send({ type: 'wheel', value: v }),
    sustain: (d) => send({ type: 'sustain', down: d }),
  })

  /** Bounces a phrase with the same kernel (offline, deterministic) and plays it; resolves at its end. */
  async function playPhrase(notes: SynthNote[], seconds: number): Promise<void> {
    const ctx = getSharedAudioCtx()
    if (ctx.state === 'suspended') await ctx.resume()
    const r = loadSynth().renderNotes(ctx.sampleRate, patch.value, notes, seconds, 1)
    const buf = ctx.createBuffer(2, r.left.length, ctx.sampleRate)
    buf.getChannelData(0).set(r.left); buf.getChannelData(1).set(r.right)
    const src = ctx.createBufferSource()
    src.buffer = buf; src.connect(ctx.destination)
    await new Promise<void>((res) => { src.onended = () => res(); src.start() })
  }
  return { patch, ready, failed, sounding, start, pushPatch, setPreset, noteOn, noteOff, panic, midi, playPhrase }
}
