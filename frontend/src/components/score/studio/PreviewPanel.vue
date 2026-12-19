<script setup lang="ts">
// Preview of the scored video: renders the fast 24 kHz preview mix (no export), plays it against the project video
// (the video is the clock; the music is scheduled on the audio clock and re-aligned only when a presented frame is more than 30 ms away), lets the user hear the original
// video audio (dialogue) together with the music, and draws the preview waveform with the dialogue regions so the ducking
// is visible and measured. Every number shown is measured in this browser from the preview file the backend rendered.
import { computed, onBeforeUnmount, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import * as api from '../../../api/videoScore'
import type { DialogueRegion } from '../../../api/videoScore'
import { driftStats, duckingLevels, envelope } from './previewMath'
import { BTN, BTN_PRIMARY, CARD, FOCUS } from './studioUi'
import { US } from './studioMath'

const props = defineProps<{ projectId: string; video: HTMLVideoElement | null; dialogue: DialogueRegion[]; durationUs: number; hasTakes: boolean; busy: boolean }>()
const { t } = useI18n()
const SEEK_MS = 30 // an offset above this (measured at a presented frame) re-schedules the music source
const state = ref<'idle' | 'rendering' | 'ready' | 'failed'>('idle')
const errorText = ref('')
const renderMs = ref<number | null>(null)
const withDialogue = ref(false)
const playing = ref(false)
const canvas = ref<HTMLCanvasElement | null>(null)
const levels = ref<{ insideDb: number | null; outsideDb: number | null; depthDb: number | null } | null>(null)
const drift = ref({ n: 0, maxAbsMs: 0, meanAbsMs: 0, p95AbsMs: 0 })
const env = ref<number[]>([])
let samples: number[] = []
let wasMuted = false

const fmtDb = (v: number | null) => (v === null ? '-' : t('scoreStudio2.preview.db', { v: v.toFixed(1) }))
const canPlay = computed(() => state.value === 'ready' && !!props.video)

async function renderPreview() {
  state.value = 'rendering'; errorText.value = ''; levels.value = null; renderMs.value = null
  const t0 = performance.now()
  try {
    const { job_id } = await api.render(props.projectId, { preview: true, quality: 'draft' })
    for (let i = 0; i < 600; i++) {
      const j = await api.getJob(job_id)
      if (j.status === 'done') break
      if (j.status === 'failed' || j.status === 'cancelled') throw new Error(j.error?.message || j.error?.code || j.status)
      await new Promise((r) => setTimeout(r, 250))
    }
    renderMs.value = Math.round(performance.now() - t0)
    await loadWave()
    state.value = 'ready'
  } catch (e) {
    state.value = 'failed'
    errorText.value = e instanceof Error ? e.message : String(e)
  }
}
let actx: AudioContext | null = null
let buf: AudioBuffer | null = null
async function loadWave() {
  const bytes = await api.previewBytes(props.projectId)
  actx ??= new AudioContext()
  buf = await actx.decodeAudioData(bytes)
  const ch = buf.getChannelData(0)
  env.value = envelope(ch, 400)
  levels.value = duckingLevels(ch, buf.sampleRate, props.dialogue)
  requestAnimationFrame(draw)
}
function draw() {
  const c = canvas.value
  if (!c) return
  const g = c.getContext('2d')
  if (!g) return
  const w = c.width, h = c.height
  g.clearRect(0, 0, w, h)
  const style = getComputedStyle(c)
  const dur = props.durationUs || 1
  g.fillStyle = style.getPropertyValue('--vs-region') || 'rgba(128,128,128,.35)'
  for (const r of props.dialogue) g.fillRect((r.start_us / dur) * w, 0, Math.max(1, ((r.end_us - r.start_us) / dur) * w), h)
  g.fillStyle = style.color || '#888'
  const n = env.value.length
  for (let i = 0; i < n; i++) { const a = Math.max(1, env.value[i] * h); g.fillRect((i / n) * w, (h - a) / 2, Math.max(1, w / n), a) }
}
// Playback: the video is the clock. The preview music is an AudioBufferSourceNode scheduled on the audio clock; at every
// presented video frame the offset between the frame's media time (at its display time) and the audio position that is
// being output at that moment is measured; only an offset above SEEK_MS re-schedules the source (no rate change, no pitch change).
let src: AudioBufferSourceNode | null = null
let t0 = 0 // audio-context time at which the preview's position 0 is (or would be) output
let frameHandle = 0
let running = false
const ctxAt = (perfMs: number): number => { const ts = actx!.getOutputTimestamp(); return (ts.contextTime ?? 0) + (perfMs - (ts.performanceTime ?? 0)) / 1000 }
function startSource(atCtx: number, offset: number) {
  src?.stop(); src?.disconnect()
  src = null
  if (!actx || !buf || offset >= buf.duration) return
  src = actx.createBufferSource()
  src.buffer = buf
  src.connect(actx.destination)
  if (offset >= 0) src.start(Math.max(atCtx, actx.currentTime), offset)
  else src.start(atCtx - offset, 0)
  t0 = atCtx - offset
}
let lastFrameAt = 0
const resyncs = ref(0)
const frameCount = ref(0)
let watchdog: ReturnType<typeof setInterval> | null = null
/** One alignment step. meta comes from a presented video frame, or (video off screen, no frame callbacks) from the media clock. */
function align(now: number, meta: { mediaTime: number; presentationTime?: number }) {
  const v = props.video
  if (!running || !v || !actx) return
  const shown = meta.presentationTime ?? now
  if (!src) startSource(ctxAt(shown) + 0.12, meta.mediaTime + 0.12)
  else if (ctxAt(shown) >= t0 + 0.2) {
    const d = (ctxAt(shown) - t0 - meta.mediaTime) * 1000
    samples.push(d)
    drift.value = driftStats(samples)
    if (Math.abs(d) > SEEK_MS) { resyncs.value++; startSource(ctxAt(shown) + 0.05, meta.mediaTime + 0.05) }
  }
  if (v.ended || meta.mediaTime >= props.durationUs / US - 0.05) stop()
}
function onFrame(now: number, meta: { mediaTime: number; presentationTime?: number }) {
  lastFrameAt = performance.now(); frameCount.value++
  align(now, meta)
  if (running) schedule()
}
function schedule() {
  const v = props.video as (HTMLVideoElement & { requestVideoFrameCallback?: (cb: (now: number, m: any) => void) => number }) | null
  if (v?.requestVideoFrameCallback) frameHandle = v.requestVideoFrameCallback(onFrame)
}
async function play() {
  const v = props.video
  if (!v || !actx) return
  if (playing.value) { stop(); return }
  await actx.resume()
  samples = []; resyncs.value = 0; frameCount.value = 0; drift.value = driftStats([])
  wasMuted = v.muted
  v.muted = !withDialogue.value
  v.currentTime = 0
  try {
    running = true; src = null; lastFrameAt = performance.now()
    schedule()
    // a video that is scrolled out of view presents no frames: fall back to the media clock so the music still follows it
    watchdog = setInterval(() => { if (performance.now() - lastFrameAt > 100) align(performance.now(), { mediaTime: v.currentTime }) }, 20)
    await v.play()
    playing.value = true
  } catch { stop(); errorText.value = t('scoreStudio2.preview.playFailed') }
}
function stop() {
  running = false
  const v = props.video as (HTMLVideoElement & { cancelVideoFrameCallback?: (h: number) => void }) | null
  if (watchdog) clearInterval(watchdog)
  watchdog = null
  if (frameHandle) v?.cancelVideoFrameCallback?.(frameHandle)
  frameHandle = 0
  try { src?.stop() } catch { /* already stopped */ }
  src?.disconnect(); src = null
  v?.pause()
  if (v) v.muted = wasMuted
  playing.value = false
}
function toggleDialogue() {
  if (playing.value && props.video) props.video.muted = !withDialogue.value
}
onBeforeUnmount(() => { stop(); void actx?.close() })
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio2.preview.title')" data-testid="preview-panel" :data-render-ms="renderMs ?? ''" :data-max-drift-ms="drift.maxAbsMs.toFixed(1)" :data-drift-samples="drift.n" :data-resyncs="resyncs" :data-video-frames="frameCount" :data-state="state">
    <h3 class="text-sm font-semibold">{{ t('scoreStudio2.preview.title') }}</h3>
    <p class="text-xs text-text-dim">{{ t('scoreStudio2.preview.hint') }}</p>
    <div class="flex flex-wrap items-center gap-2">
      <button type="button" :class="BTN_PRIMARY" :disabled="busy || !hasTakes || state === 'rendering'" data-testid="preview-render" @click="renderPreview">{{ state === 'rendering' ? t('scoreStudio2.preview.rendering') : t('scoreStudio2.preview.render') }}</button>
      <button type="button" :class="BTN" :disabled="!canPlay" :aria-pressed="playing" data-testid="preview-play" @click="play">{{ playing ? t('scoreStudio2.preview.stop') : t('scoreStudio2.preview.play') }}</button>
      <label class="flex items-center gap-2 text-sm"><input v-model="withDialogue" type="checkbox" class="h-4 w-4" :class="FOCUS" data-testid="preview-dialogue" @change="toggleDialogue" />{{ t('scoreStudio2.preview.dialogue') }}</label>
    </div>
    <p v-if="!hasTakes" class="text-xs text-text-dim">{{ t('scoreStudio2.preview.needTakes') }}</p>
    <p v-if="state === 'failed'" role="alert" class="text-sm text-status-failed">{{ t('scoreStudio2.preview.failed') }} <span class="text-text-dim">{{ errorText }}</span></p>
    <p v-else-if="errorText" role="alert" class="text-sm text-status-failed">{{ errorText }}</p>
    <div v-if="state === 'ready'" class="space-y-2">
      <canvas ref="canvas" width="800" height="64" class="h-16 w-full rounded-lg bg-panel-2 text-text-dim" role="img" :aria-label="t('scoreStudio2.preview.waveAlt')" data-testid="preview-wave" />
      <dl class="grid grid-cols-2 gap-x-3 gap-y-1 text-xs sm:grid-cols-4">
        <div><dt class="text-text-dim">{{ t('scoreStudio2.preview.renderTime') }}</dt><dd data-testid="preview-render-s">{{ t('scoreStudio2.preview.seconds', { v: ((renderMs ?? 0) / 1000).toFixed(1) }) }}</dd></div>
        <div v-if="dialogue.length"><dt class="text-text-dim">{{ t('scoreStudio2.preview.levelInside') }}</dt><dd data-testid="preview-inside">{{ fmtDb(levels?.insideDb ?? null) }}</dd></div>
        <div v-if="dialogue.length"><dt class="text-text-dim">{{ t('scoreStudio2.preview.levelOutside') }}</dt><dd data-testid="preview-outside">{{ fmtDb(levels?.outsideDb ?? null) }}</dd></div>
        <div v-if="dialogue.length"><dt class="text-text-dim">{{ t('scoreStudio2.preview.duckDepth') }}</dt><dd data-testid="preview-depth">{{ fmtDb(levels?.depthDb ?? null) }}</dd></div>
        <div><dt class="text-text-dim">{{ t('scoreStudio2.preview.drift') }}</dt><dd data-testid="preview-drift">{{ drift.n ? t('scoreStudio2.preview.driftValue', { max: drift.maxAbsMs.toFixed(0), p95: drift.p95AbsMs.toFixed(0) }) : '-' }}</dd></div>
      </dl>
      <p v-if="!dialogue.length" class="text-xs text-text-dim">{{ t('scoreStudio2.preview.noDialogue') }}</p>
    </div>
  </section>
</template>
