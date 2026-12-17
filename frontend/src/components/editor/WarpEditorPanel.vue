<script setup lang="ts">
// Warp editor (STU-004): the clip's source audio with its detected hits on top, the place each pinned hit plays at below.
// Double-click a hit to pin it, drag a pin sideways to move where it plays (it snaps to the tempo map's grid, and a part can
// never be stretched past 0.25x-4x), Delete removes it. "Warp hits to grid" pins every hit onto the grid; "Follow the
// project tempo" finds the clip's own tempo so the stretch keeps it in time. Every change is one undo step (editor store).
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useEditorStore } from '../../stores/editor'
import type { Clip, WarpMarker } from '../../audio/timelineTypes'
import { stretchFactor } from '../../audio/timelineTypes'
import { addMarker, onsetSeconds, reversePcm } from '../../audio/clipProcessing'
import { bufferPeaks, PEAK_BLOCK } from '../../audio/waveformPeaks'
import { singleTempoMap, gridLines } from '../../audio/tempoMap'
import {
  estimateBpmFromOnsets, followTempoPatch, moveWarpMarker, removeWarpMarker, snapDst,
  timelineToDst, dstToTimeline, warpSegments, warpToGrid,
} from '../../audio/warpMarkers'

const props = defineProps<{ clip: Clip; bpm: number; source: AudioBuffer | null }>()
const emit = defineEmits<{ close: []; changed: [] }>()
const { t } = useI18n()
const store = useEditorStore()

const W = 760
const ROW = 64
const sf = computed(() => stretchFactor(props.clip, props.bpm) || 1)
const srcLen = computed(() => props.source?.duration ?? 0)
const dstLen = computed(() => srcLen.value * sf.value)
const markers = computed<WarpMarker[]>(() => props.clip.warpMarkers ?? [])
const selected = ref(-1)
const stepBeats = ref(1)
const strength = ref(1)
const note = ref('')
const GRIDS: { v: number; key: string }[] = [{ v: 4, key: 'gridBar' }, { v: 1, key: 'gridBeat' }, { v: 0.5, key: 'grid8' }, { v: 0.25, key: 'grid16' }]

const xSrc = (s: number): number => (srcLen.value > 0 ? (s / srcLen.value) * W : 0)
const xDst = (d: number): number => (dstLen.value > 0 ? (d / dstLen.value) * W : 0)

// ---- waveform of the source ----
const wavePath = computed(() => {
  const b = props.source
  if (!b) return ''
  const pk = bufferPeaks(b)
  const cols = W
  const mid = ROW / 2
  let top = '', bot = ''
  for (let x = 0; x < cols; x++) {
    const i0 = Math.floor((x / cols) * (b.length / PEAK_BLOCK))
    const i1 = Math.max(i0 + 1, Math.floor(((x + 1) / cols) * (b.length / PEAK_BLOCK)))
    let lo = 0, hi = 0
    for (let i = i0; i < i1 && i < pk.max.length; i++) { if (pk.max[i] > hi) hi = pk.max[i]; if (pk.min[i] < lo) lo = pk.min[i] }
    top += `${x === 0 ? 'M' : 'L'}${x},${(mid - hi * mid).toFixed(1)}`
    bot = `L${x},${(mid - lo * mid).toFixed(1)}` + bot
  }
  return top + bot + 'Z'
})

// ---- detected hits (computed after the panel has painted) ----
const onsets = ref<number[]>([])
let alive = true
async function detect(): Promise<void> {
  const b = props.source
  if (!b) { onsets.value = []; return }
  await new Promise((r) => setTimeout(r, 0))
  const ch: Float32Array[] = []
  for (let c = 0; c < Math.min(2, b.numberOfChannels); c++) ch.push(b.getChannelData(c))
  const found = onsetSeconds(props.clip.reversed ? reversePcm(ch) : ch, b.sampleRate)
  if (alive) onsets.value = found.filter((s) => s >= props.clip.trimStart && s <= props.clip.trimEnd)
}
onMounted(() => { void detect() })
onBeforeUnmount(() => { alive = false })
watch(() => [props.source, props.clip.reversed], () => { void detect() })

// ---- where each source second plays, and the grid ----
const map = computed(() => singleTempoMap(props.bpm || 120))
const gridXs = computed(() => {
  if (!dstLen.value) return [] as { x: number; bar: boolean }[]
  const a = dstToTimeline(props.clip, sf.value, 0), z = dstToTimeline(props.clip, sf.value, dstLen.value)
  return gridLines(map.value, a, z, stepBeats.value, 600).map((tl) => ({ x: xDst(timelineToDst(props.clip, sf.value, tl)), bar: Math.abs(tl / ((60 / (props.bpm || 120)) * 4) - Math.round(tl / ((60 / (props.bpm || 120)) * 4))) < 1e-6 }))
})
const segments = computed(() => warpSegments(markers.value, srcLen.value, dstLen.value))
const selRatio = computed(() => (selected.value >= 0 && segments.value[selected.value] ? segments.value[selected.value].ratio : null))

// ---- edits (each one undo step) ----
function put(next: WarpMarker[] | undefined, commit: boolean): void {
  if (next && next.length) store.updateClip(props.clip.id, { warpMarkers: next }, commit)
  else { delete props.clip.warpMarkers; if (commit) store.snapshot(); else store.markDirty() }
  if (commit) emit('changed')
}
function pinOnset(s: number): void {
  if (!srcLen.value) return
  put(addMarker(markers.value, s, sf.value), true)
  selected.value = markers.value.findIndex((m) => Math.abs(m.src - s) < 0.01)
}
function removeSelected(): void {
  if (selected.value < 0) return
  put(removeWarpMarker(markers.value, selected.value), true)
  selected.value = -1
}
function clearAll(): void { put(undefined, true); selected.value = -1 }
function nudge(i: number, deltaSec: number): void {
  const m = markers.value[i]
  if (!m) return
  put(moveWarpMarker(markers.value, i, m.dst + deltaSec, srcLen.value, dstLen.value), true)
}
function toGrid(): void {
  const b = props.source
  if (!b) { note.value = t('warpEditor.needsAudio'); return }
  const mk = warpToGrid({ onsetsSrc: onsets.value, clip: props.clip, sf: sf.value, map: map.value, stepBeats: stepBeats.value, strength: strength.value, srcLen: srcLen.value })
  if (!mk.length) { note.value = t('warpEditor.nothing'); return }
  put(mk, true)
  selected.value = -1
  note.value = t('warpEditor.done', { n: mk.length })
}
function follow(): void {
  const est = estimateBpmFromOnsets(onsets.value.filter((s) => s >= props.clip.trimStart && s <= props.clip.trimEnd))
  if (!est) { note.value = t('warpEditor.followFail'); return }
  // the markers' dst values belong to the old stretch: rescale them with it
  const patch = followTempoPatch(est.bpm)
  const next = stretchFactor({ warpEnabled: true, originalBpm: patch.originalBpm }, props.bpm)
  const marks = props.clip.warpMarkers?.map((m) => ({ src: m.src, dst: (m.dst * next) / sf.value }))
  store.updateClip(props.clip.id, marks ? { ...patch, warpMarkers: marks } : patch, true)
  emit('changed')
  note.value = t('warpEditor.followDone', { bpm: patch.originalBpm, conf: est.confidence.toFixed(2) })
}

// ---- dragging a pin (output row) ----
const outRow = ref<SVGSVGElement | null>(null)
let drag: { i: number; moved: boolean } | null = null
function dstAt(ev: PointerEvent): number {
  const r = outRow.value!.getBoundingClientRect()
  return ((ev.clientX - r.left) / r.width) * dstLen.value
}
function onDown(i: number, ev: PointerEvent): void {
  selected.value = i
  drag = { i, moved: false }
  ;(ev.currentTarget as Element).setPointerCapture?.(ev.pointerId)
}
function onMove(ev: PointerEvent): void {
  if (!drag || !dstLen.value) return
  let d = dstAt(ev)
  if (store.project.snapEnabled) d = snapDst(props.clip, sf.value, d, map.value, stepBeats.value, (8 / W) * dstLen.value)
  drag.moved = true
  put(moveWarpMarker(markers.value, drag.i, d, srcLen.value, dstLen.value), false)
}
function onUp(): void {
  if (drag?.moved) { store.snapshot(); emit('changed') }
  drag = null
}
function onKey(i: number, ev: KeyboardEvent): void {
  const step = ev.shiftKey ? 0.1 : 0.01
  if (ev.key === 'ArrowLeft') { nudge(i, -step); ev.preventDefault() }
  else if (ev.key === 'ArrowRight') { nudge(i, step); ev.preventDefault() }
  else if (ev.key === 'Delete' || ev.key === 'Backspace') { selected.value = i; removeSelected(); ev.preventDefault() }
}
/** Delete / Backspace inside the panel belong to the panel: the editor page would otherwise also delete the selected clip. */
function onPanelKey(ev: KeyboardEvent): void {
  if (ev.key === 'Delete' || ev.key === 'Backspace') ev.stopPropagation()
}
function onEsc(ev: KeyboardEvent): void { if (ev.key === 'Escape') emit('close') }
// the key that opened the panel gets the focus back when it closes (the clip menu item that started it is gone by then)
let opener: HTMLElement | null = null
onMounted(() => { opener = document.activeElement as HTMLElement | null; document.addEventListener('keydown', onEsc) })
onBeforeUnmount(() => {
  document.removeEventListener('keydown', onEsc)
  const back = opener && opener.isConnected && opener !== document.body ? opener : document.querySelector<HTMLElement>(`[data-clip-id="${props.clip.id}"]`)
  back?.focus?.()
})
</script>

<template>
  <div
    role="dialog" :aria-label="t('warpEditor.title')" data-testid="warp-editor" @keydown="onPanelKey"
    class="fixed bottom-4 left-1/2 z-40 w-[min(50rem,calc(100vw-2rem))] -translate-x-1/2 rounded-xl border border-border bg-panel p-3 text-xs text-text shadow-xl"
  >
    <div class="mb-2 flex items-center justify-between gap-2">
      <h2 class="min-w-0 truncate text-sm font-semibold">{{ t('warpEditor.title') }}: {{ clip.sourceLabel }}</h2>
      <button type="button" class="rounded px-2 py-0.5 text-text-dim hover:bg-panel-2 hover:text-text" :aria-label="t('warpEditor.close')" data-testid="warp-close" @click="emit('close')">×</button>
    </div>

    <p v-if="!source" class="text-text-dim" data-testid="warp-needs-audio">{{ t('warpEditor.needsAudio') }}</p>
    <template v-else>
      <div class="overflow-x-auto" tabindex="0" role="region" :aria-label="t('warpEditor.title')">
        <p class="mb-0.5 text-text-dim">{{ t('warpEditor.source') }}</p>
        <svg :viewBox="`0 0 ${W} ${ROW}`" :width="W" :height="ROW" class="block rounded bg-panel-2" data-testid="warp-source-row">
          <path :d="wavePath" class="fill-accent1/40" />
          <g v-for="s in onsets" :key="s">
            <line :x1="xSrc(s)" :x2="xSrc(s)" y1="0" :y2="ROW" class="stroke-text-dim/70" stroke-width="1" />
            <rect
              :x="xSrc(s) - 4" y="0" width="8" :height="ROW" fill="transparent" class="cursor-pointer" data-testid="warp-hit" tabindex="0" role="button"
              :aria-label="t('warpEditor.hitAria', { src: s.toFixed(3) })" @dblclick="pinOnset(s)" @keydown.enter.prevent.stop="pinOnset(s)" @keydown.space.prevent.stop="pinOnset(s)"
            />
          </g>
          <line v-for="(m, i) in markers" :key="'p' + i" :x1="xSrc(m.src)" :x2="xSrc(m.src)" y1="0" :y2="ROW" class="stroke-accent1" stroke-width="2" />
        </svg>
        <svg :viewBox="`0 0 ${W} 28`" :width="W" height="28" class="block" aria-hidden="true">
          <line v-for="(m, i) in markers" :key="'c' + i" :x1="xSrc(m.src)" :y1="0" :x2="xDst(m.dst)" :y2="28" class="stroke-accent1/70" stroke-width="1" />
        </svg>
        <p class="mb-0.5 text-text-dim">{{ t('warpEditor.output') }}</p>
        <svg ref="outRow" :viewBox="`0 0 ${W} 40`" :width="W" height="40" class="block rounded bg-panel-2" data-testid="warp-output-row" @pointermove="onMove" @pointerup="onUp" @pointercancel="onUp">
          <line v-for="(g, i) in gridXs" :key="'g' + i" :x1="g.x" :x2="g.x" y1="0" y2="40" :class="g.bar ? 'stroke-text-dim' : 'stroke-border'" stroke-width="1" />
          <g v-for="(m, i) in markers" :key="'m' + i">
            <rect
              :x="xDst(m.dst) - 6" y="4" width="12" height="32" rx="3" tabindex="0" role="slider" data-testid="warp-pin"
              :aria-label="t('warpEditor.pinAria', { src: m.src.toFixed(3), dst: m.dst.toFixed(3) })"
              :aria-valuenow="+m.dst.toFixed(3)" :aria-valuemin="0" :aria-valuemax="+dstLen.toFixed(3)"
              class="cursor-ew-resize" :class="selected === i ? 'fill-accent1' : 'fill-accent1/60'"
              @pointerdown.prevent="onDown(i, $event)" @focus="selected = i" @keydown="onKey(i, $event)"
            />
          </g>
        </svg>
      </div>

      <div class="mt-2 flex flex-wrap items-center gap-2">
        <label class="flex items-center gap-1 text-text-dim">{{ t('warpEditor.grid') }}
          <select v-model.number="stepBeats" class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" data-testid="warp-grid">
            <option v-for="g in GRIDS" :key="g.v" :value="g.v">{{ t('warpEditor.' + g.key) }}</option>
          </select>
        </label>
        <label class="flex items-center gap-1 text-text-dim">{{ t('warpEditor.strength') }}
          <input v-model.number="strength" type="range" min="0.1" max="1" step="0.1" class="w-24" />
        </label>
        <button type="button" class="rounded border border-accent1 bg-accent1/10 px-2 py-1 font-medium text-accent1" :title="t('warpEditor.toGridHint')" data-testid="warp-to-grid" @click="toGrid">{{ t('warpEditor.toGrid') }}</button>
        <button type="button" class="rounded border border-border px-2 py-1 hover:bg-panel-2" :title="t('warpEditor.followHint')" data-testid="warp-follow" @click="follow">{{ t('warpEditor.follow') }}</button>
        <button type="button" class="rounded border border-border px-2 py-1 hover:bg-panel-2 disabled:opacity-40" :disabled="selected < 0" data-testid="warp-remove" @click="removeSelected">{{ t('warpEditor.removePin') }}</button>
        <button type="button" class="rounded border border-border px-2 py-1 hover:bg-panel-2 disabled:opacity-40" :disabled="!markers.length" data-testid="warp-clear" @click="clearAll">{{ t('warpEditor.clear') }}</button>
      </div>
      <p class="mt-1 text-text-dim" data-testid="warp-status">
        <span>{{ t('warpEditor.pins', { n: markers.length }) }}</span>
        <span v-if="selRatio != null"> · {{ t('warpEditor.segment', { ratio: selRatio.toFixed(2) }) }}</span>
        <span> · {{ t('warpEditor.limits') }}</span>
        <span v-if="!markers.length"> · {{ t('warpEditor.none') }}</span>
        <span v-if="note" class="text-text"> · {{ note }}</span>
      </p>
    </template>
  </div>
</template>
