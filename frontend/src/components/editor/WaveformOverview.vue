<script setup lang="ts">
// STU-002: the whole project as one strip (a minimap): peaks of every audio clip computed from the decoded buffers,
// the playhead, the loop region, the markers and a rectangle for what the timeline below shows. Click = seek,
// drag the rectangle (or use the arrow keys on it) = scroll the timeline.
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Marker } from '../../audio/markers'
import { overviewPeaks, overviewSeekTime } from '../../audio/overviewPeaks'
import type { OverviewClip } from '../../audio/overviewPeaks'

const props = defineProps<{
  clips: OverviewClip[]
  duration: number
  playhead: number
  loop?: { start: number; end: number; enabled: boolean } | null
  markers: Marker[]
  /** The visible part of the timeline, in timeline seconds (null when it cannot be told). */
  view: { start: number; end: number } | null
}>()
const emit = defineEmits<{ (e: 'seek', t: number): void; (e: 'scroll-to', startSec: number): void }>()
const { t } = useI18n()

const root = ref<HTMLElement | null>(null)
const canvas = ref<HTMLCanvasElement | null>(null)
const width = ref(0)
const HEIGHT = 40

/** The strip shows the project and a little room after its end, so the last clip is not against the edge. */
const span = computed(() => Math.max(1, props.duration))
const frac = (sec: number): number => Math.max(0, Math.min(1, sec / span.value))
const pct = (sec: number): string => `${(frac(sec) * 100).toFixed(3)}%`

function draw(): void {
  const c = canvas.value
  if (!c || width.value <= 0) return
  const dpr = Math.min(2, window.devicePixelRatio || 1)
  const w = Math.round(width.value * dpr)
  const h = Math.round(HEIGHT * dpr)
  c.width = w
  c.height = h
  const g = c.getContext('2d')
  if (!g) return
  g.clearRect(0, 0, w, h)
  const pk = overviewPeaks(props.clips, span.value, w)
  const mid = h / 2
  const style = getComputedStyle(c)
  g.fillStyle = style.color || 'rgba(247, 160, 114, 0.9)'
  g.beginPath()
  for (let x = 0; x < w; x++) {
    const top = mid - Math.min(1, pk.max[x]) * mid * 0.94
    const bottom = mid - Math.max(-1, pk.min[x]) * mid * 0.94
    if (pk.max[x] === 0 && pk.min[x] === 0) continue
    g.rect(x, Math.min(top, mid - 0.5), 1, Math.max(1, bottom - top))
  }
  g.fill()
  // exposed for tests and the audit: the numbers the strip was drawn from
  c.dataset.bins = String(w)
  ;(c as HTMLCanvasElement & { __peaks?: unknown }).__peaks = pk
  lastPeaks = pk
}
let lastPeaks: ReturnType<typeof overviewPeaks> | null = null
defineExpose({ peaks: () => lastPeaks })

let raf = 0
function redraw(): void {
  cancelAnimationFrame(raf)
  raf = requestAnimationFrame(draw)
}
let ro: ResizeObserver | null = null
onMounted(() => {
  const el = root.value
  if (!el) return
  width.value = el.clientWidth
  ro = new ResizeObserver(() => { width.value = el.clientWidth })
  ro.observe(el)
  draw()
})
onBeforeUnmount(() => { ro?.disconnect(); cancelAnimationFrame(raf) })
watch([() => props.clips, () => props.duration, width], redraw)

function timeAt(e: PointerEvent): number {
  const r = root.value!.getBoundingClientRect()
  return overviewSeekTime((e.clientX - r.left) / Math.max(1, r.width), span.value)
}

// dragging the view rectangle scrolls the timeline; a click (also on the rectangle) seeks
let drag: { dx: number; x0: number; t0: number; moved: boolean } | null = null
function onDown(e: PointerEvent): void {
  if (e.button !== 0) return
  const tt = timeAt(e)
  const v = props.view
  if (v && (e.target as HTMLElement).dataset.role === 'view') {
    drag = { dx: tt - v.start, x0: e.clientX, t0: tt, moved: false }
    root.value?.setPointerCapture?.(e.pointerId)
    return
  }
  emit('seek', tt)
}
function onMove(e: PointerEvent): void {
  if (!drag) return
  if (!drag.moved && Math.abs(e.clientX - drag.x0) < 4) return
  drag.moved = true
  emit('scroll-to', Math.max(0, timeAt(e) - drag.dx))
}
function onUp(): void {
  if (drag && !drag.moved) emit('seek', drag.t0)
  drag = null
}
function onKey(e: KeyboardEvent): void {
  const v = props.view
  const step = (v ? v.end - v.start : span.value / 10) * (e.shiftKey ? 1 : 0.25)
  if (e.key === 'ArrowLeft') { e.preventDefault(); emit('scroll-to', Math.max(0, (v?.start ?? 0) - step)) }
  else if (e.key === 'ArrowRight') { e.preventDefault(); emit('scroll-to', (v?.start ?? 0) + step) }
}
</script>

<template>
  <div
    ref="root" class="relative w-full shrink-0 cursor-pointer select-none overflow-hidden rounded-lg border border-border/60 bg-panel-2/70"
    :style="{ height: HEIGHT + 'px' }" data-testid="wave-overview"
    role="group" :aria-label="t('editor.overview.label')" :title="t('editor.overview.hint')"
    @pointerdown="onDown" @pointermove="onMove" @pointerup="onUp" @pointercancel="onUp"
  >
    <canvas ref="canvas" class="pointer-events-none absolute inset-0 h-full w-full text-accent1" data-testid="wave-overview-canvas"></canvas>
    <div
      v-if="loop" class="pointer-events-none absolute top-0 bottom-0 bg-status-done/20" :class="loop.enabled ? 'border-x border-status-done' : 'opacity-40'"
      :style="{ left: pct(loop.start), width: `calc(${pct(loop.end)} - ${pct(loop.start)})` }" data-testid="overview-loop"
    ></div>
    <div v-for="m in markers" :key="m.id" class="pointer-events-none absolute top-0 bottom-0 w-px" :class="m.section ? 'bg-status-done' : 'bg-accent2'" :style="{ left: pct(m.t) }" data-testid="overview-marker"></div>
    <div
      v-if="view" data-role="view" class="absolute top-0 bottom-0 cursor-grab rounded-sm border border-accent1 bg-accent1/10 focus-visible:outline focus-visible:outline-2 focus-visible:outline-white"
      :style="{ left: pct(view.start), width: `max(6px, calc(${pct(Math.min(view.end, span))} - ${pct(view.start)}))` }"
      tabindex="0" role="slider" :aria-label="t('editor.overview.view')" :aria-valuemin="0" :aria-valuemax="Math.round(span)" :aria-valuenow="Math.round(view.start)"
      data-testid="overview-view" @keydown="onKey"
    ></div>
    <div class="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-white" :style="{ left: pct(playhead) }" data-testid="overview-playhead"></div>
  </div>
</template>
