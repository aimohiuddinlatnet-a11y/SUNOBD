<script setup lang="ts">
// Draws and edits one automation curve (DAW-020, STU-027): click the empty graph to add a point, drag a point to move
// it, double-click (or Delete on a focused point) to remove it. Time runs left to right over `duration` seconds; the
// vertical axis is the parameter's own scale (log for a cutoff).
import { computed, ref } from 'vue'
import { fromUnit, insertPoint, movePoint, paramInfo, removePoint, toUnit, valueAt } from '../../audio/automation'
import type { AutoParamId, AutoPoint } from '../../audio/automation'

const props = defineProps<{ points: AutoPoint[]; param: AutoParamId; duration: number; playhead: number; disabled?: boolean }>()
const emit = defineEmits<{ (e: 'change', points: AutoPoint[], commit: boolean): void }>()

const W = 1000
const H = 120
const svg = ref<SVGSVGElement | null>(null)
const dragging = ref<number | null>(null)
const info = computed(() => paramInfo(props.param))
const span = computed(() => Math.max(1, props.duration))

const x = (t: number) => (t / span.value) * W
const y = (v: number) => (1 - toUnit(props.param, v)) * H

/** The curve as a polyline: log parameters are sampled so the drawing follows what is played. */
const line = computed(() => {
  if (!props.points.length) return ''
  const pts: string[] = []
  const first = props.points[0]
  pts.push(`0,${y(first.v)}`)
  for (let i = 0; i < props.points.length; i++) {
    const a = props.points[i]
    const b = props.points[i + 1]
    pts.push(`${x(a.t)},${y(a.v)}`)
    if (b && info.value.log) {
      for (let k = 1; k < 8; k++) { const t = a.t + ((b.t - a.t) * k) / 8; pts.push(`${x(t)},${y(valueAt(props.points, t, props.param))}`) }
    }
  }
  const last = props.points[props.points.length - 1]
  pts.push(`${W},${y(last.v)}`)
  return pts.join(' ')
})

function at(e: PointerEvent): { t: number; v: number } {
  const r = svg.value!.getBoundingClientRect()
  const u = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width))
  const k = Math.max(0, Math.min(1, 1 - (e.clientY - r.top) / r.height))
  return { t: u * span.value, v: fromUnit(props.param, k) }
}

function onBackground(e: PointerEvent): void {
  if (props.disabled || e.button !== 0) return
  const p = at(e)
  const next = insertPoint(props.points, props.param, p.t, p.v)
  emit('change', next, true)
}
function onPointDown(i: number, e: PointerEvent): void {
  if (props.disabled || e.button !== 0) return
  e.stopPropagation()
  dragging.value = i
  ;(e.currentTarget as Element).setPointerCapture?.(e.pointerId)
}
function onMove(e: PointerEvent): void {
  if (dragging.value == null) return
  const p = at(e)
  emit('change', movePoint(props.points, props.param, dragging.value, p.t, p.v), false)
}
function onUp(): void {
  if (dragging.value == null) return
  dragging.value = null
  emit('change', props.points, true)
}
function onRemove(i: number): void {
  if (!props.disabled) emit('change', removePoint(props.points, i), true)
}
function onKey(i: number, e: KeyboardEvent): void {
  const p = props.points[i]
  if (!p) return
  if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); onRemove(i); return }
  const dv = e.key === 'ArrowUp' ? 0.02 : e.key === 'ArrowDown' ? -0.02 : 0
  const dt = e.key === 'ArrowRight' ? 0.1 : e.key === 'ArrowLeft' ? -0.1 : 0
  if (!dv && !dt) return
  e.preventDefault()
  emit('change', movePoint(props.points, props.param, i, p.t + dt, fromUnit(props.param, toUnit(props.param, p.v) + dv)), true)
}
const label = (v: number) => (info.value.unit === 'Hz' ? `${Math.round(v)} Hz` : info.value.unit === 'dB' ? `${v.toFixed(1)} dB` : v.toFixed(2))
</script>

<template>
  <svg
    ref="svg" :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none" class="h-32 w-full touch-none rounded border border-border bg-panel-2/60"
    role="group" :aria-label="`${info.label} automation`" data-testid="automation-graph"
    @pointerdown="onBackground" @pointermove="onMove" @pointerup="onUp" @pointercancel="onUp"
  >
    <line v-for="g in [0.25, 0.5, 0.75]" :key="g" :x1="0" :x2="W" :y1="H * g" :y2="H * g" class="stroke-border/50" stroke-width="1" vector-effect="non-scaling-stroke" />
    <polyline v-if="line" :points="line" fill="none" class="stroke-accent1" :class="disabled && 'opacity-40'" stroke-width="2" vector-effect="non-scaling-stroke" />
    <line :x1="x(playhead)" :x2="x(playhead)" y1="0" :y2="H" class="stroke-text-dim" stroke-width="1" vector-effect="non-scaling-stroke" />
    <circle
      v-for="(p, i) in points" :key="i" :cx="x(p.t)" :cy="y(p.v)" r="6" tabindex="0" role="slider"
      :aria-label="`point ${i + 1}: ${p.t.toFixed(2)} s, ${label(p.v)}`" :aria-valuenow="p.v" :aria-valuemin="info.min" :aria-valuemax="info.max"
      class="cursor-grab fill-accent1 stroke-bg focus:outline-none focus-visible:stroke-white" stroke-width="2" vector-effect="non-scaling-stroke"
      data-testid="automation-point"
      @pointerdown="onPointDown(i, $event)" @dblclick.stop="onRemove(i)" @keydown="onKey(i, $event)"
    />
  </svg>
</template>
