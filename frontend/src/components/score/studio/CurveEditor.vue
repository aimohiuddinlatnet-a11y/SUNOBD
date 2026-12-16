<script setup lang="ts">
// Intensity curves. The visual curve (from the footage) is read-only; the TARGET curve is edited by dragging points or with
// the arrow keys. A new target curve starts flat and is only sent to the backend on the first edit.
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { IntensityCurve } from '../../../api/videoScore'
import { clamp, curveDurationUs, flatCurve, nudgeCurve, paintCurve, pct, US } from './studioMath'
import { BTN, CARD, FOCUS } from './studioUi'

const props = defineProps<{ target: IntensityCurve | null; visual: IntensityCurve | null; durationUs: number; playheadUs: number; disabled: boolean }>()
const emit = defineEmits<{ (e: 'commit', values: number[], hz: number): void }>()
const { t } = useI18n()
const W = 1000
const H = 100
const hz = computed(() => props.target?.sample_hz ?? 10)
const draft = ref<number[]>([])
const isNew = ref(false)
const svg = ref<SVGSVGElement | null>(null)
const active = ref(-1)
let dragging = false
let timer: ReturnType<typeof setTimeout> | null = null

watch(() => props.target, (c) => { if (!dragging) { draft.value = c ? c.values.slice() : []; isNew.value = false } }, { immediate: true })

const total = computed(() => draft.value.length)
const step = computed(() => Math.max(1, Math.floor(total.value / 24)))
const handles = computed(() => { const out: number[] = []; for (let i = 0; i < total.value; i += step.value) out.push(i); return out })
const x = (i: number) => (total.value > 1 ? (i / (total.value - 1)) * W : 0)
const y = (v: number) => (1 - v) * H
const line = (vals: number[]) => vals.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join(' ')
const visualPath = computed(() => {
  const v = props.visual?.values ?? []
  if (v.length < 2) return ''
  return v.map((val, i) => `${i ? 'L' : 'M'}${((i / (v.length - 1)) * W).toFixed(1)} ${y(val).toFixed(1)}`).join(' ')
})
function startFlat() {
  draft.value = flatCurve(props.durationUs, hz.value, 0.5)
  isNew.value = true
  emit('commit', draft.value.slice(), hz.value)
}
function commitSoon(now = false) {
  if (timer) clearTimeout(timer)
  const go = () => { timer = null; emit('commit', draft.value.slice(), hz.value) }
  if (now) go(); else timer = setTimeout(go, 400)
}
function setAt(i: number, v: number) {
  draft.value = paintCurve(draft.value, hz.value, (i / hz.value) * US, v, Math.floor(step.value / 2))
}
function down(e: PointerEvent, i: number) { dragging = true; active.value = i; ;(e.currentTarget as Element).setPointerCapture(e.pointerId) }
function move(e: PointerEvent) {
  if (!dragging || !svg.value || active.value < 0) return
  const r = svg.value.getBoundingClientRect()
  setAt(active.value, clamp(1 - (e.clientY - r.top) / r.height, 0, 1))
}
function up() { if (dragging) { dragging = false; commitSoon(true) } }
function key(e: KeyboardEvent, i: number) {
  const d = e.key === 'ArrowUp' ? 0.05 : e.key === 'ArrowDown' ? -0.05 : 0
  if (!d) return
  e.preventDefault()
  active.value = i
  draft.value = nudgeCurve(draft.value, i, e.shiftKey ? d * 4 : d)
  commitSoon()
}
const label = (i: number) => t('scoreStudio.curve.point', { time: ((i / hz.value)).toFixed(1), value: Math.round((draft.value[i] ?? 0) * 100) })
const durS = computed(() => (curveDurationUs(draft.value, hz.value) / US).toFixed(0))
</script>

<template>
  <section :class="CARD" :aria-label="t('scoreStudio.curve.title')">
    <div class="flex flex-wrap items-center gap-2">
      <h3 class="text-sm font-semibold">{{ t('scoreStudio.curve.title') }}</h3>
      <span class="text-xs text-text-dim"><span class="me-3"><span class="inline-block h-0.5 w-4 bg-accent1 align-middle"></span> {{ t('scoreStudio.curve.target') }}</span><span><span class="inline-block h-0.5 w-4 border-t-2 border-dashed border-text-dim align-middle"></span> {{ t('scoreStudio.curve.visual') }}</span></span>
      <button v-if="!total" type="button" :class="[BTN, 'ms-auto']" :disabled="disabled || !durationUs" @click="startFlat">{{ t('scoreStudio.curve.start') }}</button>
    </div>
    <p v-if="!total && !visual" class="mt-2 text-sm text-text-dim">{{ t('scoreStudio.curve.none') }}</p>
    <svg v-else ref="svg" :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none" class="mt-2 h-32 w-full rounded-lg bg-panel-2 touch-none" role="group" :aria-label="t('scoreStudio.curve.group', { s: durS })" @pointermove="move" @pointerup="up" @pointercancel="up">
      <g stroke="var(--tl-grid-minor)" stroke-width="1" vector-effect="non-scaling-stroke"><line v-for="g in [25, 50, 75]" :key="g" x1="0" :x2="W" :y1="g" :y2="g" vector-effect="non-scaling-stroke" /></g>
      <path v-if="visualPath" :d="visualPath" fill="none" stroke="var(--color-text-dim)" stroke-width="2" stroke-dasharray="6 5" vector-effect="non-scaling-stroke" />
      <path v-if="total" :d="line(draft)" fill="none" stroke="var(--color-accent1)" stroke-width="2.5" vector-effect="non-scaling-stroke" />
      <line :x1="(pct(playheadUs, durationUs) / 100) * W" :x2="(pct(playheadUs, durationUs) / 100) * W" y1="0" :y2="H" stroke="var(--tl-playhead)" stroke-width="2" vector-effect="non-scaling-stroke" />
    </svg>
    <!-- handles are HTML buttons laid over the plot so they stay round and focusable at any width -->
    <div v-if="total" class="relative -mt-32 h-32" aria-hidden="false">
      <button v-for="i in handles" :key="i" type="button" class="absolute -ms-2 -mt-2 h-4 w-4 touch-none rounded-full border-2 border-accent1 bg-panel" :class="[FOCUS, active === i && 'bg-accent1']" :style="{ left: (x(i) / W) * 100 + '%', top: y(draft[i] ?? 0) + '%' }" :disabled="disabled" :aria-label="label(i)" role="slider" aria-valuemin="0" aria-valuemax="100" :aria-valuenow="Math.round((draft[i] ?? 0) * 100)" @pointerdown.prevent="down($event, i)" @keydown="key($event, i)"></button>
    </div>
    <p v-if="isNew" class="mt-2 text-xs text-text-dim">{{ t('scoreStudio.curve.flat') }}</p>
    <p class="mt-2 text-xs text-text-dim">{{ t('scoreStudio.curve.help') }}</p>
  </section>
</template>
