<script setup lang="ts">
// Read-only overview of the three intensity curves (visual, target, music) with the hit points marked. A curve the backend
// did not provide is not drawn; the legend says so instead of showing a made-up line.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { IntensityCurve } from '../../../api/videoScore'
import { curvePath } from './studioHits'
import type { HitRow } from './studioHits'
import { pct } from './studioMath'
import { CARD } from './studioUi'

const props = defineProps<{ visual: IntensityCurve | null; target: IntensityCurve | null; music: IntensityCurve | null; rows: HitRow[]; durationUs: number }>()
const { t } = useI18n()
const W = 1000, H = 80
const vp = computed(() => curvePath(props.visual?.values, W, H))
const tp = computed(() => curvePath(props.target?.values, W, H))
const mp = computed(() => curvePath(props.music?.values, W, H))
const TONE = { honoured: 'var(--color-status-done)', placed: 'var(--color-status-queued)', unresolved: 'var(--color-status-failed)', excluded: 'var(--color-status-cancelled)', accepted: 'var(--color-status-queued)', unmeasured: 'var(--color-text-dim)' } as const
</script>

<template>
  <section :class="[CARD, 'space-y-2']" :aria-label="t('scoreStudio.curves.title')">
    <h3 class="text-sm font-semibold">{{ t('scoreStudio.curves.title') }}</h3>
    <svg :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none" class="h-24 w-full rounded-lg bg-panel-2" role="img" :aria-label="t('scoreStudio.curves.alt')">
      <path v-if="vp" :d="vp" fill="none" stroke="var(--color-status-running)" stroke-width="2" vector-effect="non-scaling-stroke" />
      <path v-if="tp" :d="tp" fill="none" stroke="var(--color-accent1)" stroke-width="2.5" vector-effect="non-scaling-stroke" />
      <path v-if="mp" :d="mp" fill="none" stroke="var(--color-status-done)" stroke-width="2" stroke-dasharray="6 4" vector-effect="non-scaling-stroke" />
      <line v-for="r in rows" :key="r.hit.id" :x1="pct(r.hit.target_us, durationUs || 1) * 10" :x2="pct(r.hit.target_us, durationUs || 1) * 10" y1="0" :y2="H" :stroke="TONE[r.state]" :stroke-width="r.cls === 'mandatory' ? 3 : 1.5" :stroke-dasharray="r.cls === 'optional' ? '2 4' : r.cls === 'preferred' ? '8 3' : ''" vector-effect="non-scaling-stroke" />
    </svg>
    <ul class="flex flex-wrap gap-x-4 gap-y-1 text-xs">
      <li class="flex items-center gap-1.5"><span class="inline-block h-0.5 w-5" style="background: var(--color-status-running)"></span>{{ t('scoreStudio.curves.visual') }}<span v-if="!vp" class="text-text-dim"> - {{ t('scoreStudio.curves.visualNone') }}</span></li>
      <li class="flex items-center gap-1.5"><span class="inline-block h-0.5 w-5" style="background: var(--color-accent1)"></span>{{ t('scoreStudio.curves.target') }}<span v-if="!tp" class="text-text-dim"> - {{ t('scoreStudio.curves.targetNone') }}</span></li>
      <li class="flex items-center gap-1.5"><span class="inline-block w-5 border-t-2 border-dashed" style="border-color: var(--color-status-done)"></span>{{ t('scoreStudio.curves.music') }}</li>
    </ul>
    <p v-if="!mp" class="text-xs text-text-dim">{{ t('scoreStudio.curves.musicNone') }}</p>
    <p class="text-xs text-text-dim">{{ t('scoreStudio.curves.hit') }}: {{ rows.length }}</p>
  </section>
</template>
