<script setup lang="ts">
// "Arrangement grid": the tempo grid MEASURED on each cue's audio (docs/VID_ARRANGEMENT_API.md 7.4), so a user sees WHY a bar
// edit was or was not possible. Every number comes from the report; nothing is predicted here.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { CueReport } from '../../../api/videoScore'
import { gridRows } from './studioHits'
import { LABEL } from './studioUi'
import CodeText from './CodeText.vue'
import TechDetail from './TechDetail.vue'

const props = defineProps<{ cues: CueReport[] }>()
const { t } = useI18n()
const rows = computed(() => gridRows(props.cues))
const n = (v: number | undefined | null, d = 1) => (typeof v === 'number' ? v.toFixed(d) : '-')
</script>

<template>
  <div v-if="rows.length" class="space-y-2" data-testid="arrangement-grid" role="region" :aria-label="t('scoreStudio.grid.title')">
    <h4 class="text-xs font-semibold">{{ t('scoreStudio.grid.title') }}</h4>
    <p class="text-xs text-text-dim">{{ t('scoreStudio.grid.intro') }}</p>
    <ul class="space-y-1.5">
      <li v-for="(r, ri) in rows" :key="r.cueId" class="rounded border px-2 py-1.5 text-xs" :class="r.editable ? 'border-border' : 'border-status-queued'" :data-cue="r.cueId">
        <p class="flex flex-wrap items-center gap-x-3"><span class="font-semibold tabular-nums">{{ t('scoreStudio.arr.cueN', { n: ri + 1 }) }}</span><TechDetail :text="r.cueId" />
          <span :class="r.editable ? 'text-status-done' : 'text-status-queued'">{{ r.editable ? t('scoreStudio.grid.editable') : t('scoreStudio.grid.notEditable') }}</span></p>
        <p v-if="r.refusal" class="text-status-queued"><CodeText family="grid.refusal" :code="r.refusal" /></p>
        <dl class="mt-1 grid grid-cols-2 gap-x-4 gap-y-0.5 sm:grid-cols-3">
          <div><dt :class="LABEL">{{ t('scoreStudio.grid.measured') }}</dt><dd class="tabular-nums">{{ t('scoreStudio.units.bpmValue', { v: n(r.facts.bpm_measured) }) }}</dd></div>
          <div><dt :class="LABEL">{{ t('scoreStudio.grid.requested') }}</dt><dd class="tabular-nums">{{ t('scoreStudio.units.bpmValue', { v: n(r.facts.gen_bpm, 0) }) }}</dd></div>
          <div><dt :class="LABEL">{{ t('scoreStudio.grid.drift') }}</dt><dd class="tabular-nums">{{ n(r.driftPct) }} %<span v-if="r.facts.tempo_match_tol_pct != null" class="text-text-dim"> ({{ t('scoreStudio.grid.tol', { v: r.facts.tempo_match_tol_pct }) }})</span></dd></div>
          <div><dt :class="LABEL">{{ t('scoreStudio.grid.confidence') }}</dt><dd class="tabular-nums">{{ n(r.facts.confidence, 2) }}<span v-if="r.facts.min_confidence != null" class="text-text-dim"> ({{ t('scoreStudio.grid.min', { v: r.facts.min_confidence }) }})</span></dd></div>
          <div><dt :class="LABEL">{{ t('scoreStudio.grid.bar') }}</dt><dd class="tabular-nums">{{ r.facts.bar_ms != null ? t('scoreStudio.grid.barMs', { ms: Math.round(r.facts.bar_ms), n: r.facts.n_bars ?? '?' }) : '-' }}</dd></div>
          <div v-if="r.facts.beats_per_bar != null"><dt :class="LABEL">{{ t('scoreStudio.grid.meter') }}</dt><dd class="tabular-nums">{{ r.facts.beats_per_bar }} {{ t('scoreStudio.grid.beats') }}<span v-if="r.facts.flags?.includes('meter_assumed_4_4')" class="text-text-dim"> ({{ t('scoreStudio.grid.assumed') }})</span></dd></div>
        </dl>
        <p v-if="r.facts.flags?.includes('tempo_octave_suspect')" class="text-text-dim">{{ t('scoreStudio.grid.octave', { v: n(r.facts.octave_folded_drift_pct) }) }}</p>
      </li>
    </ul>
  </div>
</template>
