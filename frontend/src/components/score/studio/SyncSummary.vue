<script setup lang="ts">
// Coverage and error numbers of the loaded MEASURED sync report. Labelled with the render they were measured on and as an
// engineering measurement without listening approval. Nothing is shown when no report is loaded.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { SyncReport } from '../../../api/videoScore'
import { nearChance, targetChecks } from './studioHits'
import type { Band, ChanceView, Fraction, Summary } from './studioHits'
import { BTN, CARD } from './studioUi'
import CodeText from './CodeText.vue'
import TechDetail from './TechDetail.vue'

const props = defineProps<{ report: SyncReport | null; summary: Summary; band: Band; hasBaseline: boolean; busy: boolean; rule?: string | null; chance?: ChanceView | null }>()
const emit = defineEmits<{ (e: 'load'): void; (e: 'pin'): void; (e: 'unpin'): void }>()
const { t } = useI18n()
const eligPct = computed(() => (props.summary.eligible ? (100 * props.summary.eligible.honoured) / props.summary.eligible.total : null))
const near = computed(() => nearChance(eligPct.value, props.chance ?? null))
const checks = computed(() => targetChecks(props.summary, props.band))
const frac = (f: Fraction | null) => (f ? `${f.honoured}/${f.total}` : '-')
const ms = (v: number | null) => (v === null ? '-' : t('scoreStudio.hits.ms', { ms: v.toFixed(1) }))
const renderKey = computed(() => (props.summary.render === 'final' ? 'renderFinal' : props.summary.render === 'preview' ? 'renderPreview' : 'renderUnknown'))
const reasons = computed(() => Object.entries(props.report?.reasons ?? {}))
const hash = computed(() => (typeof props.report?.policy?.config_hash === 'string' ? props.report.policy.config_hash : ''))
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio.sum.title')">
    <div class="flex flex-wrap items-center gap-2">
      <h3 class="text-sm font-semibold">{{ t('scoreStudio.sum.title') }}</h3>
      <div class="ms-auto flex flex-wrap gap-2">
        <button type="button" :class="BTN" :disabled="busy" @click="emit('load')">{{ t('scoreStudio.sum.load') }}</button>
        <button v-if="report" type="button" :class="BTN" @click="emit('pin')">{{ t('scoreStudio.sum.pin') }}</button>
        <button v-if="hasBaseline" type="button" :class="BTN" @click="emit('unpin')">{{ t('scoreStudio.sum.unpin') }}</button>
      </div>
    </div>
    <p v-if="!report" class="text-sm text-text-dim">{{ t('scoreStudio.sum.none') }}</p>
    <template v-else>
      <p class="rounded-lg border px-2.5 py-1.5 text-xs font-medium" :class="summary.render === 'final' ? 'border-status-done text-status-done' : 'border-status-queued text-status-queued'" role="status">{{ t(`scoreStudio.sum.${renderKey}`) }}</p>
      <p v-if="report.stale" class="text-xs text-status-queued" role="status">{{ t('scoreStudio.sum.stale') }}</p>
      <p v-if="report.source === 'arrangement'" class="text-xs text-text-dim">{{ t('scoreStudio.sum.fromArrangement') }}</p>
      <p class="text-xs text-text-dim">{{ t('scoreStudio.sum.engineering') }}<span v-if="hash" class="ms-1">{{ t('scoreStudio.sum.policyHash') }} <TechDetail :text="hash" /></span></p>
      <p v-if="rule" class="text-xs" data-testid="honoured-rule">{{ t('scoreStudio.sum.rule') }} <TechDetail :text="rule" /></p>
      <p v-if="summary.placedNotVerified.length" class="rounded border border-status-queued px-2 py-1 text-xs text-status-queued" role="status" data-testid="placed-note">{{ t('scoreStudio.sum.placedNote', { n: summary.placedNotVerified.length }) }}</p>
      <div v-if="chance" class="text-xs text-text-dim" data-testid="chance">
        <p>{{ t('scoreStudio.sum.chance', { event: chance.eventPct ?? '-', confirm: chance.confirmPct ?? '-', tol: chance.toleranceMs ?? '-' }) }}</p>
        <p :class="near && 'font-medium text-status-queued'">{{ near ? t('scoreStudio.sum.nearChance') : t('scoreStudio.sum.chanceNote') }}</p>
      </div>
      <p v-if="!summary.classesReported" class="text-xs text-status-queued">{{ t('scoreStudio.sum.noClasses') }}</p>
      <dl class="grid grid-cols-2 gap-x-4 gap-y-2 text-sm sm:grid-cols-3">
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.mandatory') }}</dt><dd class="text-lg font-semibold tabular-nums">{{ frac(summary.mandatory) }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.eligible') }}</dt><dd class="text-lg font-semibold tabular-nums">{{ frac(summary.eligible) }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.optional') }}</dt><dd class="text-lg font-semibold tabular-nums">{{ frac(summary.optional) }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.median') }}</dt><dd class="font-semibold tabular-nums">{{ ms(summary.medianAbsMs) }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.pNinetyFive') }}</dt><dd class="font-semibold tabular-nums">{{ ms(summary.p95AbsMs) }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.max') }}</dt><dd class="font-semibold tabular-nums">{{ ms(summary.maxAbsMs) }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.maxMandatory') }}</dt><dd class="font-semibold tabular-nums">{{ ms(summary.maxMandatoryAbsMs) }}</dd></div>
      </dl>
      <p class="text-xs text-text-dim">{{ t('scoreStudio.sum.measuredN', { n: summary.measured, m: summary.unmeasured }) }}</p>
      <p v-if="typeof report.hits_total === 'number' && typeof report.hits_honoured === 'number'" class="text-xs text-text-dim" data-testid="report-totals">{{ t('scoreStudio2.sum.reportTotals', { h: report.hits_honoured, n: report.hits_total }) }}</p>
      <div>
        <h4 class="text-xs font-semibold">{{ t('scoreStudio.sum.targets') }}</h4>
        <ul class="mt-1 space-y-0.5 text-xs">
          <li v-for="c in checks" :key="c.key" class="flex gap-2"><span :class="c.met === true ? 'text-status-done' : c.met === false ? 'text-status-failed' : 'text-text-dim'" aria-hidden="true">{{ c.met === true ? '✓' : c.met === false ? '✕' : '?' }}</span><span>{{ t(`scoreStudio.sum.t.${c.key}`) }}: {{ c.met === true ? t('scoreStudio.sum.met') : c.met === false ? t('scoreStudio.sum.notMet') : t('scoreStudio.sum.unknown') }}</span></li>
        </ul>
      </div>
      <div v-if="reasons.length"><h4 class="text-xs font-semibold">{{ t('scoreStudio.sum.reasons') }}</h4>
        <ul class="mt-1 flex flex-wrap gap-x-4 text-xs text-text-dim"><li v-for="[k, n] in reasons" :key="k"><CodeText family="hits.reason" :code="k" />: {{ n }}</li></ul></div>
    </template>
  </section>
</template>
