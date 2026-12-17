<script setup lang="ts">
// The measured results, each on its own line and never combined into one score. A missing value is "not measured", never 0.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { ArrangeAggregates, Frac } from '../../../api/videoScore'
import { formatUs } from './studioMath'
import CodeText from './CodeText.vue'
import { CARD, LABEL } from './studioUi'

const props = defineProps<{ aggregates: ArrangeAggregates | null; hitTimes?: Record<string, number> }>()
const { t } = useI18n()
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const round1 = (v: number) => (Math.round(v * 10) / 10).toString()
const round2 = (v: number) => (Math.round(v * 100) / 100).toString()
const fracOf = (f: Frac | undefined, h: number | undefined, n: number | undefined): string | null => {
  const hh = f?.honoured ?? h, nn = f?.total ?? n
  if (!num(hh) || !num(nn)) return null
  return t('scoreStudio.metrics.frac', { h: hh, n: nn, pct: nn > 0 ? round1((100 * hh) / nn) : '-' })
}
const ms = (v: number | null | undefined) => (num(v) ? t("scoreStudio.metrics.ms", { ms: round2(v) }) : null)
const a = computed(() => props.aggregates)
const mandatory = computed(() => fracOf(a.value?.mandatory_coverage, a.value?.mandatory_honoured, a.value?.mandatory_total))
const eligible = computed(() => fracOf(a.value?.eligible_coverage, a.value?.eligible_honoured, a.value?.eligible_total))
const median = computed(() => ms(a.value?.median_abs_error_verified_ms ?? a.value?.median_abs_error_ms))
const maxMand = computed(() => ms(a.value?.max_mandatory_abs_error_verified_ms ?? a.value?.max_mandatory_abs_error_ms))
const missing = computed(() => {
  const x = a.value
  if (!x || !num(x.missing_event_count)) return null
  return t('scoreStudio.metrics.missingVal', { m: x.missing_mandatory_count ?? 0, t: x.missing_event_count })
})
const idLabel = (id: string) => (props.hitTimes?.[id] !== undefined ? formatUs(props.hitTimes[id]) : `#${Number(id.replace(/\D/g, '')) || id}`)
const missingList = computed(() => (a.value?.missing_event_ids ?? []).map(idLabel).join(', '))
const dis = computed(() => a.value?.backend_verifier_disagreements)
const disText = computed(() => (num(dis.value) ? t('scoreStudio.metrics.disagreeNone', { n: dis.value }) : null))
const verifierOnly = computed(() => a.value?.verifier_finds_event_backend_not_honoured?.length ?? 0)
const acceptance = computed(() => Object.entries(a.value?.acceptance ?? {}).map(([k, v]) => ({ k, stText: v === true ? t('scoreStudio.metrics.met') : v === false ? t('scoreStudio.metrics.notMet') : t('scoreStudio.metrics.unknown') })))
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio.metrics.title')" data-testid="metrics-panel">
    <h3 class="text-sm font-semibold">{{ t('scoreStudio.metrics.title') }}</h3>
    <p class="text-xs text-text-dim" data-testid="metrics-offset">{{ t('scoreStudio.metrics.intro') }}</p>
    <dl v-if="aggregates" class="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      <div data-testid="m-mandatory"><dt :class="LABEL">{{ t('scoreStudio.metrics.mandatory') }}</dt><dd class="text-sm font-semibold tabular-nums">{{ mandatory ?? t('scoreStudio.metrics.notMeasured') }}</dd></div>
      <div data-testid="m-eligible"><dt :class="LABEL">{{ t('scoreStudio.metrics.eligible') }}</dt><dd class="text-sm font-semibold tabular-nums">{{ eligible ?? t('scoreStudio.metrics.notMeasured') }}</dd></div>
      <div data-testid="m-median"><dt :class="LABEL">{{ t('scoreStudio.metrics.median') }}</dt><dd class="text-sm font-semibold tabular-nums">{{ median ?? t('scoreStudio.metrics.notMeasured') }}</dd><dd class="text-xs text-text-dim">{{ t('scoreStudio.metrics.medianNote') }}</dd></div>
      <div data-testid="m-max"><dt :class="LABEL">{{ t('scoreStudio.metrics.maxMandatory') }}</dt><dd class="text-sm font-semibold tabular-nums">{{ maxMand ?? t('scoreStudio.metrics.notMeasured') }}</dd><dd class="text-xs text-text-dim">{{ t('scoreStudio.metrics.maxNote') }}</dd></div>
      <div data-testid="m-missing"><dt :class="LABEL">{{ t('scoreStudio.metrics.missing') }}</dt><dd class="text-sm font-semibold tabular-nums">{{ missing ?? t('scoreStudio.metrics.notMeasured') }}</dd>
        <dd class="text-xs text-text-dim">{{ t('scoreStudio.metrics.missingNote') }}<template v-if="missingList">{{ ' ' + t('scoreStudio.metrics.missingList', { list: missingList }) }}</template></dd></div>
      <div data-testid="m-disagree"><dt :class="LABEL">{{ t('scoreStudio.metrics.disagree') }}</dt><dd class="text-sm font-semibold tabular-nums">{{ disText ?? t('scoreStudio.metrics.notMeasured') }}</dd>
        <dd v-if="verifierOnly" class="text-xs text-status-queued">{{ t('scoreStudio.metrics.verifierOnly', { n: verifierOnly }) }}</dd>
        <dd v-if="disText === null" class="text-xs text-text-dim">{{ t('scoreStudio.metrics.disagreeNote') }}</dd></div>
    </dl>
    <p v-else class="text-xs text-text-dim">{{ t('scoreStudio.cluster.noReport') }}</p>
    <p class="rounded border border-status-queued px-2 py-1 text-xs text-status-queued" role="note" data-testid="metrics-note">{{ t('scoreStudio.metrics.offset') }}</p>
    <div v-if="acceptance.length" class="space-y-1">
      <h4 :class="LABEL">{{ t('scoreStudio.metrics.accTitle') }}</h4>
      <ul class="space-y-0.5 text-xs">
        <li v-for="r in acceptance" :key="r.k" :data-acc="r.k"><CodeText family="metrics.acc" :code="r.k" />: <span class="font-medium">{{ r.stText }}</span></li>
      </ul>
    </div>
    <p class="text-xs text-text-dim">{{ t('scoreStudio.metrics.engineering') }}</p>
  </section>
</template>
