<script setup lang="ts">
// Dense-cut clusters from the measured arrangement report: what the cluster is, the treatment that was chosen BEFORE generation
// and why, the unresolved mandatory hits in it and the owner options with their costs. Choosing A or B only sets the
// `cluster_treatments` parameter of the NEXT arrange run. No control here changes a hit class: classes are frozen before generation,
// and lowering a mandatory cut (option C) is an owner action in the cue sheet.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { ClassFreeze, ClusterOption, ClusterPolicy, ClusterReport } from '../../../api/videoScore'
import { formatUs } from './studioMath'
import { classFreezeState } from './studioHits'
import CodeText from './CodeText.vue'
import ReasonHelp from './ReasonHelp.vue'
import TechDetail from './TechDetail.vue'
import { CARD, FOCUS, LABEL } from './studioUi'

type Treatment = 'CONTINUOUS_PHRASE' | 'INDIVIDUAL_ACCENTS'
const props = defineProps<{ clusters: ClusterReport[] | null | undefined; freeze: ClassFreeze | null | undefined; policy?: ClusterPolicy | null; pending: Record<string, string>; busy?: boolean }>()
const emit = defineEmits<{ (e: 'select', clusterId: string, treatment: Treatment | null): void }>()
const { t, te } = useI18n()

const ST: Record<string, string> = { HONOURED: 'honoured', PLACED_NOT_VERIFIED: 'placed', UNRESOLVED: 'unresolved', EXCLUDED_BY_MODE: 'excluded', USER_ACCEPTED_UNRESOLVED: 'accepted' }
const CLS = ['mandatory', 'preferred', 'optional']
const round = (v: number) => Math.round(v * 10) / 10
const treatLabel = (c: string | undefined | null) => (c && te(`scoreStudio.cluster.treat.${c}`) ? t(`scoreStudio.cluster.treat.${c}`) : t('scoreStudio.unknownCode'))

const cueOrder = computed(() => [...new Set((props.clusters ?? []).map((c) => c.cluster.cue_id ?? ''))])
function optionView(c: ClusterReport, o: ClusterOption) {
  const nm = c.cluster.n_mandatory
  const pts = o.expected_mandatory_accent_points ?? 0
  const g = String(o.gpu_calls ?? 0)
  const cost = o.id === 'A' ? `${t('scoreStudio.cluster.costPoints', { n: pts, m: nm, g })} ${t('scoreStudio.cluster.costPhrase')}`
    : o.id === 'B' ? `${t('scoreStudio.cluster.costCap', { n: pts, m: nm, g })} ${t('scoreStudio.cluster.costIndividual')}`
      : o.id === 'C' ? t('scoreStudio.cluster.costC') : o.id === 'D' ? t('scoreStudio.cluster.costD') : t('scoreStudio.cluster.costDefault')
  const key = `scoreStudio.cluster.opt.${o.id}`
  return {
    id: o.id, selectable: o.id === 'A' || o.id === 'B', ownerOnly: o.id === 'C', value: (o.id === 'A' ? 'CONTINUOUS_PHRASE' : 'INDIVIDUAL_ACCENTS') as Treatment,
    titleText: t(`${key}.title`), bodyText: t(`${key}.body`), costText: cost,
    backend: [o.description, o.musical_cost, o.coverage_effect].filter(Boolean).join(' | '),
  }
}
const views = computed(() => (props.clusters ?? []).map((c) => {
  const k = c.cluster
  const gaps = k.gaps_ms.map((g) => ({ ms: g, under: g < k.sixteenth_ms }))
  const underN = gaps.filter((g) => g.under).length
  const bpm = k.bpm
  const sx = round(k.sixteenth_ms)
  const unresolvedSet = new Set(c.mandatory_unresolved)
  const row = (m: ClusterReport['members'][number]) => ({
    id: m.hit_id, timeText: m.target_us === undefined ? '-' : formatUs(m.target_us),
    clsText: m.hit_class && CLS.includes(m.hit_class) ? t(`scoreStudio.hits.class.${m.hit_class}`) : t('scoreStudio.hits.class.notReported'),
    stText: t(`scoreStudio.hits.st.${ST[m.status ?? ''] ?? 'unmeasured'}`),
    errText: typeof m.error_ms === 'number' ? t('scoreStudio.hits.ms', { ms: round(m.error_ms) }) : t('scoreStudio.hits.noMeasure'),
    role: m.role ?? null, reason: m.reason_code ?? null, under: m.underlying_reason && m.underlying_reason !== m.reason_code ? m.underlying_reason : null,
  })
  const measuredOpt = c.options.find((o) => o.id === 'MEASURED')
  return {
    id: c.cluster_id, treatment: c.treatment, treatText: treatLabel(c.treatment), rule: c.rule ?? null, source: c.source ?? null,
    cueText: t('scoreStudio.cluster.cue', { n: cueOrder.value.indexOf(k.cue_id ?? '') + 1 }),
    spanText: t('scoreStudio.cluster.span', { ms: Math.round(k.span_ms), n: k.hit_ids.length, m: k.n_mandatory, p: k.n_preferred }),
    gapsText: bpm === undefined ? t('scoreStudio.cluster.gapsNoBpm', { n: underN, m: gaps.length, sx, min: Math.round(k.min_gap_ms) }) : t('scoreStudio.cluster.gapsUnder', { n: underN, m: gaps.length, sx, bpm: Math.round(bpm), min: Math.round(k.min_gap_ms) }),
    gaps,
    capText: t(k.capacity >= k.n_mandatory ? 'scoreStudio.cluster.capFits' : 'scoreStudio.cluster.cap', { n: k.capacity, sp: Math.round(k.min_spacing_ms ?? 0), m: k.n_mandatory }),
    ownerRequired: !!c.owner_decision_required, chosenBefore: c.chosen_before_generation !== false,
    members: c.members.map(row),
    unresolved: c.members.filter((m) => unresolvedSet.has(m.hit_id)).map(row),
    unresolvedText: t('scoreStudio.cluster.unresolved', { n: c.mandatory_unresolved.length }),
    options: c.options.filter((o) => o.id !== 'MEASURED').map((o) => optionView(c, o)),
    measuredText: measuredOpt && typeof measuredOpt.mandatory === 'number' ? t('scoreStudio.cluster.measured', { tr: treatLabel(c.treatment), h: measuredOpt.mandatory_honoured ?? 0, m: measuredOpt.mandatory }) : null,
    selected: props.pending[c.cluster_id] ?? '',
    pendingText: props.pending[c.cluster_id] ? t('scoreStudio.cluster.pending', { tr: treatLabel(props.pending[c.cluster_id]) }) : t('scoreStudio.cluster.pendingNone'),
    ownerApplied: c.source === 'owner',
  }
}))

const fz = computed(() => {
  const f = props.freeze
  if (!f) return null
  const sum = (p: string) => Object.entries(f.counts ?? {}).filter(([k]) => k.startsWith(p)).reduce((s, [, n]) => s + n, 0)
  const pc = f.post_check
  const state = classFreezeState(f)
  return {
    hash: f.sha256, counts: t('scoreStudio.cluster.freezeCounts', { m: sum('mandatory'), p: sum('preferred'), o: sum('optional') }),
    checkText: !pc ? t('scoreStudio.cluster.freezeNone') : state === 'ok' ? t('scoreStudio.cluster.freezeOk', { n: pc.rows ?? 0 }) : pc.ok === false ? t('scoreStudio.cluster.freezeBad', { n: pc.mismatches?.length ?? 0 }) : t('scoreStudio.cluster.freezeBadOther'),
    bad: state === 'bad',
    compare: pc?.sha256_pre && pc?.sha256_post ? t('scoreStudio.cluster.freezeCompare', { pre: pc.sha256_pre.slice(0, 10), post: pc.sha256_post.slice(0, 10), same: t(pc.sha256_pre === pc.sha256_post ? 'scoreStudio.cluster.freezeSame' : 'scoreStudio.cluster.freezeDiff') }) : null,
  }
})
const onPick = (id: string, v: string) => emit('select', id, v === '' ? null : (v as Treatment))
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio.cluster.title')" data-testid="cluster-panel">
    <h3 class="text-sm font-semibold">{{ t('scoreStudio.cluster.title') }}</h3>
    <p class="text-xs text-text-dim">{{ t('scoreStudio.cluster.intro') }}</p>

    <div class="space-y-1 rounded-lg bg-panel-2 p-3 text-xs" role="region" :aria-label="t('scoreStudio.cluster.freezeTitle')" data-testid="freeze-panel">
      <h4 class="font-semibold">{{ t('scoreStudio.cluster.freezeTitle') }}</h4>
      <template v-if="fz">
        <p>{{ t('scoreStudio.cluster.freezeBody', { counts: fz.counts }) }}</p>
        <p :class="fz.bad ? 'font-medium text-status-failed' : 'text-text-dim'" :role="fz.bad ? 'alert' : undefined" data-testid="freeze-check">{{ fz.checkText }}</p>
        <p v-if="fz.compare" :class="fz.bad ? 'font-medium text-status-failed' : 'text-text-dim'" class="font-mono tabular-nums" data-testid="freeze-compare">{{ fz.compare }}</p>
        <p class="text-text-dim">{{ t('scoreStudio.cluster.freezeHash') }}: <TechDetail :text="fz.hash" /></p>
      </template>
      <p v-else class="text-text-dim">{{ t('scoreStudio.cluster.freezeMissing') }}</p>
      <p class="rounded border border-status-queued px-2 py-1 text-status-queued" role="note" data-testid="owner-only-note">{{ t('scoreStudio.cluster.ownerOnly') }}</p>
    </div>

    <p v-if="!views.length" class="text-xs text-text-dim" data-testid="cluster-none">{{ t('scoreStudio.cluster.none') }}</p>

    <div class="grid grid-cols-[minmax(0,1fr)] gap-3 2xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
    <article v-for="v in views" :key="v.id" class="space-y-3 rounded-lg border border-border p-3" :data-cluster="v.id" :aria-label="v.cueText + ' ' + v.spanText">
      <header class="flex flex-wrap items-center gap-x-3 gap-y-1">
        <h4 class="text-sm font-semibold">{{ v.cueText }}</h4>
        <span class="text-xs text-text-dim">{{ v.spanText }}</span>
        <span class="rounded border px-1.5 text-xs" :class="v.ownerRequired ? 'border-status-queued text-status-queued' : 'border-border text-text-dim'">{{ v.ownerRequired ? t('scoreStudio.cluster.ownerRequired') : t('scoreStudio.cluster.ownerNotRequired') }}</span>
      </header>

      <div class="space-y-1 text-xs">
        <p>{{ v.gapsText }}</p>
        <p :class="LABEL">{{ t('scoreStudio.cluster.gaps') }}</p>
        <ul class="flex flex-wrap gap-1" data-testid="gaps"><li v-for="(g, i) in v.gaps" :key="i" class="rounded border px-1.5 tabular-nums" :class="g.under ? 'border-status-queued' : 'border-border'" :title="g.under ? t('scoreStudio.cluster.underSixteenth') : undefined">{{ g.ms }}<span v-if="g.under" class="sr-only"> {{ t('scoreStudio.cluster.underSixteenth') }}</span></li></ul>
        <p>{{ v.capText }}</p>
      </div>

      <div class="space-y-0.5 text-xs" data-testid="treatment-info">
        <p><span :class="LABEL">{{ t('scoreStudio.cluster.treatment') }}: </span><span class="font-semibold">{{ v.treatText }}</span>
          <span class="text-text-dim"> ({{ t('scoreStudio.cluster.sourceLabel') }} <CodeText family="cluster.source" :code="v.source" />)</span></p>
        <p v-if="v.rule"><span :class="LABEL">{{ t('scoreStudio.cluster.why') }}: </span><CodeText family="cluster.rule" :code="v.rule" /></p>
        <p v-if="v.chosenBefore" class="text-text-dim">{{ t('scoreStudio.cluster.chosenBefore') }}</p>
        <p v-if="v.ownerApplied" class="text-text-dim">{{ t('scoreStudio.cluster.applied') }}</p>
        <p v-if="v.measuredText" data-testid="measured-line">{{ v.measuredText }}</p>
      </div>

      <div class="space-y-1">
        <h5 class="text-xs font-semibold" data-testid="unresolved-title">{{ v.unresolvedText }}</h5>
        <p v-if="!v.unresolved.length" class="text-xs text-text-dim">{{ t('scoreStudio.cluster.noUnresolved') }}</p>
        <ul v-else class="space-y-1 text-xs" data-testid="unresolved-list">
          <li v-for="u in v.unresolved" :key="u.id" class="rounded border border-border px-2 py-1" :data-hit="u.id">
            <span class="font-mono tabular-nums">{{ u.timeText }}</span> · {{ u.clsText }} · {{ u.stText }} ·
            <CodeText family="hits.reason" :code="u.reason" /><ReasonHelp :code="u.reason" />
            <span v-if="u.under" class="block text-text-dim">{{ t('scoreStudio.cluster.why') }}: <CodeText family="hits.reason" :code="u.under" /></span>
          </li>
        </ul>
      </div>

      <details class="text-xs">
        <summary class="cursor-pointer font-medium" :class="FOCUS">{{ t('scoreStudio.cluster.members') }}</summary>
        <div class="relative overflow-x-auto">
          <table class="mt-1 w-full min-w-[30rem] text-start">
            <thead><tr class="text-text-dim"><th scope="col" class="pe-2 text-start">{{ t('scoreStudio.cluster.time') }}</th><th scope="col" class="pe-2 text-start">{{ t('scoreStudio.cluster.cls') }}</th><th scope="col" class="pe-2 text-start">{{ t('scoreStudio.cluster.state') }}</th><th scope="col" class="pe-2 text-start">{{ t('scoreStudio.cluster.role') }}</th><th scope="col" class="text-start">{{ t('scoreStudio.cluster.error') }}</th></tr></thead>
            <tbody><tr v-for="m in v.members" :key="m.id" :data-hit="m.id">
              <td class="pe-2 font-mono tabular-nums">{{ m.timeText }}</td><td class="pe-2">{{ m.clsText }}</td><td class="pe-2">{{ m.stText }}</td>
              <td class="pe-2"><CodeText family="cluster.roleName" :code="m.role" /></td><td class="tabular-nums">{{ m.errText }}</td>
            </tr></tbody>
          </table>
        </div>
      </details>

      <fieldset class="space-y-2" :disabled="busy">
        <legend class="text-xs font-semibold">{{ t('scoreStudio.cluster.options') }}</legend>
        <p class="text-xs text-text-dim">{{ t('scoreStudio.cluster.optionsIntro') }}</p>
        <label class="flex items-start gap-2 text-xs"><input type="radio" class="mt-0.5 h-4 w-4" :class="FOCUS" :name="'vs-ct-' + v.id" value="" :checked="v.selected === ''" data-testid="opt-keep" @change="onPick(v.id, '')" />{{ t('scoreStudio.cluster.selectKeep') }}</label>
        <div v-for="o in v.options" :key="o.id" class="rounded border border-border p-2 text-xs" :data-option="o.id">
          <label v-if="o.selectable" class="flex items-start gap-2 font-semibold"><input type="radio" class="mt-0.5 h-4 w-4" :class="FOCUS" :name="'vs-ct-' + v.id" :value="o.value" :checked="v.selected === o.value" :data-testid="'opt-' + o.id" @change="onPick(v.id, o.value)" />{{ o.titleText }}</label>
          <p v-else class="font-semibold">{{ o.titleText }}</p>
          <p>{{ o.bodyText }}</p>
          <p class="text-text-dim">{{ o.costText }}</p>
          <p v-if="o.ownerOnly" class="font-medium text-status-queued">{{ t('scoreStudio.cluster.ownerOnly') }}</p>
          <TechDetail :text="o.backend" />
        </div>
        <p class="text-xs" role="status" data-testid="pending-line">{{ v.pendingText }}</p>
      </fieldset>
    </article>
    </div>
  </section>
</template>
