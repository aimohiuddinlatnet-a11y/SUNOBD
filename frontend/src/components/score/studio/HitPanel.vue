<script setup lang="ts">
// Hit points with their class, honoured/unresolved state and the MEASURED error (ms and frames) against the tolerance band.
// The selected unresolved hit can be sent for an intelligent correction; success is never claimed here: only a new measured
// report can say it.
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { CorrectStrategy, HitClass, Mode } from '../../../api/videoScore'
import type { CorrectionState } from '../../../stores/videoScore'
import { formatUs } from './studioMath'
import { accentKind, accentTrials, barEditFacts, gridRefusalFacts, ladderBadge } from './studioHits'
import type { Band, HitRow } from './studioHits'
import ErrorGauge from './ErrorGauge.vue'
import HitBadge from './HitBadge.vue'
import HitClassSelect from './HitClassSelect.vue'
import LadderBadge from './LadderBadge.vue'
import CodeText from './CodeText.vue'
import ReasonHelp from './ReasonHelp.vue'
import TechDetail from './TechDetail.vue'
import { useLabels } from './studioLabels'
import { BTN_PRIMARY, CARD, FIELD, FOCUS, LABEL } from './studioUi'

const props = defineProps<{
  rows: HitRow[]; band: Band; selectedId: string | null; busy: boolean
  correction: CorrectionState | null; arrangement: 'unknown' | 'ok' | 'unavailable'; mode: Mode
}>()
const emit = defineEmits<{
  (e: 'select', id: string | null): void
  (e: 'classify', id: string, cls: HitClass): void
  (e: 'correct', id: string, strategy: CorrectStrategy): void
  (e: 'dismiss'): void
}>()
const { t } = useI18n()
const { labelOf } = useLabels()
const strategy = ref<CorrectStrategy>('auto')
// Emotional accepts only auto / warp (backend 400 otherwise); accent needs a hit that allows an accent.
const STRATEGIES = computed<CorrectStrategy[]>(() => (props.mode === 'emotional' ? ['auto', 'warp'] : ['auto', 'warp', 'bar_edit', 'repaint', 'accent']))
const strategyOk = (s: CorrectStrategy) => !(s === 'accent' && sel.value?.hit.accent_ok === false)
const dataStrategy = computed(() => (STRATEGIES.value.includes(strategy.value) && strategyOk(strategy.value) ? strategy.value : 'auto'))
const sel = computed(() => props.rows.find((r) => r.hit.id === props.selectedId) ?? null)
const canCorrect = computed(() => !!sel.value && (sel.value.state === 'unresolved' || sel.value.state === 'placed' || sel.value.state === 'unmeasured' || sel.value.state === 'accepted') && !props.busy
  && props.correction?.status !== 'requesting' && props.correction?.status !== 'running')
watch(() => props.selectedId, () => emit('dismiss'))

const sgn = (n: number) => (n > 0 ? '+' : '') + n
const errText = (ms: number | null) => (ms === null ? t('scoreStudio.hits.noMeasure') : t('scoreStudio.hits.ms', { ms: sgn(Number(ms.toFixed(1))) }))
const frText = (r: HitRow) => (r.errorFrames === null ? '' : t('scoreStudio.hits.frames', { n: sgn(r.errorFrames) }))
const num = (v: number | null | undefined, d = 1) => (v == null ? '-' : v.toFixed(d))
const trials = computed(() => accentTrials(sel.value?.report?.attempts))
const placedKind = computed(() => accentKind(sel.value?.report?.attempts))
const isAccent = computed(() => (sel.value?.method ?? sel.value?.report?.step?.method ?? '').toString().startsWith('ACCENT') || trials.value.length > 0)
const barFacts = computed(() => barEditFacts(sel.value?.report?.attempts))
const gridRef = computed(() => gridRefusalFacts(sel.value?.report?.attempts))
const corrAfter = computed(() => (props.correction?.status === 'done' && sel.value ? sel.value : null))
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio.hits.title')">
    <div class="flex flex-wrap items-center gap-2">
      <h3 class="text-sm font-semibold">{{ t('scoreStudio.hits.title') }}</h3>
      <span class="text-xs text-text-dim">{{ rows.length }}</span>
    </div>
    <p class="text-xs text-text-dim">{{ t(band.frameKnown ? 'scoreStudio.hits.band' : 'scoreStudio.hits.bandNoFps', { ms: band.ms.toFixed(1), frame: band.frameMs === null ? '-' : band.frameMs.toFixed(1) }) }}</p>
    <p v-if="!rows.length" class="text-sm text-text-dim">{{ t('scoreStudio.hits.none') }}</p>
    <div v-else class="relative max-h-72 overflow-auto rounded-lg border border-border">
      <table class="w-full text-sm">
        <thead class="sticky top-0 bg-panel text-xs text-text-dim">
          <tr>
            <th scope="col" class="px-2 py-1 text-start font-medium">{{ t('scoreStudio.hits.time') }}</th>
            <th scope="col" class="px-2 py-1 text-start font-medium">{{ t('scoreStudio.hits.state') }}</th>
            <th scope="col" class="px-2 py-1 text-start font-medium">{{ t('scoreStudio.hits.step') }}</th>
            <th scope="col" class="px-2 py-1 text-end font-medium">{{ t('scoreStudio.hits.measured') }}</th>
            <th scope="col" class="px-2 py-1 text-start font-medium"><span class="sr-only">{{ t('scoreStudio.hits.band', { ms: band.ms.toFixed(1), frame: '' }) }}</span></th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in rows" :key="r.hit.id" class="border-t border-border" :class="r.hit.id === selectedId && 'bg-hover'">
            <td class="px-2 py-1"><button type="button" class="rounded px-1 font-mono tabular-nums hover:underline" :class="FOCUS" :aria-pressed="r.hit.id === selectedId" @click="emit('select', r.hit.id === selectedId ? null : r.hit.id)">{{ formatUs(r.hit.target_us) }}</button></td>
            <td class="px-2 py-1"><HitBadge :cls="r.cls" :state="r.state" /></td>
            <td class="px-2 py-1"><LadderBadge :kind="ladderBadge(r)" /></td>
            <td class="px-2 py-1 text-end tabular-nums">
              <span v-if="r.errorMs !== null">{{ errText(r.errorMs) }}<span v-if="frText(r)" class="text-text-dim"> ({{ frText(r) }})</span></span>
              <span v-else class="text-text-dim">{{ t('scoreStudio.hits.noMeasure') }}</span>
            </td>
            <td class="px-2 py-1"><ErrorGauge :error-ms="r.errorMs" :band="band" /><span v-if="r.withinBand !== null" class="sr-only">{{ r.withinBand ? t('scoreStudio.hits.inBand') : t('scoreStudio.hits.outBand') }}</span></td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="sel" class="space-y-3 rounded-lg bg-panel-2 p-3" role="region" :aria-label="formatUs(sel.hit.target_us)">
      <div class="flex flex-wrap items-center gap-3">
        <span class="font-mono text-sm tabular-nums">{{ formatUs(sel.hit.target_us) }}</span>
        <span class="text-xs text-text-dim"><CodeText family="hitKind" :code="sel.hit.kind" /></span>
        <HitBadge :cls="sel.cls" :state="sel.state" />
        <LadderBadge :kind="ladderBadge(sel)" />
      </div>
      <dl v-if="sel.report" class="grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
        <div><dt :class="LABEL">{{ t('scoreStudio.hits.target') }}</dt><dd class="font-mono tabular-nums">{{ formatUs(sel.hit.target_us) }}</dd></div>
        <div><dt :class="LABEL">{{ t('scoreStudio.hits.achieved') }}</dt><dd class="font-mono tabular-nums">{{ sel.measuredUs !== null ? formatUs(sel.measuredUs) : t('scoreStudio.hits.noMeasure') }}</dd></div>
        <div v-if="sel.report?.event_confidence != null"><dt :class="LABEL">{{ t('scoreStudio.hits.confidence') }}</dt><dd class="tabular-nums">{{ sel.report.event_confidence.toFixed(2) }}</dd></div>
        <div v-if="sel.report?.tolerance_ms != null"><dt :class="LABEL">{{ t('scoreStudio.hits.tolerance') }}</dt><dd class="tabular-nums">{{ t('scoreStudio.hits.ms', { ms: sel.report.tolerance_ms }) }}</dd></div>
        <div v-if="sel.report?.config_hash" class="col-span-2"><dt :class="LABEL">{{ t('scoreStudio.hits.configHash') }}</dt><dd><TechDetail :text="sel.report.config_hash" /></dd></div>
      </dl>
      <div v-if="sel.state === 'placed'" class="space-y-1 rounded border border-status-queued p-2 text-xs" role="note">
        <p class="font-semibold text-status-queued">{{ t('scoreStudio.mix.placedTitle') }}</p>
        <p>{{ t('scoreStudio.mix.placedBody') }}</p>
      </div>
      <div v-if="sel.mix" class="space-y-1 text-xs" data-testid="mix-confirmation">
        <span :class="LABEL">{{ t('scoreStudio.mix.title') }}</span>
        <dl class="grid grid-cols-2 gap-x-4 gap-y-1">
          <div><dt :class="LABEL">{{ t('scoreStudio.mix.confirmed') }}</dt><dd :class="sel.mix.confirmed ? 'text-status-done' : 'text-status-failed'">{{ sel.mix.confirmed ? t('scoreStudio.mix.yes') : t('scoreStudio.mix.no') }}</dd></div>
          <div v-if="!sel.mix.confirmed && sel.mix.reason"><dt :class="LABEL">{{ t('scoreStudio.mix.failed') }}</dt><dd><CodeText family="mix.why" :code="sel.mix.reason" /></dd></div>
          <div><dt :class="LABEL">{{ t('scoreStudio.mix.step') }}</dt><dd class="tabular-nums">{{ sel.mix.step_db == null ? '-' : t('scoreStudio.mix.db', { v: num(sel.mix.step_db) }) }}<span v-if="sel.mix.steps_db" class="text-text-dim"> ({{ Object.entries(sel.mix.steps_db).map(([w, v]) => t('scoreStudio.mix.windowStep', { w, v: num(v) })).join(', ') }})</span></dd></div>
          <div><dt :class="LABEL">{{ t('scoreStudio.mix.flux') }}</dt><dd class="tabular-nums">{{ num(sel.mix.flux_z) }}</dd></div>
          <div v-if="sel.mix.post_dbfs != null"><dt :class="LABEL">{{ t('scoreStudio.mix.post') }}</dt><dd class="tabular-nums">{{ t('scoreStudio.mix.dbfs', { v: num(sel.mix.post_dbfs) }) }}</dd></div>
        </dl>
        <p class="text-text-dim">{{ t('scoreStudio.mix.rule') }}</p>
      </div>
      <div v-if="isAccent" class="space-y-1 text-xs" data-testid="accent-facts">
        <p><span class="rounded border border-status-queued px-1.5 text-status-queued">{{ t('scoreStudio.mix.syntheticAccent') }}</span>
          <span v-if="placedKind" class="ms-2">{{ t('scoreStudio.mix.accentKind', { kind: labelOf('accentKind', placedKind) }) }}</span></p>
        <div v-for="(g, gi) in trials" :key="gi">
          <p class="font-semibold">{{ t('scoreStudio.mix.candidate', { kind: labelOf('accentKind', g.kind) }) }}<span v-if="g.honoured && g.audibleKind" class="text-status-done"> - {{ t('scoreStudio.mix.audibleKind', { kind: labelOf('accentKind', g.audibleKind) }) }}</span></p>
          <ul class="list-disc ps-5"><li v-for="(tr, ti) in g.trials" :key="ti">{{ t('scoreStudio.mix.trial', { level: tr.level_db == null ? '-' : '+' + tr.level_db, step: num(tr.step_db), flux: num(tr.flux_z), res: tr.confirmed ? t('scoreStudio.mix.audible') : t('scoreStudio.mix.inaudible') }) }}<span v-if="tr.capped_by" class="text-text-dim"> (<CodeText family="capped" :code="tr.capped_by" />)</span></li></ul>
        </div>
      </div>
      <p v-if="barFacts" class="text-xs text-text-dim">{{ t('scoreStudio.grid.barFacts', { gap: Math.round(barFacts.gapMs), bar: Math.round(barFacts.barMs) }) }}</p>
      <p v-if="gridRef" class="text-xs text-text-dim">{{ t('scoreStudio.grid.refusalFacts', { code: labelOf('grid.refusal', gridRef.refusal), measured: num(gridRef.bpmMeasured), gen: num(gridRef.genBpm, 0), drift: num(gridRef.driftPct) }) }}</p>
      <div v-if="sel.report?.attempts?.length">
        <span :class="LABEL">{{ t('scoreStudio.hits.attempts') }}</span>
        <ul class="list-disc ps-5 text-xs"><li v-for="(a, i) in sel.report.attempts" :key="i"><CodeText family="ladder" :code="a.step" />: <CodeText family="attemptResult" :code="a.result" /><span v-if="a.reason" class="text-text-dim"> (<CodeText family="hits.reason" :code="a.reason" />)</span></li></ul>
      </div>
      <div class="max-w-xs"><HitClassSelect :hit-id="sel.hit.id" :cls="sel.cls" :disabled="busy" @change="emit('classify', sel.hit.id, $event)" /></div>
      <p class="text-xs text-text-dim">{{ t('scoreStudio.hits.classHelp') }}</p>
      <div v-if="sel.state === 'unresolved' || sel.state === 'accepted' || sel.state === 'placed'" class="space-y-1 text-sm">
        <p><span :class="LABEL">{{ sel.state === 'placed' ? t('scoreStudio.mix.whyPlaced') : t('scoreStudio.hits.reasonLabel') }}: </span><CodeText v-if="sel.reason" family="hits.reason" :code="sel.reason" /><template v-else>{{ t('scoreStudio.hits.noReason') }}</template><ReasonHelp v-if="sel.reason" :code="sel.reason" class="ms-1" /></p>
        <p v-if="sel.report?.underlying_reason && sel.report.underlying_reason !== sel.reason" class="text-xs text-text-dim"><span :class="LABEL">{{ t('scoreStudio.cluster.why') }}: </span><CodeText family="hits.reason" :code="sel.report.underlying_reason" /></p>
        <p v-if="sel.report?.detail" class="text-xs text-text-dim"><span :class="LABEL">{{ t('scoreStudio.hits.detailLabel') }}: </span><TechDetail :text="typeof sel.report.detail === 'string' ? sel.report.detail : JSON.stringify(sel.report.detail)" /></p>
        <div>
          <span :class="LABEL">{{ t('scoreStudio.hits.altLabel') }}</span>
          <ul v-if="sel.report?.alternatives?.length" class="list-disc ps-5 text-xs"><li v-for="a in sel.report.alternatives" :key="a.id"><CodeText family="altKind" :code="a.code" /> <TechDetail :text="a.label" /></li></ul>
          <p v-else class="text-xs text-text-dim">{{ t('scoreStudio.hits.noAlt') }}</p>
        </div>
      </div>

      <div v-if="sel.state !== 'honoured' && sel.state !== 'excluded'" class="space-y-2 border-t border-border pt-3">
        <h4 class="text-xs font-semibold">{{ t('scoreStudio.corr.title') }}</h4>
        <div class="grid gap-2 sm:grid-cols-[1fr_auto] sm:items-end">
          <div><label :class="LABEL" for="vs-corr-s">{{ t('scoreStudio.corr.strategy') }}</label>
            <select id="vs-corr-s" v-model="strategy" :class="FIELD"><option v-for="s in STRATEGIES" :key="s" :value="s" :disabled="!strategyOk(s)">{{ t(`scoreStudio.corr.${s}`) }}</option></select></div>
          <button type="button" :class="BTN_PRIMARY" :disabled="!canCorrect" @click="emit('correct', sel.hit.id, dataStrategy)">{{ t('scoreStudio.corr.run') }}</button>
        </div>
        <p class="text-xs text-text-dim">{{ t('scoreStudio.corr.neighbours') }}</p>
        <p v-if="arrangement === 'unavailable' || correction?.status === 'unavailable'" role="alert" class="text-sm text-status-queued">{{ t('scoreStudio.corr.unavailable') }}</p>
        <p v-else-if="correction && correction.hitId === sel.hit.id && correction.status === 'requesting'" role="status" class="text-sm text-text-dim">{{ t('scoreStudio.corr.requesting') }}</p>
        <p v-else-if="correction && correction.hitId === sel.hit.id && correction.status === 'running'" role="status" class="text-sm text-text-dim">{{ t('scoreStudio.corr.running', { id: String(correction.jobId) }) }}</p>
        <p v-else-if="correction && correction.hitId === sel.hit.id && correction.status === 'failed'" role="alert" class="text-sm text-status-failed">{{ t('scoreStudio.corr.failed') }} <TechDetail :text="correction.error" /></p>
        <div v-else-if="corrAfter && correction?.hitId === corrAfter.hit.id" role="status" class="text-sm">
          <p class="text-text-dim">{{ t('scoreStudio.corr.done') }}</p>
          <p v-if="corrAfter.state === 'honoured'" class="text-status-done">{{ t('scoreStudio.corr.nowHonoured', { err: corrAfter.errorMs === null ? '-' : errText(corrAfter.errorMs) }) }}</p>
          <p v-else-if="corrAfter.state === 'unmeasured'" class="text-text-dim">{{ t('scoreStudio.corr.noReport') }}</p>
          <p v-else class="text-status-failed">{{ t('scoreStudio.corr.nowUnresolved') }}</p>
        </div>
      </div>
    </div>
    <p v-else-if="rows.length" class="text-xs text-text-dim">{{ t('scoreStudio.hits.select') }}</p>
  </section>
</template>
