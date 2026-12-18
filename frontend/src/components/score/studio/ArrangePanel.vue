<script setup lang="ts">
// Arrangement: CPU-only preflight (conflicts with alternatives) BEFORE any generation, then "Arrange". Shows the GPU budget,
// job progress and the finished arrangement's provenance. Every number here comes from the backend; nothing is predicted.
import { computed, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { accentsAudioUrl } from '../../../api/videoScore'
import type { Arrangement, ArrangeBody, ExportGateInfo, GpuUse, Mode } from '../../../api/videoScore'
import type { ArrangeJobState, PreflightState } from '../../../stores/videoScore'
import { BTN, BTN_PRIMARY, CARD, FIELD, FOCUS, LABEL } from './studioUi'
import { formatUs } from './studioMath'
import { chanceView, nearChance } from './studioHits'
import ArrangementGrid from './ArrangementGrid.vue'
import CodeText from './CodeText.vue'
import { useLabels } from './studioLabels'
import TechDetail from './TechDetail.vue'

const props = defineProps<{
  projectId: string; mode: Mode; busy: boolean; planning: boolean; preflight: PreflightState | null; preflightCurrent: boolean
  opts: ArrangeBody; job: ArrangeJobState | null; rec: Arrangement | null; gate: ExportGateInfo | null; gpu: GpuUse | null
  accent: 'ai' | 'synthetic' | null; refused: string | null; available: 'unknown' | 'ok' | 'unavailable'; hitTimes: Record<string, number>
}>()
const emit = defineEmits<{ (e: 'plan'): void; (e: 'arrange', body: ArrangeBody): void; (e: 'dismiss'): void }>()
const { t } = useI18n()
const { labelOf } = useLabels()

const form = reactive<{ generate: ArrangeBody['generate']; accents: boolean; ai_accents: boolean; repaint: boolean; maxCalls: string; maxWall: string }>({
  generate: props.opts.generate, accents: props.opts.accents, ai_accents: props.opts.ai_accents, repaint: props.opts.repaint,
  maxCalls: props.opts.gpu_budget?.max_calls?.toString() ?? '', maxWall: props.opts.gpu_budget?.max_wall_s?.toString() ?? '',
})
const ackBlocking = ref(false)
// Which switches the mode honours (docs section 1): Emotional never uses accents / repaint; Scene Sync has opt-in toggles;
// Precision always has accents and repaint in its ladder, and AI-sliced accents stay an explicit opt-in.
const canAccents = computed(() => props.mode === 'scene_sync')
const canRepaint = computed(() => props.mode === 'scene_sync' || props.mode === 'precision')
const canAi = computed(() => props.mode === 'precision')
watch(() => props.mode, () => { if (!canAccents.value) form.accents = false; if (!canRepaint.value) form.repaint = false; if (!canAi.value) form.ai_accents = false })

const pre = computed(() => props.preflight?.data ?? null)
const blocking = computed(() => pre.value?.blocking_conflicts ?? [])
const running = computed(() => props.job?.status === 'requesting' || props.job?.status === 'running')
const natural = (v: string) => { const n = Number(v); return v.trim() !== '' && Number.isInteger(n) && n > 0 ? n : undefined }
const canArrange = computed(() => props.available !== 'unavailable' && props.preflightCurrent && !props.busy && !running.value && (blocking.value.length === 0 || ackBlocking.value))
function arrange() {
  const gpu_budget = { max_calls: natural(form.maxCalls), max_wall_s: natural(form.maxWall) }
  emit('arrange', {
    generate: form.generate, accents: canAccents.value && form.accents, ai_accents: canAi.value && form.ai_accents, repaint: canRepaint.value && form.repaint,
    require_feasible: blocking.value.length > 0 ? !ackBlocking.value : false, gpu_budget,
    ...(props.opts.cluster_treatments && Object.keys(props.opts.cluster_treatments).length ? { cluster_treatments: { ...props.opts.cluster_treatments } } : {}),
  })
}
const pct = computed(() => (props.job?.progress == null ? null : Math.round(props.job.progress * 100)))
const hitLabel = (id: string) => (props.hitTimes[id] !== undefined ? formatUs(props.hitTimes[id]) : '-')
const aggr = computed(() => props.rec?.report.aggregates ?? null)
const frac = (h: number | undefined, n: number | undefined) => (n === undefined ? '-' : `${h ?? 0}/${n}`)
const chance = computed(() => chanceView(props.rec?.report.chance_level))
const eligPct = computed(() => (aggr.value?.eligible_total ? (100 * (aggr.value.eligible_honoured ?? 0)) / aggr.value.eligible_total : null))
const nearC = computed(() => nearChance(eligPct.value, chance.value))
const placedIds = computed(() => aggr.value?.placed_not_verified ?? [])
const methods = computed(() => Object.entries(aggr.value?.methods ?? {}))
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio.arr.title')">
    <h3 class="text-sm font-semibold">{{ t('scoreStudio.arr.title') }}</h3>
    <p class="text-xs text-text-dim">{{ t(`scoreStudio.arr.modeNote.${mode}`) }}</p>
    <p v-if="available === 'unavailable'" role="alert" class="text-sm text-status-queued">{{ t('scoreStudio.arr.unavailableBody') }}</p>

    <fieldset class="space-y-2" :disabled="running">
      <legend class="sr-only">{{ t('scoreStudio.arr.options') }}</legend>
      <div class="grid gap-2 sm:grid-cols-3">
        <div><label :class="LABEL" for="vs-arr-gen">{{ t('scoreStudio.arr.generate') }}</label>
          <select id="vs-arr-gen" v-model="form.generate" :class="FIELD"><option value="missing">{{ t('scoreStudio.arr.gen.missing') }}</option><option value="all">{{ t('scoreStudio.arr.gen.all') }}</option><option value="none">{{ t('scoreStudio.arr.gen.none') }}</option></select></div>
        <div><label :class="LABEL" for="vs-arr-calls">{{ t('scoreStudio.arr.maxCalls') }}</label><input id="vs-arr-calls" v-model="form.maxCalls" type="number" min="1" inputmode="numeric" :class="FIELD" :placeholder="t('scoreStudio.arr.capDefault')" /></div>
        <div><label :class="LABEL" for="vs-arr-wall">{{ t('scoreStudio.arr.maxWall') }}</label><input id="vs-arr-wall" v-model="form.maxWall" type="number" min="1" inputmode="numeric" :class="FIELD" :placeholder="t('scoreStudio.arr.capDefault')" /></div>
      </div>
      <p class="text-xs text-text-dim">{{ t('scoreStudio.arr.tightenOnly') }}</p>
      <div class="flex flex-wrap gap-x-5 gap-y-1.5">
        <label class="flex items-center gap-2 text-sm" :class="!canAccents && 'opacity-60'"><input v-model="form.accents" type="checkbox" class="h-4 w-4" :class="FOCUS" :disabled="!canAccents" />{{ t('scoreStudio.arr.accents') }}</label>
        <label class="flex items-center gap-2 text-sm" :class="!canRepaint && 'opacity-60'"><input v-model="form.repaint" type="checkbox" class="h-4 w-4" :class="FOCUS" :disabled="!canRepaint" />{{ t('scoreStudio.arr.repaint') }}</label>
        <label class="flex items-center gap-2 text-sm" :class="!canAi && 'opacity-60'"><input v-model="form.ai_accents" type="checkbox" class="h-4 w-4" :class="FOCUS" :disabled="!canAi" />{{ t('scoreStudio.arr.aiAccents') }}</label>
      </div>
      <p v-if="canRepaint" class="rounded border border-status-queued px-2 py-1 text-xs text-status-queued" role="note" data-testid="repaint-warning">{{ t('scoreStudio.arr.repaintWarn') }}</p>
      <p class="text-xs text-text-dim">{{ t('scoreStudio.arr.toggleNote') }}</p>
    </fieldset>

    <div class="flex flex-wrap items-center gap-2">
      <button type="button" :class="BTN" :disabled="busy || planning || running || available === 'unavailable'" @click="emit('plan')">{{ planning ? t('scoreStudio.arr.planning') : t('scoreStudio.arr.planOnly') }}</button>
      <button type="button" :class="BTN_PRIMARY" :disabled="!canArrange" @click="arrange">{{ t('scoreStudio.arr.run') }}</button>
      <span class="text-xs text-text-dim">{{ t('scoreStudio.arr.planOnlyNote') }}</span>
    </div>
    <p v-if="!preflightCurrent" class="text-xs text-text-dim" role="status">{{ preflight ? t('scoreStudio.arr.preflightStale') : t('scoreStudio.arr.needPlan') }}</p>
    <p v-if="refused" role="alert" class="text-sm text-status-failed">{{ t('scoreStudio.arr.refused') }} <TechDetail :text="refused" /></p>

    <div v-if="pre" class="space-y-2 rounded-lg bg-panel-2 p-3" role="region" :aria-label="t('scoreStudio.arr.preflight')">
      <div class="flex flex-wrap items-center gap-2">
        <h4 class="text-xs font-semibold">{{ t('scoreStudio.arr.preflight') }}</h4>
        <span class="rounded border px-1.5 text-xs" :class="pre.ok_for_gpu ? 'border-status-done text-status-done' : 'border-status-failed text-status-failed'">{{ pre.ok_for_gpu ? t('scoreStudio.arr.okForGpu') : t('scoreStudio.arr.notOkForGpu') }}</span>
      </div>
      <ul v-if="pre.cues?.length" class="space-y-0.5 text-xs">
        <li v-for="(c, ci) in pre.cues" :key="c.cue_id" class="flex flex-wrap gap-x-3"><span class="font-mono tabular-nums">{{ t('scoreStudio.arr.cueN', { n: ci + 1 }) }}</span>
          <span v-if="c.gen_bpm !== undefined">{{ t('scoreStudio.arr.bpm', { bpm: c.gen_bpm }) }}</span><span v-if="c.meter !== undefined">{{ t('scoreStudio.arr.meter', { m: c.meter }) }}</span>
          <span :class="c.feasible === false ? 'text-status-failed' : 'text-text-dim'">{{ c.feasible === false ? t('scoreStudio.arr.infeasible') : t('scoreStudio.arr.feasible') }}</span><TechDetail :text="c.summary" /></li>
      </ul>
      <p v-if="!pre.conflicts?.length" class="text-xs text-text-dim">{{ t('scoreStudio.arr.noConflicts') }}</p>
      <ul v-else class="space-y-2">
        <li v-for="c in pre.conflicts" :key="c.id" class="rounded border px-2 py-1.5 text-xs" :class="blocking.some((b) => b.id === c.id) ? 'border-status-failed' : 'border-border'">
          <p><span class="font-semibold"><CodeText family="hits.reason" :code="c.code" /></span>
            <span v-if="blocking.some((b) => b.id === c.id)" class="ms-1 text-status-failed">{{ t('scoreStudio.arr.blocking') }}</span></p>
          <p v-if="c.detail" class="text-text-dim"><TechDetail :text="c.detail" /></p>
          <p class="text-text-dim">{{ t('scoreStudio.arr.hitsAffected') }}: <span class="font-mono tabular-nums">{{ c.hit_ids.map(hitLabel).join(', ') }}</span></p>
          <div v-if="c.alternatives?.length"><span :class="LABEL">{{ t('scoreStudio.arr.alternatives') }}</span>
            <ul class="list-disc ps-5"><li v-for="a in c.alternatives" :key="a.id"><CodeText family="altKind" :code="a.kind" /> <TechDetail :text="a.description" /></li></ul></div>
          <p v-else class="text-text-dim">{{ t('scoreStudio.hits.noAlt') }}</p>
        </li>
      </ul>
      <p v-if="pre.conflicts?.length" class="text-xs text-text-dim">{{ t('scoreStudio.arr.suggestionsOnly') }}</p>
      <label v-if="blocking.length" class="flex items-start gap-2 text-sm"><input v-model="ackBlocking" type="checkbox" class="mt-0.5 h-4 w-4" :class="FOCUS" />{{ t('scoreStudio.arr.ackBlocking') }}</label>
    </div>

    <div v-if="job" class="space-y-1 rounded-lg bg-panel-2 p-3" role="status" aria-live="polite">
      <div class="flex flex-wrap items-center gap-2 text-sm">
        <span class="font-medium"><CodeText family="arr.job" :code="job.status" /></span>
        <TechDetail v-if="job.jobId !== null" :text="String(job.jobId)" />
        <span v-if="job.stage" class="text-xs text-text-dim"><CodeText family="arr.stage" :code="job.stage" /></span>
        <button v-if="job.status === 'done' || job.status === 'failed'" type="button" :class="[BTN, 'ms-auto']" @click="emit('dismiss')">{{ t('scoreStudio.arr.dismiss') }}</button>
      </div>
      <div v-if="job.status === 'running'" class="h-2 w-full overflow-hidden rounded bg-hover" role="progressbar" :aria-valuenow="pct ?? undefined" aria-valuemin="0" aria-valuemax="100" :aria-label="t('scoreStudio.arr.progress')">
        <div class="h-full bg-accent1-strong transition-[width]" :class="pct === null && 'w-1/3 animate-pulse'" :style="pct !== null ? { width: pct + '%' } : undefined"></div></div>
      <p v-if="job.status === 'failed'" role="alert" class="text-sm text-status-failed">{{ t('scoreStudio.arr.jobFailed') }} <TechDetail :text="job.error" /></p>
      <p v-if="job.status === 'done'" class="text-xs text-text-dim">{{ t('scoreStudio.arr.jobDone') }}</p>
    </div>

    <dl class="grid grid-cols-2 gap-x-4 gap-y-1 text-sm sm:grid-cols-4" :aria-label="t('scoreStudio.arr.gpu')">
      <div class="col-span-2 sm:col-span-4"><dt :class="LABEL">{{ t('scoreStudio.arr.gpu') }}</dt></div>
      <template v-if="gpu">
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.arr.calls') }}</dt><dd class="font-semibold tabular-nums">{{ gpu.calls ?? 0 }} / {{ gpu.budget?.max_calls ?? '?' }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.arr.seconds') }}</dt><dd class="font-semibold tabular-nums">{{ Math.round(gpu.wall_s ?? 0) }} / {{ gpu.budget?.max_wall_s ?? '?' }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.arr.refusedCalls') }}</dt><dd class="font-semibold tabular-nums">{{ gpu.refused_calls ?? 0 }}</dd></div>
        <div v-if="gpu.exceeded || gpu.code"><dt class="text-xs text-text-dim">{{ t('scoreStudio.arr.exceeded') }}</dt><dd class="font-semibold text-status-failed"><CodeText v-if="gpu.code" family="gpuCode" :code="gpu.code" /><template v-else>{{ t('scoreStudio.arr.exceededYes') }}</template></dd></div>
      </template>
      <div v-else class="col-span-2 sm:col-span-4"><dd class="text-xs text-text-dim">{{ t('scoreStudio.arr.gpuNone') }}</dd></div>
    </dl>

    <div v-if="rec" class="space-y-2 border-t border-border pt-3">
      <div class="flex flex-wrap items-center gap-2 text-xs">
        <span class="font-semibold"><CodeText family="arr.kind" :code="rec.kind" /></span>
        <span class="text-text-dim"><CodeText family="mode" :code="rec.mode" /></span>
        <TechDetail :text="rec.config_hash" />
        <span v-if="rec.stale" class="rounded border border-status-queued px-1.5 text-status-queued" role="status">{{ t('scoreStudio.arr.stale') }}</span>
        <span v-if="rec.status !== 'done'" class="rounded border border-status-queued px-1.5 text-status-queued"><CodeText family="arr.recStatus" :code="rec.status" /></span>
      </div>
      <p v-if="rec.report.labels?.fixture" class="text-xs font-medium text-status-queued" role="note">{{ t('scoreStudio.arr.fixture') }} <TechDetail :text="rec.report.labels.adapter" /></p>
      <dl v-if="aggr" class="grid grid-cols-2 gap-x-4 gap-y-1 text-sm sm:grid-cols-3">
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.mandatory') }}</dt><dd class="font-semibold tabular-nums">{{ frac(aggr.mandatory_honoured, aggr.mandatory_total) }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.eligible') }}</dt><dd class="font-semibold tabular-nums">{{ frac(aggr.eligible_honoured, aggr.eligible_total) }}</dd></div>
        <div><dt class="text-xs text-text-dim">{{ t('scoreStudio.sum.optional') }}</dt><dd class="font-semibold tabular-nums">{{ frac(aggr.optional_honoured, aggr.optional_total) }}</dd></div>
      </dl>
      <p v-if="aggr?.honoured_rule" class="text-xs" data-testid="arr-rule">{{ t('scoreStudio.sum.rule') }} <TechDetail :text="aggr.honoured_rule" /></p>
      <p v-if="placedIds.length" class="rounded border border-status-queued px-2 py-1 text-xs text-status-queued" role="status" data-testid="arr-placed">{{ t('scoreStudio.sum.placedNote', { n: placedIds.length }) }} <span class="font-mono tabular-nums">{{ placedIds.map(hitLabel).join(', ') }}</span></p>
      <p v-if="aggr?.hit_numbers_informational_only" class="text-xs text-text-dim">{{ t('scoreStudio.arr.infoOnly') }}</p>
      <ul v-if="methods.length" class="flex flex-wrap gap-x-4 text-xs text-text-dim"><li v-for="[m, n] in methods" :key="m"><CodeText family="ladder" :code="m" />: {{ n }}</li></ul>
      <div v-if="chance" class="text-xs text-text-dim" data-testid="arr-chance">
        <p>{{ t('scoreStudio.sum.chance', { event: chance.eventPct ?? '-', confirm: chance.confirmPct ?? '-', tol: chance.toleranceMs ?? '-' }) }}</p>
        <p :class="nearC && 'font-medium text-status-queued'">{{ nearC ? t('scoreStudio.sum.nearChance') : t('scoreStudio.sum.chanceNote') }}</p>
      </div>
      <p class="text-xs text-text-dim">{{ t('scoreStudio.sum.engineering') }}</p>
      <ArrangementGrid :cues="rec.report.cues ?? []" />
      <p class="text-xs text-text-dim">{{ t('scoreStudio.arr.listening', { state: labelOf('arr.listeningState', rec.report.continuity?.listening_approval ?? 'pending') }) }}</p>
      <p v-if="gate && gate.applied === false" class="text-xs text-text-dim">{{ t('scoreStudio.export.gateNotApplied') }}</p>
      <div v-if="accent" class="space-y-1">
        <p class="text-xs"><span class="rounded border border-status-queued px-1.5 text-status-queued">{{ accent === 'ai' ? t('scoreStudio.arr.accentAi') : t('scoreStudio.arr.accentSynth') }}</span>
          <span class="ms-2 text-text-dim">{{ t('scoreStudio.arr.accentStem') }}</span></p>
        <audio controls preload="none" :src="accentsAudioUrl(projectId)" class="w-full" :aria-label="t('scoreStudio.arr.accentStem')"></audio>
      </div>
      <p v-else-if="rec.report.accent_layer === false" class="text-xs text-text-dim">{{ t('scoreStudio.arr.noAccentLayer') }}</p>
    </div>
    <p v-else-if="available === 'ok'" class="text-xs text-text-dim">{{ t('scoreStudio.arr.none') }}</p>
  </section>
</template>
