<script setup lang="ts">
// Remaster presets (DSP, loudness-matched A/B), seamless loop export and an objective source-vs-output check for one
// library track. All audio work is done by the backend (app/api/routes_remix.py); results are new library tracks.
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import * as remixApi from '../../api/remix'
import type { RemasterPreset, RemasterResult, PreservationResult, LyricRepaintPlan, LyricCompareResult, ContinuePlan, SeamResult } from '../../api/remix'
import { lyricSections } from '../../api/remix'
import { useGenQueueStore } from '../../stores/genQueue'
import { listTracks } from '../../api/tracks'
import type { SavedTrack } from '../../api/tracks'
import WaveformPlayer from '../shared/WaveformPlayer.vue'

const props = defineProps<{ trackId: number }>()
const { t } = useI18n()
const expanded = ref(false)
const busy = ref('')
const error = ref('')
const preset = ref<RemasterPreset>('normal')
const remastered = ref<RemasterResult | null>(null)
const loopMessage = ref('')
const loopStart = ref(0)
const loopEnd = ref<number | null>(null)
const loopFade = ref(40)
const tracks = ref<SavedTrack[]>([])
const otherId = ref<number | null>(null)
const comparison = ref<PreservationResult | null>(null)
const others = computed(() => tracks.value.filter((x) => x.id !== props.trackId))
const me = computed(() => tracks.value.find((x) => x.id === props.trackId))
const sections = computed(() => lyricSections(me.value?.lyrics ?? ''))
// REM-008: change the lyrics of one section
const lyricSection = ref(0)
const lyricText = ref('')
const lyricStart = ref<number | null>(null)
const lyricEnd = ref<number | null>(null)
const lyricPlan = ref<LyricRepaintPlan | null>(null)
const lyricMessage = ref('')
const lyricOutId = ref<number | null>(null)
const lyricCompare = ref<LyricCompareResult | null>(null)
// REM-005: continuation preview and adjustable boundary
const contBoundary = ref<number | null>(null)
const contExtra = ref(10)
const contSnap = ref(false)
const contPlan = ref<ContinuePlan | null>(null)
const contMessage = ref('')
const contOutId = ref<number | null>(null)
const contSeam = ref<SeamResult | null>(null)
const queue = useGenQueueStore()
onMounted(async () => { try { tracks.value = await listTracks() } catch { tracks.value = [] }; pickSection() })

async function guard(name: string, fn: () => Promise<void>): Promise<void> {
  busy.value = name; error.value = ''
  try { await fn() } catch (e) { error.value = t('remix.failed', { error: e instanceof Error ? e.message : String(e) }) } finally { busy.value = '' }
}
const runRemaster = () => guard('remaster', async () => { remastered.value = await remixApi.remaster(props.trackId, preset.value) })
const runLoop = () => guard('loop', async () => {
  const r = await remixApi.makeLoop(props.trackId, loopStart.value, loopEnd.value, loopFade.value)
  loopMessage.value = t('remix.loopDone', { sec: r.report.loop_seconds, before: r.report.before_wrap_db, after: r.report.after_wrap_db })
})
const runCompare = () => guard('compare', async () => {
  if (otherId.value !== null) comparison.value = await remixApi.comparePreservation(props.trackId, otherId.value)
})
function pickSection(): void {
  lyricText.value = (sections.value[lyricSection.value]?.lines ?? []).join('\n')
  lyricPlan.value = null; lyricCompare.value = null; lyricMessage.value = ''
}
const runLyricPlan = () => guard('lyricPlan', async () => {
  lyricPlan.value = await remixApi.planLyricRepaint(props.trackId, lyricSection.value, lyricText.value, lyricStart.value, lyricEnd.value)
  lyricStart.value = lyricPlan.value.interval.start_s; lyricEnd.value = lyricPlan.value.interval.end_s
})
async function sourceBlob(): Promise<Blob> {
  const r = await fetch(`/api/tracks/${props.trackId}/audio`)
  if (!r.ok) throw new Error(`HTTP ${r.status}`)
  return r.blob()
}
const submitLyric = () => guard('lyricRun', async () => {
  const plan = lyricPlan.value
  if (!plan) return
  const req: Record<string, unknown> = { ...plan.request, repainting_start: lyricStart.value ?? plan.interval.start_s, repainting_end: lyricEnd.value ?? plan.interval.end_s }
  const jobs = await queue.submit('ace_step', [{ request: req, takes: 1, save: { title: `${me.value?.title || '#' + props.trackId} (new lyrics)`, lyrics: plan.merged_lyrics, style: String(req.prompt ?? ''), params: { prompt: req.prompt, model: req.model, ref_track_id: props.trackId } } }], await sourceBlob(), `track_${props.trackId}.wav`)
  lyricMessage.value = t('remix.queued', { id: jobs[0]?.id ?? '' })
})
const runLyricCompare = () => guard('lyricCompare', async () => {
  if (lyricOutId.value !== null && lyricPlan.value) lyricCompare.value = await remixApi.compareLyricRepaint(props.trackId, lyricOutId.value, lyricStart.value ?? lyricPlan.value.interval.start_s, lyricEnd.value ?? lyricPlan.value.interval.end_s)
})
const runContPlan = () => guard('contPlan', async () => {
  contPlan.value = await remixApi.planContinuation(props.trackId, contBoundary.value, contExtra.value, contSnap.value)
  contBoundary.value = contPlan.value.boundary_s
})
const useCandidate = (time: number) => { contBoundary.value = time; contSnap.value = false; return runContPlan() }
const submitContinue = () => guard('contRun', async () => {
  const plan = contPlan.value
  if (!plan) return
  const ctx = await (await fetch(plan.context_url)).blob()
  const jobs = await queue.submit('ace_step', [{ request: plan.request, takes: 1, save: { title: `${me.value?.title || '#' + props.trackId} (continued)`, lyrics: me.value?.lyrics ?? '', style: String(plan.request.prompt ?? ''), params: { prompt: plan.request.prompt, model: plan.request.model, ref_track_id: props.trackId } } }], ctx, `continue_${props.trackId}.wav`)
  contMessage.value = t('remix.queued', { id: jobs[0]?.id ?? '' })
})
const runSeam = () => guard('contSeam', async () => {
  if (contOutId.value !== null && contPlan.value) contSeam.value = await remixApi.measureSeam(contOutId.value, contPlan.value.boundary_s)
})
const pct = (v: number | null | undefined) => (v == null ? '-' : `${Math.round(v * 100)}%`)
</script>

<template>
  <div class="rounded-lg border border-border bg-panel-2" data-testid="remix-panel">
    <button type="button" class="flex w-full items-start justify-between gap-3 px-3 py-2.5 text-start" :aria-expanded="expanded" @click="expanded = !expanded">
      <span class="min-w-0">
        <span class="block text-sm font-semibold text-text">{{ t('remix.title') }}</span>
        <span class="mt-0.5 block text-xs text-text-dim">{{ t('remix.hint') }}</span>
      </span>
      <span class="mt-1 shrink-0 text-text-dim" aria-hidden="true">{{ expanded ? '▾' : '▸' }}</span>
    </button>
    <div v-if="expanded" class="space-y-3 border-t border-border/60 p-3 text-xs">
      <section class="space-y-1.5">
        <h4 class="font-semibold text-text">{{ t('remix.remasterTitle') }}</h4>
        <p class="text-text-dim">{{ t('remix.dspLabel') }}</p>
        <div class="flex items-center gap-2">
          <select v-model="preset" data-testid="remaster-preset" class="rounded border border-border bg-panel px-1.5 py-0.5">
            <option v-for="p in (['subtle', 'normal', 'high'] as const)" :key="p" :value="p">{{ t('remix.presets.' + p) }}</option>
          </select>
          <button type="button" data-testid="remaster-run" class="accent-gradient rounded-lg px-2.5 py-1 font-medium text-white" :disabled="!!busy" @click="runRemaster">{{ busy === 'remaster' ? t('remix.working') : t('remix.remasterRun') }}</button>
        </div>
        <div v-if="remastered" class="space-y-1.5" data-testid="remaster-result">
          <p class="text-text-dim">{{ t('remix.remasterDone', { before: remastered.report.before.lufs ?? '-', after: remastered.report.after.lufs ?? '-', target: remastered.report.target_lufs, peak: remastered.report.after.peak_dbfs }) }}</p>
          <p class="font-medium text-text">{{ t('remix.abTitle') }}</p>
          <p class="text-text-dim">{{ t('remix.abOriginal', { err: remastered.report.ab_level_match_error_lu ?? 0 }) }}</p>
          <WaveformPlayer compact :src="remastered.ab_original_url" />
          <p class="text-text-dim">{{ t('remix.abRemaster') }}</p>
          <WaveformPlayer compact :src="remastered.audio_url" />
        </div>
      </section>
      <section class="space-y-1.5">
        <h4 class="font-semibold text-text">{{ t('remix.loopTitle') }}</h4>
        <div class="flex flex-wrap items-center gap-2">
          <label>{{ t('remix.loopStart') }} <input v-model.number="loopStart" type="number" min="0" step="0.1" class="w-16 rounded border border-border bg-panel px-1"></label>
          <label>{{ t('remix.loopEnd') }} <input v-model.number="loopEnd" type="number" min="0" step="0.1" class="w-16 rounded border border-border bg-panel px-1"></label>
          <label>{{ t('remix.loopFade') }} <input v-model.number="loopFade" type="number" min="5" max="2000" step="5" class="w-16 rounded border border-border bg-panel px-1"></label>
          <button type="button" data-testid="loop-run" class="rounded-lg border border-border px-2.5 py-1 font-medium" :disabled="!!busy" @click="runLoop">{{ busy === 'loop' ? t('remix.working') : t('remix.loopRun') }}</button>
        </div>
        <p v-if="loopMessage" class="text-text-dim" data-testid="loop-result">{{ loopMessage }}</p>
      </section>
      <section class="space-y-1.5">
        <h4 class="font-semibold text-text">{{ t('remix.compareTitle') }}</h4>
        <p class="text-text-dim">{{ t('remix.compareHint') }}</p>
        <div class="flex items-center gap-2">
          <select v-model="otherId" data-testid="compare-other" class="rounded border border-border bg-panel px-1.5 py-0.5">
            <option :value="null">{{ t('remix.comparePick') }}</option>
            <option v-for="x in others" :key="x.id" :value="x.id">{{ x.title || `#${x.id}` }}</option>
          </select>
          <button type="button" data-testid="compare-run" class="rounded-lg border border-border px-2.5 py-1 font-medium" :disabled="!!busy || otherId === null" @click="runCompare">{{ busy === 'compare' ? t('remix.working') : t('remix.compareRun') }}</button>
        </div>
        <p v-if="comparison" class="text-text-dim" data-testid="compare-result">{{ t('remix.compareResult', { a: comparison.tempo_src_bpm, b: comparison.tempo_out_bpm, pct: comparison.tempo_change_pct ?? '-', chroma: pct(comparison.chroma_corr_framewise), sections: pct(comparison.section_boundary_match), env: pct(comparison.rms_envelope_corr) }) }}</p>
      </section>
      <section class="space-y-1.5" data-testid="lyric-section-panel">
        <h4 class="font-semibold text-text">{{ t('remix.lyricTitle') }}</h4>
        <p class="text-text-dim">{{ t('remix.lyricHint') }}</p>
        <p v-if="!sections.length" class="text-text-dim" data-testid="lyric-none">{{ t('remix.lyricNone') }}</p>
        <template v-else>
          <div class="flex flex-wrap items-center gap-2">
            <select v-model.number="lyricSection" data-testid="lyric-section" class="rounded border border-border bg-panel px-1.5 py-0.5" :aria-label="t('remix.lyricTitle')" @change="pickSection">
              <option v-for="sc in sections" :key="sc.index" :value="sc.index">{{ sc.tag || '-' }} ({{ sc.lines.length }})</option>
            </select>
          </div>
          <textarea v-model="lyricText" rows="4" data-testid="lyric-text" class="w-full rounded border border-border bg-panel px-1.5 py-1" :aria-label="t('remix.lyricTitle')" />
          <div class="flex flex-wrap items-center gap-2">
            <label>{{ t('remix.loopStart') }} <input v-model.number="lyricStart" type="number" min="0" step="0.1" data-testid="lyric-start" class="w-16 rounded border border-border bg-panel px-1"></label>
            <label>{{ t('remix.loopEnd') }} <input v-model.number="lyricEnd" type="number" min="0" step="0.1" data-testid="lyric-end" class="w-16 rounded border border-border bg-panel px-1"></label>
            <button type="button" data-testid="lyric-plan" class="rounded-lg border border-border px-2.5 py-1 font-medium" :disabled="!!busy || !lyricText.trim()" @click="runLyricPlan">{{ busy === 'lyricPlan' ? t('remix.working') : t('remix.lyricPlan') }}</button>
          </div>
          <div v-if="lyricPlan" class="space-y-1.5" data-testid="lyric-plan-result">
            <p class="text-text-dim">{{ t('remix.lyricInterval', { a: lyricPlan.interval.start_s, b: lyricPlan.interval.end_s }) }} <span v-if="lyricPlan.interval.source === 'estimated_from_line_share'" class="font-medium text-text" data-testid="lyric-estimated">{{ t('remix.lyricEstimated') }}</span></p>
            <button type="button" data-testid="lyric-run" class="accent-gradient rounded-lg px-2.5 py-1 font-medium text-white" :disabled="!!busy || lyricPlan.change.unchanged" @click="submitLyric">{{ busy === 'lyricRun' ? t('remix.working') : t('remix.lyricRun') }}</button>
            <p v-if="lyricMessage" class="text-text-dim" data-testid="lyric-queued">{{ lyricMessage }}</p>
            <div class="flex items-center gap-2">
              <select v-model="lyricOutId" data-testid="lyric-out" class="rounded border border-border bg-panel px-1.5 py-0.5">
                <option :value="null">{{ t('remix.comparePick') }}</option>
                <option v-for="x in others" :key="x.id" :value="x.id">{{ x.title || `#${x.id}` }}</option>
              </select>
              <button type="button" data-testid="lyric-compare" class="rounded-lg border border-border px-2.5 py-1 font-medium" :disabled="!!busy || lyricOutId === null" @click="runLyricCompare">{{ busy === 'lyricCompare' ? t('remix.working') : t('remix.compareRun') }}</button>
            </div>
            <div v-if="lyricCompare" class="space-y-1 text-text-dim" data-testid="lyric-compare-result">
              <p>{{ t(lyricCompare.interval_only_changed ? 'remix.lyricOnlyInterval' : 'remix.lyricNotOnlyInterval', { out: lyricCompare.outside_diff_db ?? '-', inn: lyricCompare.inside_diff_db ?? '-' }) }}</p>
              <p v-for="(d, i) in lyricCompare.lyrics_diff ?? []" :key="i" class="font-mono">{{ d }}</p>
            </div>
          </div>
        </template>
      </section>
      <section class="space-y-1.5" data-testid="continue-panel">
        <h4 class="font-semibold text-text">{{ t('remix.contTitle') }}</h4>
        <p class="text-text-dim">{{ t('remix.contHint') }}</p>
        <div class="flex flex-wrap items-center gap-2">
          <label>{{ t('remix.contBoundary') }} <input v-model.number="contBoundary" type="number" min="0" step="0.05" data-testid="cont-boundary" class="w-20 rounded border border-border bg-panel px-1"></label>
          <label>{{ t('remix.contExtra') }} <input v-model.number="contExtra" type="number" min="1" max="120" step="1" data-testid="cont-extra" class="w-16 rounded border border-border bg-panel px-1"></label>
          <label class="flex items-center gap-1"><input v-model="contSnap" type="checkbox" data-testid="cont-snap"> {{ t('remix.contSnap') }}</label>
          <button type="button" data-testid="cont-plan" class="rounded-lg border border-border px-2.5 py-1 font-medium" :disabled="!!busy" @click="runContPlan">{{ busy === 'contPlan' ? t('remix.working') : t('remix.contPreview') }}</button>
        </div>
        <div v-if="contPlan" class="space-y-1.5" data-testid="cont-plan-result">
          <p class="text-text-dim">{{ t('remix.contBoundaryUsed', { b: contPlan.boundary_s, req: contPlan.requested_boundary_s, exact: contPlan.original_exact_until_s }) }}</p>
          <WaveformPlayer compact :src="contPlan.preview_url" />
          <p class="font-medium text-text">{{ t('remix.contCandidates') }}</p>
          <ul class="space-y-0.5">
            <li v-for="c in contPlan.candidates" :key="c.time_s" class="flex items-center gap-2">
              <button type="button" data-testid="cont-candidate" class="rounded border border-border px-1.5 py-0.5" :disabled="!!busy" @click="useCandidate(c.time_s)">{{ c.time_s }} s</button>
              <span class="text-text-dim">{{ t('remix.contCandidate', { db: c.cut_energy_db, beat: c.on_beat ? t('remix.contOnBeat') : t('remix.contOffBeat') }) }}</span>
            </li>
          </ul>
          <button type="button" data-testid="cont-run" class="accent-gradient rounded-lg px-2.5 py-1 font-medium text-white" :disabled="!!busy" @click="submitContinue">{{ busy === 'contRun' ? t('remix.working') : t('remix.contRun') }}</button>
          <p v-if="contMessage" class="text-text-dim" data-testid="cont-queued">{{ contMessage }}</p>
          <div class="flex items-center gap-2">
            <select v-model="contOutId" data-testid="cont-out" class="rounded border border-border bg-panel px-1.5 py-0.5">
              <option :value="null">{{ t('remix.comparePick') }}</option>
              <option v-for="x in others" :key="x.id" :value="x.id">{{ x.title || `#${x.id}` }}</option>
            </select>
            <button type="button" data-testid="cont-seam" class="rounded-lg border border-border px-2.5 py-1 font-medium" :disabled="!!busy || contOutId === null" @click="runSeam">{{ busy === 'contSeam' ? t('remix.working') : t('remix.compareRun') }}</button>
          </div>
          <p v-if="contSeam" class="text-text-dim" data-testid="cont-seam-result">{{ contSeam.available ? t('remix.contSeamResult', { click: contSeam.click_ratio, spec: contSeam.spectral_jump_ratio }) : (contSeam.reason ?? '') }}</p>
        </div>
      </section>
      <p v-if="error" class="rounded-lg bg-status-failed/10 p-2 text-status-failed" role="alert">{{ error }}</p>
    </div>
  </div>
</template>
