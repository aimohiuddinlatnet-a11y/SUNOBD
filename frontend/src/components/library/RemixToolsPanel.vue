<script setup lang="ts">
// Remaster presets (DSP, loudness-matched A/B), seamless loop export and an objective source-vs-output check for one
// library track. All audio work is done by the backend (app/api/routes_remix.py); results are new library tracks.
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import * as remixApi from '../../api/remix'
import type { RemasterPreset, RemasterResult, PreservationResult } from '../../api/remix'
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
onMounted(async () => { try { tracks.value = await listTracks() } catch { tracks.value = [] } })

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
      <p v-if="error" class="rounded-lg bg-status-failed/10 p-2 text-status-failed" role="alert">{{ error }}</p>
    </div>
  </div>
</template>
