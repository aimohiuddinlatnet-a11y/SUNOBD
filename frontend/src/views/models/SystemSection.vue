<script setup lang="ts">
// Models and settings, "Offline, GPU and model packs": the Offline mode switch (SYS-003), the detected GPUs with a
// compatibility verdict and a picker (SYS-004, GPU-021) and the verified model packs (SYS-002, GPU-010).
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { getGpus, getModelPacks, getOffline, installPack, packAction, setGpuDevice, setOffline } from '../../api/systemControl'
import type { GpuReport, ModelPack, OfflineStatus } from '../../api/systemControl'
import { gb } from '../../utils/bytes'
import GearIcon from '../../components/shared/icons/GearIcon.vue'
import ClaudeConnectionRow from './ClaudeConnectionRow.vue'

const { t, locale } = useI18n()
const offline = ref<OfflineStatus | null>(null)
const gpus = ref<GpuReport | null>(null)
const packs = ref<ModelPack[]>([])
const error = ref('')
const gpuSaved = ref(false)
const approved = ref<Record<string, boolean>>({})
let timer: ReturnType<typeof setInterval> | null = null

async function load() {
  try {
    const [o, g, p] = await Promise.all([getOffline(), getGpus(), getModelPacks()])
    offline.value = o
    gpus.value = g
    packs.value = p.packs
    error.value = ''
  } catch (e) {
    error.value = e instanceof Error ? e.message : t('systemSettings.loadError')
  }
}
async function toggleOffline() {
  try { offline.value = await setOffline(!offline.value?.offline) } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
async function pickFallback(ev: Event) {
  try {
    await setGpuDevice(gpus.value?.preference ?? '', (ev.target as HTMLSelectElement).value)
    gpuSaved.value = true
    await load()
  } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
async function pickGpu(ev: Event) {
  try {
    await setGpuDevice((ev.target as HTMLSelectElement).value)
    gpuSaved.value = true
    await load()
  } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
async function install(p: ModelPack) {
  try { await installPack(p.id, 'owner (Models page)'); await load() } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
async function act(p: ModelPack, a: 'pause' | 'rollback') {
  try { await packAction(p.id, a); await load() } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
onMounted(() => { void load(); timer = setInterval(() => { if (packs.value.some((p) => p.status === 'downloading' || p.status === 'verifying')) void load() }, 2000) })
onBeforeUnmount(() => { if (timer) clearInterval(timer) })
</script>

<template>
  <section class="min-w-0 overflow-hidden rounded-xl border border-border bg-panel" data-testid="system-section">
    <div class="flex items-center gap-3 border-b border-border bg-panel-2/60 px-4 py-3">
      <span class="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-accent1/15 text-accent1"><GearIcon class="h-[18px] w-[18px]" /></span>
      <h2 class="truncate text-base font-semibold text-text">{{ t('systemSettings.title') }}</h2>
    </div>
    <p v-if="error" class="px-4 pt-3 text-xs text-status-failed" role="alert">{{ error }}</p>
    <div class="divide-y divide-border px-4">
      <div class="grid gap-2 py-4 sm:grid-cols-[14rem_minmax(0,1fr)] sm:gap-6">
        <div>
          <p id="sys-offline" class="text-sm font-medium text-text">{{ t('systemSettings.offlineTitle') }}</p>
          <p class="mt-0.5 text-xs leading-relaxed text-text-dim">{{ t('systemSettings.offlineHint') }}</p>
        </div>
        <div class="flex flex-wrap items-center gap-3 self-start">
          <button type="button" role="switch" :aria-checked="!!offline?.offline" aria-labelledby="sys-offline" data-testid="offline-switch"
            class="inline-flex h-7 shrink-0 items-center rounded-full px-0.5 focus-visible:outline-2 focus-visible:outline-accent1" @click="toggleOffline">
            <span class="relative block h-6 w-11 rounded-full transition-colors" :class="offline?.offline ? 'bg-accent1' : 'bg-slider-track/60'"><span class="absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-[inset-inline-start] motion-reduce:transition-none" :class="offline?.offline ? 'start-[22px]' : 'start-0.5'"></span></span>
          </button>
          <span v-if="offline" class="text-xs text-text-dim">{{ t('systemSettings.offlineBlocked', { n: offline.blocked_count }) }}</span>
        </div>
      </div>

      <ClaudeConnectionRow />

      <div class="grid gap-2 py-4 sm:grid-cols-[14rem_minmax(0,1fr)] sm:gap-6">
        <div>
          <label for="sys-gpu" class="text-sm font-medium text-text">{{ t('systemSettings.gpuTitle') }}</label>
          <p class="mt-0.5 text-xs leading-relaxed text-text-dim">{{ t('systemSettings.gpuHint') }}</p>
        </div>
        <div class="min-w-0 self-start" data-testid="gpu-list">
          <p v-if="gpus && !gpus.detected" class="text-xs text-status-failed">{{ gpus.message || t('systemSettings.gpuNone') }}</p>
          <ul v-else class="space-y-1.5">
            <li v-for="g in gpus?.gpus ?? []" :key="g.uuid" class="rounded-lg border border-border px-3 py-2 text-xs">
              <span class="font-medium text-text">{{ g.index }}: {{ g.name }}</span>
              <span class="text-text-dim"> - sm_{{ g.compute_cap.replace('.', '') }}, {{ g.vram_mib ? gb(g.vram_mib * 1048576, locale) : '?' }} GB, {{ g.uuid }}</span>
              <span class="ms-2 rounded-full px-2 py-0.5" :class="g.assessment.supported ? 'bg-status-done/15 text-status-done' : 'bg-status-failed/15 text-status-failed'">{{ g.assessment.supported ? t('systemSettings.gpuSupported') : t('systemSettings.gpuRefused') }}</span>
              <p class="mt-1 text-text-dim">{{ g.assessment.message }}</p>
            </li>
          </ul>
          <div v-if="gpus?.detected" class="mt-2 flex flex-wrap items-center gap-2">
            <select id="sys-gpu" :value="gpus.preference" class="rounded-lg border border-border bg-panel-2 px-2.5 py-1.5 text-sm text-text" :aria-label="t('systemSettings.gpuPick')" @change="pickGpu">
              <option value="">{{ t('systemSettings.gpuDefault') }}</option>
              <option v-for="g in gpus.gpus" :key="g.uuid" :value="g.uuid">{{ g.index }}: {{ g.name }}</option>
            </select>
            <span role="status" class="text-xs text-status-done">{{ gpuSaved ? t('systemSettings.gpuSaved') : '' }}</span>
          </div>
          <div v-if="gpus?.detected" class="mt-2 flex flex-wrap items-center gap-2">
            <select id="sys-gpu-fallback" :value="gpus.fallback ?? ''" class="rounded-lg border border-border bg-panel-2 px-2.5 py-1.5 text-sm text-text" :aria-label="t('systemSettings.gpuFallbackPick')" data-testid="gpu-fallback" @change="pickFallback">
              <option value="">{{ t('systemSettings.gpuFallbackNone') }}</option>
              <option v-for="g in gpus.gpus" :key="g.uuid" :value="g.uuid" :disabled="g.uuid === gpus.preference">{{ g.index }}: {{ g.name }}</option>
            </select>
            <span class="text-xs text-text-dim">{{ t('systemSettings.gpuFallbackPick') }}</span>
          </div>
          <p v-for="(f, eng) in gpus?.active_fallbacks ?? {}" :key="eng" class="mt-1 text-xs text-status-failed" role="status">{{ t('systemSettings.gpuFallbackActive', { engine: eng, used: f.used, wanted: f.wanted || '-' }) }}</p>
        </div>
      </div>

      <div class="py-4" data-testid="pack-list">
        <p class="text-sm font-medium text-text">{{ t('systemSettings.packsTitle') }}</p>
        <p class="mt-0.5 text-xs leading-relaxed text-text-dim">{{ t('systemSettings.packsHint') }}</p>
        <ul class="mt-3 space-y-2">
          <li v-for="p in packs" :key="p.id" class="rounded-lg border border-border px-3 py-2.5 text-xs">
            <div class="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span class="text-sm font-medium text-text">{{ p.title }}</span>
              <a v-if="p.licence_url" :href="p.licence_url" target="_blank" rel="noopener" class="text-accent1-text hover:underline">{{ t('systemSettings.packLicence', { licence: p.licence }) }}</a>
              <span class="text-text-dim">{{ t('systemSettings.packSize', { gb: gb(p.required_bytes, locale) }) }}</span>
              <span class="text-text-dim">{{ p.repo }}@{{ p.revision.slice(0, 7) }}</span>
              <span v-if="p.installed" class="text-status-done">{{ t('systemSettings.packInstalled') }}</span>
            </div>
            <p class="mt-1 break-all text-text-dim">{{ p.target }}</p>
            <ul class="mt-1.5 space-y-0.5 text-text-dim">
              <li v-for="f in p.files" :key="f.path">{{ t('systemSettings.packFile', { path: f.path, done: f.actual_bytes, size: f.download_bytes }) }}</li>
            </ul>
            <p v-if="p.progress.error" class="mt-1 text-status-failed" role="alert">{{ p.progress.error }}</p>
            <div v-if="!p.installed" class="mt-2 flex flex-wrap items-center gap-3">
              <label class="inline-flex items-center gap-1.5 text-text"><input v-model="approved[p.id]" type="checkbox" />{{ t('systemSettings.packApprove') }}</label>
              <button type="button" class="rounded-lg border border-border px-3 py-1.5 text-text hover:bg-panel-2 disabled:opacity-40" :disabled="!approved[p.id] || p.status === 'downloading'" @click="install(p)">{{ t('systemSettings.packInstall') }}</button>
              <button v-if="p.status === 'downloading'" type="button" class="rounded-lg border border-border px-3 py-1.5 text-text hover:bg-panel-2" @click="act(p, 'pause')">{{ t('systemSettings.packPause') }}</button>
            </div>
            <button v-else type="button" class="mt-2 rounded-lg border border-border px-3 py-1.5 text-text hover:bg-panel-2" @click="act(p, 'rollback')">{{ t('systemSettings.packRollback') }}</button>
          </li>
        </ul>
      </div>
    </div>
  </section>
</template>
