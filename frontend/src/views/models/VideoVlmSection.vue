<script setup lang="ts">
// The optional video scene (vision-language) model of Cinematic Score Studio on the Models page (VID-110): its part
// "vlm-qwen3vl-4b" of engine "video_vlm". Nothing here starts a download by itself: Install opens a confirmation
// (size, licence, offline default) and only its confirm button calls the backend.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useEnginesStore } from '../../stores/engines'
import { gb } from '../../utils/bytes'

const { t, locale } = useI18n()
const store = useEnginesStore()
const PART_ID = 'vlm-qwen3vl-4b'

const part = computed(() => store.state?.engines?.video_vlm?.parts?.find((p) => p.id === PART_ID) ?? null)
const download = computed(() => part.value?.download ?? null)
const percent = computed(() => (download.value && download.value.total > 0 ? Math.min(100, Math.round((download.value.done / download.value.total) * 100)) : 0))
const blocked = computed(() => !!store.state?.downloading)
const bytes = computed(() => part.value?.bytes ?? 8_887_292_732)

const error = ref<string | null>(null)
const asking = ref<'install' | 'delete' | null>(null)
async function run(action: () => Promise<unknown>) {
  error.value = null
  try { await action() } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
function install() { asking.value = null; void run(() => store.download(PART_ID)) }
function remove() { asking.value = null; void run(() => store.remove(PART_ID)) }

const check = computed(() => {
  const c = store.checks[PART_ID]
  if (!c) return null
  if ('error' in c) return { text: t('videoVlm.verifyFailed', { error: c.error }), bad: true }
  if (c.problems.length) return { text: t('videoVlm.verifyBad', { files: c.problems.map((p) => `${p.file} (${p.reason})`).join('; ') }), bad: true }
  return { text: t('videoVlm.verifyOk', { n: c.files, h: c.hashed }), bad: false }
})
</script>

<template>
  <section class="min-w-0 overflow-hidden rounded-xl border border-border bg-panel" data-testid="video-vlm-section">
    <div class="border-b border-border bg-panel-2/60 px-4 py-3">
      <h2 class="text-base font-semibold text-text">{{ t('videoVlm.title') }}</h2>
      <p class="mt-1 text-xs leading-relaxed text-text-dim">{{ t('videoVlm.lead') }}</p>
      <p v-if="locale === 'bn'" class="mt-1 text-[11px] text-text-dim" data-testid="video-vlm-pending">{{ t('videoVlm.pendingReview') }}</p>
    </div>
    <div class="px-4 pb-4">
      <p v-if="error" class="mt-4 rounded-lg bg-status-failed/10 p-3 text-xs text-status-failed" role="alert">{{ error }}</p>
      <p v-if="!part" class="mt-4 text-sm text-text-dim">{{ t('models.loading') }}</p>
      <div v-else class="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2" data-testid="video-vlm-row">
        <div class="min-w-0 flex-1">
          <p class="text-sm font-medium text-text">{{ t('videoVlm.partName') }}</p>
          <p class="text-xs leading-relaxed text-text-dim">{{ t('videoVlm.partHint') }}</p>
        </div>
        <span class="text-xs tabular-nums text-text-dim">{{ t('models.size', { gb: gb(bytes, locale) }) }}</span>

        <template v-if="part.installed">
          <span class="rounded-full bg-status-done/15 px-2.5 py-1 text-xs text-status-done">{{ t('videoVlm.installed') }}</span>
          <button type="button" data-testid="video-vlm-verify" class="rounded-lg border border-border px-2.5 py-1 text-xs text-text-dim hover:text-text disabled:opacity-50" :disabled="store.checking === PART_ID" @click="run(() => store.verify(PART_ID))">
            {{ t(store.checking === PART_ID ? 'videoVlm.verifying' : 'videoVlm.verify') }}
          </button>
          <button type="button" data-testid="video-vlm-delete" class="rounded-lg border border-border px-2.5 py-1 text-xs text-text-dim hover:text-status-failed" @click="asking = 'delete'">{{ t('videoVlm.delete') }}</button>
        </template>
        <div v-else-if="download?.status === 'running'" class="flex min-w-[10rem] items-center gap-3">
          <div class="flex-1">
            <div class="h-1.5 overflow-hidden rounded-full bg-panel-2"><div class="accent-gradient h-full rounded-full" :style="{ width: `${percent}%` }"></div></div>
            <p class="mt-1 text-[11px] tabular-nums text-text-dim">{{ t('videoVlm.progress', { done: gb(download.done, locale), total: gb(download.total, locale), pct: percent }) }}</p>
          </div>
          <button type="button" class="rounded-lg border border-border px-2.5 py-1 text-xs text-text-dim hover:text-text" @click="run(() => store.cancel(PART_ID))">{{ t('videoVlm.cancel') }}</button>
        </div>
        <template v-else>
          <span class="rounded-full bg-panel-2 px-2.5 py-1 text-xs text-text-dim">{{ t('videoVlm.notInstalled') }}</span>
          <button type="button" data-testid="video-vlm-install" class="rounded-lg border border-accent1/40 px-3 py-1.5 text-xs font-medium text-accent1 hover:bg-accent1/10 disabled:opacity-50" :disabled="blocked" :title="blocked ? t('videoVlm.installBusy') : undefined" @click="asking = 'install'">{{ t('videoVlm.install') }}</button>
        </template>
        <p v-if="download?.status === 'failed'" class="basis-full text-end text-[11px] text-status-failed" role="alert">{{ download.error }}</p>
        <p v-if="check && part.installed" class="basis-full text-end text-[11px] leading-relaxed" :class="check.bad ? 'text-status-failed' : 'text-text-dim'" :role="check.bad ? 'alert' : 'status'" data-testid="video-vlm-check">{{ check.text }}</p>
      </div>
    </div>

    <!-- confirmation: nothing is requested from the backend before the confirm button -->
    <div v-if="asking" class="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4" role="dialog" aria-modal="true" aria-labelledby="video-vlm-dialog-title" data-testid="video-vlm-dialog">
      <div class="w-full max-w-md rounded-xl border border-border bg-panel p-5 shadow-xl">
        <template v-if="asking === 'install'">
          <h3 id="video-vlm-dialog-title" class="text-base font-semibold text-text">{{ t('videoVlm.dialogTitle') }}</h3>
          <p class="mt-3 text-sm text-text">{{ t('videoVlm.dialogSize', { gb: gb(bytes, locale) }) }}</p>
          <p class="mt-2 text-sm text-text-dim">{{ t('videoVlm.dialogLicence') }}</p>
          <p class="mt-2 text-sm text-text-dim">{{ t('videoVlm.dialogOffline') }}</p>
          <div class="mt-5 flex justify-end gap-2">
            <button type="button" data-testid="video-vlm-cancel" class="rounded-lg border border-border px-3 py-1.5 text-xs text-text-dim hover:text-text" @click="asking = null">{{ t('videoVlm.dialogCancel') }}</button>
            <button type="button" data-testid="video-vlm-confirm" class="accent-gradient rounded-lg px-3 py-1.5 text-xs font-semibold text-white" @click="install">{{ t('videoVlm.dialogConfirm', { gb: gb(bytes, locale) }) }}</button>
          </div>
        </template>
        <template v-else>
          <h3 id="video-vlm-dialog-title" class="text-base font-semibold text-text">{{ t('videoVlm.delete') }}</h3>
          <p class="mt-3 text-sm text-text">{{ t('videoVlm.deleteAsk', { gb: gb(part?.on_disk ?? bytes, locale) }) }}</p>
          <div class="mt-5 flex justify-end gap-2">
            <button type="button" data-testid="video-vlm-cancel" class="rounded-lg border border-border px-3 py-1.5 text-xs text-text-dim hover:text-text" @click="asking = null">{{ t('videoVlm.deleteNo') }}</button>
            <button type="button" data-testid="video-vlm-confirm" class="rounded-lg bg-status-failed/15 px-3 py-1.5 text-xs font-medium text-status-failed hover:bg-status-failed/25" @click="remove">{{ t('videoVlm.deleteYes') }}</button>
          </div>
        </template>
      </div>
    </div>
  </section>
</template>
