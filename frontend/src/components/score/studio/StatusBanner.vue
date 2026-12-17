<script setup lang="ts">
// Honest states: backend unreachable, a specific error, a stale-revision notice, a missing capability. No raw stack traces.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Capabilities } from '../../../api/videoScore'
import type { UiError } from '../../../stores/videoScore'
import { BTN } from './studioUi'
import TechDetail from './TechDetail.vue'

const props = defineProps<{ backend: 'unknown' | 'ok' | 'unavailable'; error: UiError | null; notice: '' | 'stale'; capabilities: Capabilities | null }>()
const emit = defineEmits<{ (e: 'retry'): void; (e: 'dismiss'): void }>()
const { t } = useI18n()
/** Capability notes: only what the backend REPORTED as false. Unreported stays silent here (the export panel says "unknown"). */
const caps = computed(() => {
  const c = props.capabilities
  const out: string[] = []
  if (!c) return out
  if (c.vlm_available === false) out.push('vlmMissing')
  if (c.ace_available === false) out.push('aceMissing')
  if (c.ffmpeg === false) out.push('ffmpegMissing')
  if (c.gpu_busy === true) out.push('gpuBusy')
  return out
})
</script>

<template>
  <div class="space-y-2" aria-live="polite">
    <div v-if="backend === 'unavailable'" role="alert" class="flex flex-wrap items-center gap-3 rounded-lg border border-status-failed/50 bg-status-failed/10 px-4 py-3 text-sm">
      <div class="min-w-0 flex-1">
        <p class="font-medium text-status-failed">{{ t('scoreStudio.unavailable.title') }}</p>
        <p class="mt-0.5 text-text-dim">{{ t('scoreStudio.unavailable.body') }}</p>
      </div>
      <button type="button" :class="BTN" @click="emit('retry')">{{ t('scoreStudio.retry') }}</button>
    </div>
    <div v-else-if="error" role="alert" class="flex flex-wrap items-start gap-3 rounded-lg border border-status-failed/50 bg-status-failed/10 px-4 py-3 text-sm">
      <div class="min-w-0 flex-1">
        <p class="font-medium text-status-failed">{{ t(`scoreStudio.err.${error.key}.title`) }}</p>
        <p class="mt-0.5 text-text-dim">{{ t(`scoreStudio.err.${error.key}.body`) }}</p>
        <p v-if="error.hint || error.message" class="mt-0.5 text-text-dim"><TechDetail :text="[error.code, error.message, error.hint].filter(Boolean).join(' | ')" /></p>
      </div>
      <button type="button" :class="BTN" @click="emit('dismiss')">{{ t('common.close') }}</button>
    </div>
    <div v-if="notice === 'stale'" role="status" class="rounded-lg border border-border bg-panel-2 px-4 py-2 text-sm text-text-dim">{{ t('scoreStudio.stale') }}</div>
    <ul v-if="caps.length" class="rounded-lg border border-border bg-panel-2 px-4 py-2 text-sm text-text-dim">
      <li v-for="c in caps" :key="c">{{ t(`scoreStudio.cap.${c}`) }}</li>
    </ul>
  </div>
</template>
