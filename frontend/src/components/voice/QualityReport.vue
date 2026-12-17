<script setup lang="ts">
// The backend's measured quality report of one recording (peak, RMS, clipping, silence, warnings).
import { useI18n } from 'vue-i18n'
import type { Quality } from '../../api/voice'

defineProps<{ q: Quality }>()
const { t } = useI18n()
const pct = (v: number) => `${(v * 100).toFixed(1)} %`
const dbv = (v: number | null) => (v == null ? '-' : `${v} dBFS`)
</script>

<template>
  <div class="rounded-lg border border-border p-3 text-sm" data-testid="quality-report">
    <p class="font-medium">{{ t('voiceLab.quality.title') }}</p>
    <dl class="mt-1 grid grid-cols-[auto_1fr] gap-x-4 gap-y-0.5 text-text-dim">
      <dt>{{ t('voiceLab.quality.format') }}</dt><dd>{{ q.sample_rate }} Hz, {{ q.channels }} ch, {{ q.bits }} bit, {{ q.duration_s }} s</dd>
      <dt>{{ t('voiceLab.quality.peak') }}</dt><dd>{{ dbv(q.peak_dbfs) }}</dd>
      <dt>{{ t('voiceLab.quality.rms') }}</dt><dd>{{ dbv(q.rms_dbfs) }}</dd>
      <dt>{{ t('voiceLab.quality.clip') }}</dt><dd>{{ pct(q.clip_fraction) }}</dd>
      <dt>{{ t('voiceLab.quality.silence') }}</dt><dd>{{ pct(q.silence_fraction) }}</dd>
    </dl>
    <ul v-if="q.warnings.length" class="mt-1 list-disc ps-5 text-status-queued">
      <li v-for="w in q.warnings" :key="w">{{ t(`voiceLab.quality.warn.${w.split(' ')[0]}`, w) }}</li>
    </ul>
    <p v-else class="mt-1 text-status-done">{{ t('voiceLab.quality.noWarnings') }}</p>
  </div>
</template>
