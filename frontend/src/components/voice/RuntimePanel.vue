<script setup lang="ts">
// What can actually run. An unavailable runtime says so and lists what is missing; nothing is simulated.
import { useI18n } from 'vue-i18n'
import type { RuntimeInfo } from '../../api/voice'
import { CARD } from '../score/studio/studioUi'

defineProps<{ items: RuntimeInfo[] | null; taskRuntime: Record<string, string>; error: string }>()
const { t, te } = useI18n()
</script>

<template>
  <section :class="CARD" aria-labelledby="vl-rt-h">
    <h2 id="vl-rt-h" class="text-base font-semibold">{{ t('voiceLab.runtime.title') }}</h2>
    <p class="mt-1 text-sm text-text-dim">{{ t('voiceLab.runtime.intro') }}</p>
    <p v-if="error" role="alert" class="mt-2 text-sm text-status-failed">{{ error }}</p>
    <p v-else-if="!items" class="mt-2 text-sm text-text-dim" role="status">{{ t('common.loading') }}</p>
    <ul v-else class="mt-3 space-y-3">
      <li v-for="r in items" :key="r.runtime" class="rounded-lg border border-border p-3" :data-runtime="r.runtime">
        <div class="flex flex-wrap items-center gap-2">
          <span class="font-medium">{{ r.runtime }}</span>
          <span v-if="r.licence" class="text-xs text-text-dim">{{ r.licence }}</span>
          <span class="ms-auto rounded border px-1.5 text-xs font-semibold" :class="r.available ? 'border-status-done text-status-done' : 'border-status-failed text-status-failed'">{{ r.available ? t('voiceLab.runtime.available') : 'NOT_AVAILABLE' }}</span>
        </div>
        <p v-if="r.tasks?.length" class="mt-1 text-xs text-text-dim">{{ t('voiceLab.runtime.tasks') }}: {{ r.tasks.join(', ') }}</p>
        <template v-if="!r.available">
          <p class="mt-2 text-sm font-medium" :data-state="r.state">{{ r.state && te(`voiceLab.runtime.state.${r.state}`) ? t(`voiceLab.runtime.state.${r.state}`) : (r.state_label || '') }}</p>
          <p class="mt-1 text-xs text-text-dim">{{ t('voiceLab.runtime.noStart') }}</p>
          <p class="mt-2 text-sm">{{ t('voiceLab.runtime.missing') }}</p>
          <ul class="ms-5 mt-1 list-disc text-sm text-text-dim">
            <li v-for="m in r.missing" :key="m" class="break-words">{{ m }}</li>
          </ul>
        </template>
      </li>
    </ul>
    <p class="mt-3 text-xs text-text-dim">{{ t('voiceLab.runtime.noFallback') }}</p>
  </section>
</template>
