<script setup lang="ts">
// The stretch and slew limits per mode, exactly as the backend scoring config serves them (one source of truth).
import { useI18n } from 'vue-i18n'
import type { PolicyRow } from './studioHits'
import { CARD } from './studioUi'

defineProps<{ rows: PolicyRow[]; current: string; hash: string }>()
const { t } = useI18n()
</script>

<template>
  <section :class="[CARD, 'space-y-2']" :aria-label="t('scoreStudio.policy.title')">
    <h3 class="text-sm font-semibold">{{ t('scoreStudio.policy.title') }}</h3>
    <p v-if="!rows.length" class="text-sm text-text-dim">{{ t('scoreStudio.policy.none') }}</p>
    <template v-else>
      <table class="w-full text-sm">
        <thead class="text-xs text-text-dim"><tr>
          <th scope="col" class="text-start font-medium">{{ t('scoreStudio.policy.mode') }}</th><th scope="col" class="text-end font-medium">{{ t('scoreStudio.policy.stretch') }}</th>
          <th scope="col" class="text-end font-medium">{{ t('scoreStudio.policy.slew') }}</th><th scope="col" class="text-end font-medium">{{ t('scoreStudio.policy.bars') }}</th>
          <th scope="col" class="text-end font-medium">{{ t('scoreStudio.policy.conf') }}</th></tr></thead>
        <tbody class="tabular-nums">
          <tr v-for="r in rows" :key="r.mode" :class="r.mode === current && 'font-semibold'">
            <th scope="row" class="text-start font-normal" :aria-current="r.mode === current ? 'true' : undefined">{{ t(`scoreStudio.mode.${r.mode}`) }}</th>
            <td class="text-end">{{ r.stretchPct }} %<span v-if="r.pendingOwner" class="ms-1 rounded border border-status-queued px-1 text-xs text-status-queued">{{ t('scoreStudio.policy.pending') }}</span></td>
            <td class="text-end">{{ r.slewPct }} %</td><td class="text-end">{{ r.barEdits }}</td><td class="text-end">{{ r.minConfidence }}</td>
          </tr>
        </tbody>
      </table>
      <p v-if="rows.some((r) => r.mode === 'precision' && r.pendingOwner)" class="text-xs text-status-queued">{{ t('scoreStudio.policy.precisionNote') }}</p>
      <p class="text-xs text-text-dim">{{ t('scoreStudio.policy.slewDef') }}</p>
      <p class="text-xs text-text-dim">{{ t('scoreStudio.policy.source') }} <span class="font-mono">{{ hash.slice(0, 12) }}</span></p>
    </template>
  </section>
</template>
