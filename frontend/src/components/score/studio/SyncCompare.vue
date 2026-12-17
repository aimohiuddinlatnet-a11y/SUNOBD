<script setup lang="ts">
// Before and after: two MEASURED reports compared hit by hit. The "before" is a report the user pinned (or the one that was
// loaded when a correction was requested); "after" is the report currently loaded.
import { useI18n } from 'vue-i18n'
import { formatUs } from './studioMath'
import type { Compare } from './studioHits'
import HitBadge from './HitBadge.vue'
import CodeText from './CodeText.vue'
import { CARD } from './studioUi'

defineProps<{ cmp: Compare | null; same: boolean }>()
const { t } = useI18n()
const ms = (v: number | null) => (v === null ? t('scoreStudio.hits.noMeasure') : t('scoreStudio.hits.ms', { ms: `${v > 0 ? '+' : ''}${v.toFixed(1)}` }))
const frac = (f: { honoured: number; total: number } | null) => (f ? `${f.honoured}/${f.total}` : '-')
const num = (v: number | null) => (v === null ? '-' : v.toFixed(1))
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio.cmp.title')">
    <h3 class="text-sm font-semibold">{{ t('scoreStudio.cmp.title') }}</h3>
    <p v-if="!cmp" class="text-sm text-text-dim">{{ t('scoreStudio.cmp.none') }}</p>
    <template v-else>
      <p v-if="same" class="text-xs text-text-dim">{{ t('scoreStudio.cmp.sameReport') }}</p>
      <p v-if="!cmp.sameRender" class="text-xs text-status-queued" role="alert">{{ t('scoreStudio.cmp.renderMismatch') }}</p>
      <p v-if="cmp.sameConfig === false" class="text-xs text-status-queued" role="alert">{{ t('scoreStudio.cmp.configDiffers') }}</p>
      <table class="w-full text-sm">
        <caption class="sr-only">{{ t('scoreStudio.cmp.coverage') }}</caption>
        <thead class="text-xs text-text-dim"><tr><th scope="col" class="text-start font-medium">{{ t('scoreStudio.cmp.coverage') }}</th><th scope="col" class="text-end font-medium">{{ t('scoreStudio.cmp.before') }}</th><th scope="col" class="text-end font-medium">{{ t('scoreStudio.cmp.after') }}</th></tr></thead>
        <tbody class="tabular-nums">
          <tr><th scope="row" class="text-start font-normal">{{ t('scoreStudio.sum.mandatory') }}</th><td class="text-end">{{ frac(cmp.before.mandatory) }}</td><td class="text-end">{{ frac(cmp.after.mandatory) }}</td></tr>
          <tr><th scope="row" class="text-start font-normal">{{ t('scoreStudio.sum.eligible') }}</th><td class="text-end">{{ frac(cmp.before.eligible) }}</td><td class="text-end">{{ frac(cmp.after.eligible) }}</td></tr>
          <tr><th scope="row" class="text-start font-normal">{{ t('scoreStudio.sum.median') }}</th><td class="text-end">{{ t('scoreStudio.hits.ms', { ms: num(cmp.before.medianAbsMs) }) }}</td><td class="text-end">{{ t('scoreStudio.hits.ms', { ms: num(cmp.after.medianAbsMs) }) }}</td></tr>
          <tr><th scope="row" class="text-start font-normal">{{ t('scoreStudio.sum.maxMandatory') }}</th><td class="text-end">{{ t('scoreStudio.hits.ms', { ms: num(cmp.before.maxMandatoryAbsMs) }) }}</td><td class="text-end">{{ t('scoreStudio.hits.ms', { ms: num(cmp.after.maxMandatoryAbsMs) }) }}</td></tr>
        </tbody>
      </table>
      <div class="relative max-h-60 overflow-auto rounded-lg border border-border">
        <table class="w-full text-sm">
          <thead class="sticky top-0 bg-panel text-xs text-text-dim"><tr>
            <th scope="col" class="px-2 py-1 text-start font-medium">{{ t('scoreStudio.cmp.hit') }}</th>
            <th scope="col" class="px-2 py-1 text-end font-medium">{{ t('scoreStudio.cmp.before') }}</th>
            <th scope="col" class="px-2 py-1 text-end font-medium">{{ t('scoreStudio.cmp.after') }}</th>
            <th scope="col" class="px-2 py-1 text-start font-medium">{{ t('scoreStudio.cmp.delta') }}</th></tr></thead>
          <tbody>
            <tr v-for="r in cmp.rows" :key="r.hitId" class="border-t border-border">
              <td class="px-2 py-1 font-mono text-xs tabular-nums">{{ formatUs(r.targetUs) }}</td>
              <td class="px-2 py-1 text-end tabular-nums"><HitBadge :cls="r.cls" :state="r.before.state" /> {{ ms(r.before.errorMs) }}</td>
              <td class="px-2 py-1 text-end tabular-nums"><HitBadge :cls="r.cls" :state="r.after.state" /> {{ ms(r.after.errorMs) }}</td>
              <td class="px-2 py-1 text-xs" :class="r.change === 'improved' || r.change === 'resolved' ? 'text-status-done' : r.change === 'worse' || r.change === 'lost' ? 'text-status-failed' : 'text-text-dim'"><CodeText family="cmp.ch" :code="r.change" /></td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
  </section>
</template>
