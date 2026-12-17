<script setup lang="ts">
// Shown when the backend refused an export with 409 ARRANGEMENT_CONFLICT (docs/VID_ARRANGEMENT_API.md section 5).
// Exporting anyway is an AUDITED action: the backend writes an audit row, marks the hits USER_ACCEPTED_UNRESOLVED and counts
// them as not honoured. The accepted list must contain EVERY unresolved mandatory hit.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import type { UnresolvedMandatory } from '../../../api/videoScore'
import { BTN, BTN_PRIMARY, FIELD, FOCUS, LABEL } from './studioUi'
import { flattenAlternatives } from './studioHits'
import { formatUs } from './studioMath'
import CodeText from './CodeText.vue'
import TechDetail from './TechDetail.vue'

const props = defineProps<{ ids: string[]; named: boolean; times: Record<string, number>; busy: boolean; items?: UnresolvedMandatory[] | null; arrangementId?: string | null }>()
const emit = defineEmits<{ (e: 'accept', ids: string[], author: string): void; (e: 'cancel'): void }>()
const { t } = useI18n()
const ok = ref(false)
const author = ref('')
const can = computed(() => ok.value && props.ids.length > 0 && !props.busy)
const rows = computed(() => props.ids.map((id) => {
  const it = props.items?.find((x) => x.hit_id === id)
  const us = it?.target_us ?? props.times[id]
  return { id, time: us !== undefined ? formatUs(us) : '-', reason: it?.reason_code ?? '', placed: it?.status === 'PLACED_NOT_VERIFIED', alts: flattenAlternatives(it?.alternatives) }
}))
</script>

<template>
  <div role="alertdialog" aria-labelledby="vs-gate-h" class="space-y-2 rounded-lg border border-status-failed bg-panel-2 p-3">
    <h4 id="vs-gate-h" class="text-sm font-semibold text-status-failed">{{ t('scoreStudio.gate.title') }}</h4>
    <p class="text-sm">{{ t('scoreStudio.gate.body') }}</p>
    <p v-if="!named" class="text-xs text-text-dim">{{ t('scoreStudio.gate.idsUnknown') }}</p>
    <p v-if="!ids.length" class="text-xs text-text-dim">{{ t('scoreStudio.gate.noneListed') }}</p>
    <ul v-else class="space-y-1.5 text-xs">
      <li v-for="r in rows" :key="r.id" class="rounded border border-status-failed px-2 py-1">
        <span class="font-mono tabular-nums">{{ r.time }}</span>
        <span v-if="r.placed" class="ms-2 rounded border border-status-queued px-1.5 text-status-queued">{{ t('scoreStudio.mix.placedShort') }}</span>
        <span v-if="r.reason" class="ms-2"><CodeText family="hits.reason" :code="r.reason" /></span>
        <ul v-if="r.alts.length" class="mt-0.5 list-disc ps-5 text-text-dim"><li v-for="a in r.alts" :key="a.id"><CodeText family="altKind" :code="a.code" /> <TechDetail :text="a.label" /></li></ul>
      </li>
    </ul>
    <p v-if="arrangementId" class="text-xs text-text-dim">{{ t('scoreStudio.gate.arrangement', { id: arrangementId.slice(0, 8) }) }}</p>
    <p class="rounded border border-status-queued px-2 py-1.5 text-xs text-status-queued" role="note">{{ t('scoreStudio.gate.audited') }}</p>
    <div><label :class="LABEL" for="vs-gate-author">{{ t('scoreStudio.gate.author') }}</label><input id="vs-gate-author" v-model="author" type="text" maxlength="80" :class="FIELD" :placeholder="t('scoreStudio.gate.authorPh')" /></div>
    <label class="flex items-start gap-2 text-sm"><input v-model="ok" type="checkbox" class="mt-0.5 h-4 w-4" :class="FOCUS" />{{ t('scoreStudio.gate.accept') }}</label>
    <div class="flex gap-2">
      <button type="button" :class="BTN_PRIMARY" :disabled="!can" @click="emit('accept', ids, author)">{{ t('scoreStudio.gate.go') }}</button>
      <button type="button" :class="BTN" @click="emit('cancel')">{{ t('scoreStudio.gate.cancel') }}</button>
    </div>
  </div>
</template>
