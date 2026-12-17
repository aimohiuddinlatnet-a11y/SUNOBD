<script setup lang="ts">
// The cue sheet as an editable table. Every change is sent to the backend as an op; the table shows what comes back.
import CodeText from './CodeText.vue'
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import PlusIcon from '../../shared/icons/PlusIcon.vue'
import TrashIcon from '../../shared/icons/TrashIcon.vue'
import type { Cue, CueRole, CueSheet } from '../../../api/videoScore'
import { canSplit, formatUs, mergeNeighbour, newCueSpan, overlapIds, parseTime, ROLES, sortedCues } from './studioMath'
import { BTN, BTN_ICON, CARD, FIELD, FOCUS } from './studioUi'

const props = defineProps<{ cuesheet: CueSheet; selectedId: string | null; playheadUs: number; videoDurationUs: number; busy: boolean }>()
const emit = defineEmits<{
  (e: 'select', id: string): void
  (e: 'update', id: string, patch: Partial<Cue>): void
  (e: 'move', id: string, start: number, end: number): void
  (e: 'split', id: string, at: number): void
  (e: 'merge', id: string, withId: string): void
  (e: 'add', start: number, end: number): void
  (e: 'remove', id: string): void
  (e: 'regenerate', id: string): void
}>()
const { t } = useI18n()
const cues = computed(() => sortedCues(props.cuesheet))
const overlaps = computed(() => overlapIds(props.cuesheet))
const span = computed(() => newCueSpan(props.cuesheet, props.videoDurationUs))
const confirming = ref<string | null>(null)
const badTime = ref<string | null>(null)

function commitTime(c: Cue, which: 'start' | 'end', raw: string, el: HTMLInputElement) {
  const us = parseTime(raw)
  const start = which === 'start' ? us : c.start_us
  const end = which === 'end' ? us : c.end_us
  if (us === null || start === null || end === null || end <= start) { badTime.value = `${c.id}:${which}`; el.value = formatUs(which === 'start' ? c.start_us : c.end_us); return }
  badTime.value = null
  if (us !== (which === 'start' ? c.start_us : c.end_us)) emit('move', c.id, start, end)
}
function commitBpm(c: Cue, raw: string) {
  const v = raw.trim() === '' ? null : Number(raw)
  if (v !== null && !(v > 0 && v <= 400)) return
  if (v !== c.tempo_bpm) emit('update', c.id, { tempo_bpm: v })
}
const num = 'w-20 text-end tabular-nums'
</script>

<template>
  <section :class="CARD" :aria-label="t('scoreStudio.cue.title')">
    <div class="flex flex-wrap items-center gap-2">
      <h3 class="text-sm font-semibold">{{ t('scoreStudio.cue.title') }}</h3>
      <span class="text-xs text-text-dim">{{ t('scoreStudio.cue.count', { n: cues.length }) }}</span>
      <button type="button" :class="[BTN, 'ms-auto']" :disabled="busy || !span" :title="span ? '' : t('scoreStudio.cue.noRoom')" @click="span && emit('add', span.start_us, span.end_us)"><PlusIcon class="h-4 w-4" />{{ t('scoreStudio.cue.add') }}</button>
    </div>
    <p v-if="!cues.length" class="mt-3 text-sm text-text-dim">{{ t('scoreStudio.cue.empty') }}</p>
    <div v-else class="mt-3 overflow-x-auto">
      <table class="w-full min-w-[56rem] border-separate border-spacing-y-1 text-sm">
        <caption class="sr-only">{{ t('scoreStudio.cue.caption') }}</caption>
        <thead class="text-start text-xs text-text-dim">
          <tr>
            <th scope="col" class="px-2 text-start font-medium">#</th>
            <th scope="col" class="px-2 text-start font-medium">{{ t('scoreStudio.cue.name') }}</th>
            <th scope="col" class="px-2 text-start font-medium">{{ t('scoreStudio.cue.role') }}</th>
            <th scope="col" class="px-2 text-start font-medium">{{ t('scoreStudio.cue.start') }}</th>
            <th scope="col" class="px-2 text-start font-medium">{{ t('scoreStudio.cue.end') }}</th>
            <th scope="col" class="px-2 text-start font-medium">{{ t('scoreStudio.cue.bpm') }}</th>
            <th scope="col" class="px-2 text-start font-medium">{{ t('scoreStudio.cue.status') }}</th>
            <th scope="col" class="px-2 text-end font-medium">{{ t('scoreStudio.cue.actions') }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(c, i) in cues" :key="c.id" class="rounded-lg" :class="c.id === selectedId ? 'bg-accent1/15' : 'bg-panel-2'" :aria-selected="c.id === selectedId">
            <td class="rounded-s-lg px-2 py-1 text-text-dim">{{ i + 1 }}</td>
            <td class="px-2 py-1">
              <button type="button" class="max-w-[14rem] truncate rounded px-1 text-start font-medium hover:underline" :class="FOCUS" :aria-current="c.id === selectedId" @click="emit('select', c.id)">{{ c.title || t('scoreStudio.cue.untitled') }}</button>
              <span v-if="overlaps.has(c.id)" class="ms-1 text-xs text-status-failed">{{ t('scoreStudio.cue.overlap') }}</span>
              <span v-if="c.locked" class="ms-1 text-xs text-text-dim">{{ t('scoreStudio.cue.locked') }}</span>
            </td>
            <td class="px-2 py-1">
              <select :class="[FIELD, 'w-28']" :value="c.role" :aria-label="t('scoreStudio.cue.role')" :disabled="busy" @change="emit('update', c.id, { role: ($event.target as HTMLSelectElement).value as CueRole })">
                <option v-for="r in ROLES" :key="r" :value="r">{{ t(`scoreStudio.role.${r}`) }}</option>
              </select>
            </td>
            <td class="px-2 py-1"><input :class="[FIELD, num]" :value="formatUs(c.start_us)" :aria-label="t('scoreStudio.cue.start')" :aria-invalid="badTime === `${c.id}:start`" :disabled="busy" inputmode="decimal" @change="commitTime(c, 'start', ($event.target as HTMLInputElement).value, $event.target as HTMLInputElement)" /></td>
            <td class="px-2 py-1"><input :class="[FIELD, num]" :value="formatUs(c.end_us)" :aria-label="t('scoreStudio.cue.end')" :aria-invalid="badTime === `${c.id}:end`" :disabled="busy" inputmode="decimal" @change="commitTime(c, 'end', ($event.target as HTMLInputElement).value, $event.target as HTMLInputElement)" /></td>
            <td class="px-2 py-1"><input :class="[FIELD, 'w-16 text-end tabular-nums']" type="number" min="20" max="400" step="1" :value="c.tempo_bpm ?? ''" :placeholder="t('scoreStudio.cue.auto')" :aria-label="t('scoreStudio.cue.bpm')" :disabled="busy" @change="commitBpm(c, ($event.target as HTMLInputElement).value)" /></td>
            <td class="px-2 py-1"><span :class="c.gen_status === 'failed' ? 'text-status-failed' : c.gen_status === 'done' ? 'text-status-done' : c.gen_status === 'queued' ? 'text-status-running' : 'text-text-dim'"><CodeText family="gen" :code="c.gen_status" /></span></td>
            <td class="rounded-e-lg px-2 py-1">
              <div class="flex justify-end gap-0.5">
                <button type="button" :class="BTN_ICON" :disabled="busy || !canSplit(c, playheadUs)" :title="t('scoreStudio.cue.splitHint')" :aria-label="t('scoreStudio.cue.split', { n: i + 1 })" @click="emit('split', c.id, playheadUs)"><span aria-hidden="true">&#x2702;</span></button>
                <button type="button" :class="BTN_ICON" :disabled="busy || !mergeNeighbour(cuesheet, c.id)" :title="t('scoreStudio.cue.mergeHint')" :aria-label="t('scoreStudio.cue.merge', { n: i + 1 })" @click="(() => { const nb = mergeNeighbour(cuesheet, c.id); if (nb) emit('merge', c.id, nb.id) })()"><span aria-hidden="true">&#x21E5;</span></button>
                <button type="button" :class="BTN_ICON" :disabled="busy || c.locked" :aria-label="t('scoreStudio.cue.regen', { n: i + 1 })" :title="t('scoreStudio.cue.regenHint')" @click="emit('regenerate', c.id)"><span aria-hidden="true">&#x21BB;</span></button>
                <template v-if="confirming === c.id">
                  <button type="button" class="rounded-lg bg-status-failed px-2 text-xs font-medium text-white" :class="FOCUS" @click="emit('remove', c.id); confirming = null">{{ t('scoreStudio.cue.confirmDelete') }}</button>
                  <button type="button" :class="BTN_ICON" :aria-label="t('common.cancel')" @click="confirming = null"><span aria-hidden="true">&#x2715;</span></button>
                </template>
                <button v-else type="button" :class="BTN_ICON" :disabled="busy" :aria-label="t('scoreStudio.cue.delete', { n: i + 1 })" @click="confirming = c.id"><TrashIcon class="h-4 w-4" /></button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="mt-2 text-xs text-text-dim">{{ t('scoreStudio.cue.timeHelp') }}</p>
  </section>
</template>
