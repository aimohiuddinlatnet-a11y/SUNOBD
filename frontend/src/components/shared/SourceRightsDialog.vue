<script setup lang="ts">
// "Do you hold the rights to this audio?" Shown before a job that uses source audio (a cover, repaint, extend,
// reference, sample, stems of an uploaded file) is sent. Holder + basis + an explicit confirmation are required;
// the answer is a self-attestation that the backend records with the audio hash in its audit log.
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useDialogA11y } from '../../composables/useDialogA11y'
import { cancelRights, confirmRights, dismissNotice, lastHolder, rightsDialog } from '../../composables/useSourceRights'
import { expiryFromDate, RIGHTS_BASES } from '../../api/sourceRights'
import type { RightsBasis } from '../../api/sourceRights'

const { t } = useI18n()
const dialogEl = ref<HTMLElement | null>(null)
const holder = ref('')
const basis = ref<RightsBasis>('own_recording')
const confirmed = ref(false)
const expiryDay = ref('')
const { onKeydown } = useDialogA11y(dialogEl, () => rightsDialog.open, cancelRights)

watch(() => rightsDialog.open, (open) => { if (open) { confirmed.value = false; expiryDay.value = ''; if (!holder.value.trim()) holder.value = lastHolder.value } })
/** The day the person picked is in the past: refused here, as the backend would. */
const expiryPast = computed(() => { const iso = expiryFromDate(expiryDay.value); return !!iso && Date.parse(iso) <= Date.now() })
const todayIso = computed(() => new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 10))
const canSend = computed(() => holder.value.trim().length > 0 && confirmed.value && !expiryPast.value)
const useKey = computed(() => `sourceRights.use.${rightsDialog.ask?.use ?? 'generic'}`)
function submit() {
  if (canSend.value) confirmRights(holder.value, basis.value, expiryFromDate(expiryDay.value))
}
</script>

<template>
  <Teleport to="body">
    <div v-if="rightsDialog.notice" role="alert" data-testid="rights-notice" class="fixed bottom-4 right-4 z-[60] flex max-w-sm items-start gap-3 rounded-lg border border-status-failed/50 bg-panel p-3 text-sm text-text shadow-2xl">
      <span>{{ rightsDialog.notice }}</span>
      <button type="button" class="shrink-0 text-text-dim hover:text-text" :aria-label="t('common.close')" @click="dismissNotice()">x</button>
    </div>
    <div v-if="rightsDialog.open" class="fixed inset-0 z-[60] flex items-start justify-center overflow-y-auto bg-[var(--scrim)] p-4 sm:items-center" data-testid="source-rights-dialog" @mousedown.self="cancelRights()">
      <div ref="dialogEl" role="dialog" aria-modal="true" aria-labelledby="source-rights-title" class="my-8 w-full max-w-md rounded-xl border border-border bg-panel p-5 shadow-2xl" @keydown="onKeydown">
      <form class="space-y-4" @submit.prevent="submit">
        <h3 id="source-rights-title" class="text-lg font-semibold text-text">{{ t('sourceRights.title') }}</h3>
        <p class="text-sm leading-relaxed text-text-dim">
          {{ t(useKey) }}
          <strong v-if="rightsDialog.ask?.subject" class="text-text">{{ rightsDialog.ask.subject }}</strong>
        </p>
        <p class="text-xs leading-relaxed text-text-dim">{{ t('sourceRights.note') }}</p>
        <label class="block space-y-1.5">
          <span class="text-sm text-text-dim">{{ t('sourceRights.holder') }}</span>
          <input v-model="holder" data-autofocus type="text" maxlength="150" autocomplete="off" :placeholder="t('sourceRights.holderPlaceholder')" class="w-full rounded-lg border border-border bg-panel-2 px-3 py-2 text-sm text-text focus:border-accent1/60 focus:outline-none focus-visible:outline-solid focus-visible:outline-2 focus-visible:outline-accent1" />
        </label>
        <label class="block space-y-1.5">
          <span class="text-sm text-text-dim">{{ t('sourceRights.basis') }}</span>
          <select v-model="basis" class="w-full rounded-lg border border-border bg-panel-2 px-3 py-2 text-sm text-text">
            <option v-for="b in RIGHTS_BASES" :key="b" :value="b">{{ t(`sourceRights.bases.${b}`) }}</option>
          </select>
        </label>
        <label class="block space-y-1.5">
          <span class="text-sm text-text-dim">{{ t('sourceRights.expiry') }}</span>
          <input v-model="expiryDay" type="date" :min="todayIso" data-testid="rights-expiry" class="w-full rounded-lg border border-border bg-panel-2 px-3 py-2 text-sm text-text" />
          <span class="block text-xs text-text-dim">{{ t('sourceRights.expiryHint') }}</span>
          <span v-if="expiryPast" role="alert" class="block text-xs text-status-failed">{{ t('sourceRights.expiryPast') }}</span>
        </label>
        <label class="flex items-start gap-2 text-sm text-text">
          <input v-model="confirmed" type="checkbox" class="mt-1" />
          <span>{{ t('sourceRights.confirm') }}</span>
        </label>
        <p v-if="rightsDialog.error" role="alert" class="text-xs text-status-failed">{{ rightsDialog.error }}</p>
        <div class="flex justify-end gap-2">
          <button type="button" class="rounded-lg border border-border px-3 py-2 text-sm text-text-dim hover:text-text" @click="cancelRights()">{{ t('sourceRights.cancel') }}</button>
          <button type="submit" :disabled="!canSend" class="accent-gradient rounded-lg px-4 py-2 text-sm font-medium text-white disabled:cursor-default disabled:opacity-50">{{ t('sourceRights.send') }}</button>
        </div>
      </form>
      </div>
    </div>
  </Teleport>
</template>
