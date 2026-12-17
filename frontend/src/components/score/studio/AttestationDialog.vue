<script setup lang="ts">
// The rights prompt: shown before an upload, a generation or an export when no attestation is on record this session.
// The confirm button stays disabled until the owner/licence box is ticked. The text is the attestation the backend records.
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useDialogA11y } from '../../../composables/useDialogA11y'
import type { AttestFor } from '../../../stores/videoScore'
import { BTN, BTN_PRIMARY, FOCUS } from './studioUi'

const props = defineProps<{ open: boolean; purpose: AttestFor | null }>()
const emit = defineEmits<{
  (e: 'confirm', v: { thirdPartyMusicPresent: boolean; allowReferenceAudio: boolean; thirdPartyMusicLicensed: boolean }): void
  (e: 'cancel'): void
}>()
const { t } = useI18n()
const dialog = ref<HTMLElement | null>(null)
const owns = ref(false)
const thirdParty = ref(false)
const thirdLicensed = ref(false)
const refAudio = ref(false)
const { onKeydown } = useDialogA11y(dialog, () => props.open, () => emit('cancel'))

function confirm() {
  if (!owns.value) return
  emit('confirm', { thirdPartyMusicPresent: thirdParty.value, allowReferenceAudio: refAudio.value, thirdPartyMusicLicensed: thirdParty.value && thirdLicensed.value })
}
const box = `h-4 w-4 shrink-0 accent-[var(--color-accent1-strong)] ${FOCUS}`
</script>

<template>
  <div v-if="open" class="fixed inset-0 z-50 flex items-center justify-center bg-[var(--scrim)] p-4">
    <div ref="dialog" role="dialog" aria-modal="true" aria-labelledby="vs-attest-title" aria-describedby="vs-attest-body" class="w-full max-w-lg rounded-2xl border border-border bg-panel p-5 text-text shadow-[var(--shadow-pop)]" @keydown="onKeydown">
      <h2 id="vs-attest-title" class="text-lg font-semibold">{{ t('scoreStudio.attest.title') }}</h2>
      <p id="vs-attest-body" class="mt-2 text-sm text-text-dim">{{ t(`scoreStudio.attest.why.${purpose ?? 'upload'}`) }}</p>
      <div class="mt-4 space-y-3 text-sm">
        <label class="flex items-start gap-2"><input v-model="owns" data-autofocus type="checkbox" :class="box" /><span>{{ t('scoreStudio.attest.owns') }}</span></label>
        <label class="flex items-start gap-2"><input v-model="thirdParty" type="checkbox" :class="box" /><span>{{ t('scoreStudio.attest.thirdParty') }}</span></label>
        <label v-if="thirdParty" class="ms-6 flex items-start gap-2"><input v-model="thirdLicensed" type="checkbox" :class="box" /><span>{{ t('scoreStudio.attest.thirdLicensed') }}</span></label>
        <label class="flex items-start gap-2"><input v-model="refAudio" type="checkbox" :class="box" /><span>{{ t('scoreStudio.attest.refAudio') }}</span></label>
      </div>
      <p class="mt-3 text-xs text-text-dim">{{ t('scoreStudio.attest.local') }}</p>
      <div class="mt-5 flex justify-end gap-2">
        <button type="button" :class="BTN" @click="emit('cancel')">{{ t('common.cancel') }}</button>
        <button type="button" :class="BTN_PRIMARY" :disabled="!owns" @click="confirm">{{ t('scoreStudio.attest.confirm') }}</button>
      </div>
    </div>
  </div>
</template>
