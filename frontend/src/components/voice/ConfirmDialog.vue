<script setup lang="ts">
// A confirmation for a destructive step. With `requireText` the confirm button stays off until that text is typed.
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useDialogA11y } from '../../composables/useDialogA11y'
import { BTN, BTN_PRIMARY, FIELD } from '../score/studio/studioUi'

const props = defineProps<{ open: boolean; title: string; body: string; confirmLabel: string; requireText?: string; busy?: boolean; error?: string }>()
const emit = defineEmits<{ (e: 'confirm'): void; (e: 'cancel'): void }>()
const { t } = useI18n()
const dialog = ref<HTMLElement | null>(null)
const typed = ref('')
const ok = computed(() => !props.requireText || typed.value.trim() === props.requireText)
const { onKeydown } = useDialogA11y(dialog, () => props.open, () => emit('cancel'))
// Escape also works when the focus was lost (a button disabled while its request runs drops it to the page)
function onWindowKey(e: KeyboardEvent) { if (e.key === 'Escape' && props.open) emit('cancel') }
watch(() => props.open, (o) => { if (o) window.addEventListener('keydown', onWindowKey); else window.removeEventListener('keydown', onWindowKey) }, { immediate: true })
onBeforeUnmount(() => window.removeEventListener('keydown', onWindowKey))
watch(() => props.open, (o) => { if (o) typed.value = '' })
</script>

<template>
  <div v-if="open" class="fixed inset-0 z-50 flex items-center justify-center bg-[var(--scrim)] p-4">
    <div ref="dialog" role="dialog" aria-modal="true" aria-labelledby="vl-cf-title" aria-describedby="vl-cf-body" class="max-h-full w-full max-w-md overflow-auto rounded-2xl border border-border bg-panel p-5 text-text shadow-[var(--shadow-pop)]" @keydown="onKeydown">
      <h2 id="vl-cf-title" class="text-lg font-semibold">{{ title }}</h2>
      <p id="vl-cf-body" class="mt-2 text-sm text-text-dim">{{ body }}</p>
      <div v-if="requireText" class="mt-3">
        <label for="vl-cf-type" class="text-xs font-medium text-text-dim">{{ t('voiceLab.confirm.typeToConfirm', { name: requireText }) }}</label>
        <input id="vl-cf-type" v-model="typed" data-autofocus :class="[FIELD, 'mt-1']" autocomplete="off" />
      </div>
      <p v-if="error" role="alert" class="mt-3 text-sm text-status-failed">{{ error }}</p>
      <div class="mt-5 flex justify-end gap-2">
        <button type="button" :class="BTN" @click="emit('cancel')">{{ t('common.cancel') }}</button>
        <button type="button" :class="BTN_PRIMARY" :disabled="!ok || busy" @click="emit('confirm')">{{ confirmLabel }}</button>
      </div>
    </div>
  </div>
</template>
