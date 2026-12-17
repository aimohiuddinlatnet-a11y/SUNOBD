<script setup lang="ts">
// Video import: a file input (keyboard and screen-reader friendly) that uploads after the rights prompt.
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import UploadIcon from '../../shared/icons/UploadIcon.vue'
import type { Capabilities } from '../../../api/videoScore'
import { BTN_PRIMARY, CARD, FOCUS } from './studioUi'

const props = defineProps<{ busy: string; attested: boolean; capabilities: Capabilities | null; useVlm: boolean; disabled: boolean }>()
const emit = defineEmits<{ (e: 'pick', f: File): void; (e: 'update:useVlm', v: boolean): void }>()
const { t } = useI18n()
const input = ref<HTMLInputElement | null>(null)
const name = ref('')
function onChange(ev: Event) {
  const f = (ev.target as HTMLInputElement).files?.[0]
  if (!f) return
  name.value = f.name
  emit('pick', f)
  if (input.value) input.value.value = '' // the same file can be picked again after a failure
}
const vlmKnown = () => props.capabilities?.vlm_available !== undefined
</script>

<template>
  <section :class="CARD" :aria-labelledby="'vs-import-h'">
    <h2 id="vs-import-h" class="text-base font-semibold">{{ t('scoreStudio.import.title') }}</h2>
    <p class="mt-1 text-sm text-text-dim">{{ t('scoreStudio.import.hint') }}</p>
    <div class="mt-3 flex flex-wrap items-center gap-3">
      <input ref="input" id="vs-file" type="file" accept="video/*,.mp4,.mov,.mkv,.webm,.avi" class="sr-only" :disabled="disabled || !!busy" @change="onChange" />
      <label for="vs-file" :class="[BTN_PRIMARY, (disabled || busy) && 'pointer-events-none opacity-50', 'cursor-pointer has-[:focus-visible]:outline']" tabindex="-1">
        <UploadIcon class="h-4 w-4" />{{ t('scoreStudio.import.choose') }}
      </label>
      <label class="flex items-center gap-2 text-sm" :class="FOCUS">
        <input type="checkbox" :checked="useVlm" :disabled="capabilities?.vlm_available !== true" @change="emit('update:useVlm', ($event.target as HTMLInputElement).checked)" />
        <span>{{ t('scoreStudio.import.vlm') }}</span>
      </label>
      <span v-if="name" class="truncate text-sm text-text-dim">{{ name }}</span>
    </div>
    <p v-if="!vlmKnown() || capabilities?.vlm_available !== true" class="mt-2 text-xs text-text-dim">{{ t('scoreStudio.import.heuristic') }}</p>
    <p v-if="!attested" class="mt-2 text-xs text-text-dim">{{ t('scoreStudio.import.rightsFirst') }}</p>
    <p v-if="busy" role="status" class="mt-3 flex items-center gap-2 text-sm text-text-dim">
      <span class="inline-block h-4 w-4 animate-spin rounded-full border-2 border-accent1 border-t-transparent motion-reduce:animate-none" aria-hidden="true"></span>
      {{ t(`scoreStudio.import.busy.${busy}`) }}
    </p>
  </section>
</template>
