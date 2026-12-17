<script setup lang="ts">
// Class of one hit (mandatory / preferred / optional). Only the user changes it, here. Lowering a mandatory hit asks for an
// explicit confirmation first, because it removes the hit from the 100 % mandatory-coverage requirement.
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import type { HitClass } from '../../../api/videoScore'
import { HIT_CLASSES, isLowering } from './studioHits'
import { BTN, BTN_PRIMARY, FIELD, FOCUS, LABEL } from './studioUi'

const props = defineProps<{ hitId: string; cls: HitClass | null; disabled?: boolean }>()
const emit = defineEmits<{ (e: 'change', cls: HitClass): void }>()
const { t } = useI18n()
const asking = ref<HitClass | null>(null)

function onPick(e: Event) {
  const el = e.target as HTMLSelectElement
  const to = el.value as HitClass
  if (!props.cls || to === props.cls) return
  if (isLowering(props.cls, to)) { asking.value = to; el.value = props.cls; return }
  emit('change', to)
}
function confirmLower() { const to = asking.value; asking.value = null; if (to) emit('change', to) }
</script>

<template>
  <div>
    <label :class="LABEL" :for="`h-c-${hitId}`">{{ t('scoreStudio.hits.cls') }}</label>
    <select :id="`h-c-${hitId}`" :class="FIELD" :value="cls ?? ''" :disabled="disabled || cls === null" @change="onPick">
      <option v-if="cls === null" value="">{{ t('scoreStudio.hits.class.notReported') }}</option>
      <option v-for="c in HIT_CLASSES" :key="c" :value="c">{{ t(`scoreStudio.hits.class.${c}`) }}</option>
    </select>
    <div v-if="asking" role="alertdialog" :aria-label="t('scoreStudio.hits.class.mandatory')" class="mt-1 space-y-1.5 rounded-lg border border-status-queued bg-panel p-2 text-xs">
      <p>{{ t('scoreStudio.hits.lowerAsk', { to: t(`scoreStudio.hits.class.${asking}`) }) }}</p>
      <div class="flex gap-1.5">
        <button type="button" :class="BTN_PRIMARY" @click="confirmLower">{{ t('scoreStudio.hits.lowerYes', { to: t(`scoreStudio.hits.class.${asking}`) }) }}</button>
        <button type="button" :class="[BTN, FOCUS]" @click="asking = null">{{ t('scoreStudio.hits.lowerNo') }}</button>
      </div>
    </div>
  </div>
</template>
