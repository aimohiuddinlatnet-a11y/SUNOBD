<script setup lang="ts">
// Shows a backend code (reason, step, status ...) as a translated label. A code with no translation is NEVER shown as a label:
// a generic translated sentence appears instead and the raw code sits only inside the technical-details disclosure.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'

const props = defineProps<{ family: string; code: string | number | null | undefined }>()
const { t, te } = useI18n()
const key = computed(() => {
  const base = `scoreStudio.${props.family}.${String(props.code)}`
  const more = `scoreStudio2.${props.family}.${String(props.code)}` // labels added after the first Score Studio locale
  return !te(base) && !te(base, 'en') && (te(more) || te(more, 'en')) ? more : base
})
const known = computed(() => props.code !== null && props.code !== undefined && props.code !== '' && (te(key.value) || te(key.value, 'en')))
</script>

<template>
  <span v-if="code === null || code === undefined || code === ''">-</span>
  <span v-else-if="known" :data-code="code">{{ t(key) }}</span>
  <span v-else data-unknown-code>{{ t('scoreStudio.unknownCode') }} <details class="inline align-baseline"><summary class="inline cursor-pointer text-text-dim underline">{{ t('scoreStudio.tech.summary') }}</summary><code class="ms-1 break-all font-mono text-xs">{{ code }}</code></details></span>
</template>
