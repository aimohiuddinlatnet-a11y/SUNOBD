<script setup lang="ts">
// Untranslatable text that came from the backend (a free-text detail, an error message, a rule). It is kept out of the normal
// reading flow and shown only inside a technical-details disclosure.
import { useI18n } from 'vue-i18n'

defineProps<{ text: string | null | undefined }>()
const { t } = useI18n()
</script>

<template>
  <details v-if="text" class="inline align-baseline"><summary class="inline cursor-pointer text-xs text-text-dim underline">{{ t('scoreStudio.tech.summary') }}</summary><code class="ms-1 break-all font-mono text-xs">{{ text }}</code></details>
</template>
