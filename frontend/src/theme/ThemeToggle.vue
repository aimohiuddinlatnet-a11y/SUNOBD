<script setup lang="ts">
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { useThemeStore } from './themeStore'

const theme = useThemeStore()
const { t } = useI18n()
const label = computed(() => t(`header.theme.${theme.mode}`))
const title = computed(() => t('header.theme.title', { mode: label.value }))
</script>

<template>
  <button
    type="button"
    :title="title"
    :aria-label="title"
    class="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg text-text-dim transition-colors hover:bg-panel-2 hover:text-text focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
    data-testid="theme-toggle"
    :data-mode="theme.mode"
    @click="theme.cycle()"
  >
    <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <!-- Auto: a half-filled disc; Dark: a moon; Light: a sun -->
      <template v-if="theme.mode === 'auto'">
        <circle cx="12" cy="12" r="9" />
        <path d="M12 3a9 9 0 0 1 0 18z" fill="currentColor" />
      </template>
      <path v-else-if="theme.mode === 'dark'" d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
      <template v-else>
        <circle cx="12" cy="12" r="4" />
        <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
      </template>
    </svg>
  </button>
</template>
