<script setup lang="ts">
// Measured error on a fixed scale with the tolerance band drawn behind it. Purely visual; the numbers are always printed too.
import { computed } from 'vue'
import type { Band } from './studioHits'
const props = defineProps<{ errorMs: number | null; band: Band }>()
const span = computed(() => props.band.ms * 3)   // the scale shows +-3 bands; larger errors pin to the edge and are marked
const pos = computed(() => (props.errorMs === null ? 50 : 50 + Math.max(-1, Math.min(1, props.errorMs / span.value)) * 50))
const clipped = computed(() => props.errorMs !== null && Math.abs(props.errorMs) > span.value)
const bandW = computed(() => (props.band.ms / span.value) * 50)
</script>
<template>
  <span class="relative inline-block h-3 w-24 shrink-0 rounded bg-panel-2" aria-hidden="true">
    <span class="absolute inset-y-0 bg-status-done/30" :style="{ left: 50 - bandW + '%', width: bandW * 2 + '%' }"></span>
    <span class="absolute inset-y-0 start-1/2 w-px bg-text-dim"></span>
    <span v-if="errorMs !== null" class="absolute -top-0.5 h-4 w-1 -ms-0.5 rounded-sm" :class="clipped ? 'bg-status-failed' : Math.abs(errorMs) <= band.ms ? 'bg-status-done' : 'bg-status-queued'" :style="{ left: pos + '%' }"></span>
  </span>
</template>
