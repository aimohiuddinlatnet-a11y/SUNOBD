<script setup lang="ts">
// Class shape + state text of one hit. The state is always written out; colour and shape only reinforce it.
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { HitClass } from '../../../api/videoScore'
import type { HitState } from './studioHits'

const props = defineProps<{ cls: HitClass | null; state: HitState }>()
const { t } = useI18n()
const GLYPH: Record<HitState, string> = { honoured: '✓', placed: '≈', unresolved: '✕', excluded: '–', accepted: '!', unmeasured: '?' }
const TONE: Record<HitState, string> = {
  honoured: 'text-status-done border-status-done', placed: 'text-status-queued border-status-queued', unresolved: 'text-status-failed border-status-failed', excluded: 'text-text-dim border-border',
  accepted: 'text-status-queued border-status-queued', unmeasured: 'text-text-dim border-border',
}
const shape = computed(() => (props.cls === 'mandatory' ? 'bg-current' : props.cls === 'optional' ? 'rounded-full border-2' : 'border-2'))
</script>

<template>
  <span class="inline-flex items-center gap-1.5 text-xs">
    <span class="inline-block h-3 w-3 shrink-0 border" :class="[TONE[state], shape, cls === 'mandatory' && 'rounded-sm']" aria-hidden="true"></span>
    <span class="rounded border px-1.5" :class="TONE[state]"><span aria-hidden="true">{{ GLYPH[state] }} </span>{{ t(`scoreStudio.hits.st.${state}`) }}</span>
    <span class="text-text-dim">{{ cls ? t(`scoreStudio.hits.class.${cls}`) : t('scoreStudio.hits.class.notReported') }}</span>
  </span>
</template>
