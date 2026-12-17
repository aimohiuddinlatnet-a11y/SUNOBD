<script setup lang="ts">
// The correction-ladder step that honoured a hit, or UNRESOLVED / EXCLUDED / ACCEPTED. Always text; the glyph only reinforces.
// Synthetic accents are labelled as such (never presented as recorded or AI-generated music).
import { useI18n } from 'vue-i18n'
import type { LadderBadgeKind } from './studioHits'

defineProps<{ kind: LadderBadgeKind }>()
const { t } = useI18n()
const TONE: Record<LadderBadgeKind, string> = {
  NATIVE: 'text-status-done border-status-done', WARP: 'text-status-done border-status-done', BAR_EDIT: 'text-status-done border-status-done',
  REPAINT: 'text-status-done border-status-done', ACCENT_SYNTH: 'text-status-queued border-status-queued', ACCENT_AI: 'text-status-queued border-status-queued',
  PLACED: 'text-status-queued border-status-queued', UNRESOLVED: 'text-status-failed border-status-failed', EXCLUDED: 'text-text-dim border-border', ACCEPTED: 'text-status-queued border-status-queued', NONE: 'text-text-dim border-border',
}
const GLYPH: Record<LadderBadgeKind, string> = {
  NATIVE: '●', WARP: '~', BAR_EDIT: '|', ACCENT_SYNTH: '*', ACCENT_AI: '*', REPAINT: '↻', PLACED: '≈', UNRESOLVED: '✕', EXCLUDED: '–', ACCEPTED: '!', NONE: '?',
}
</script>

<template>
  <span class="inline-flex items-center gap-1 rounded border px-1.5 text-xs" :class="TONE[kind]" :data-ladder="kind"><span aria-hidden="true">{{ GLYPH[kind] }}</span>{{ t(`scoreStudio.ladder.${kind}`) }}</span>
</template>
