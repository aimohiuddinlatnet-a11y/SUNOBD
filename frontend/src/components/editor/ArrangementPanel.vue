<script setup lang="ts">
// Arrangement sections (REM-010): the song cut into sections by its section markers (Markers tab: "Add section").
// Duplicate a section (the rest moves later), move it earlier or later (the others swap places, the song keeps its
// length) or delete it (closing the gap). Clips are cut at the section edges first; notes, fades, warp markers and
// automation go with their section. Each action is one undo step. Pure logic: audio/arrangement.ts.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useEditorStore } from '../../stores/editor'
import { arrangementEnd, deleteSection, duplicateSection, moveSection, sectionsOf } from '../../audio/arrangement'
import type { ArrangementState } from '../../audio/arrangement'

const emit = defineEmits<{ changed: [] }>()
const { t } = useI18n()
const store = useEditorStore()
const say = ref('')

const state = (): ArrangementState => ({ lanes: store.project.lanes, markers: store.project.markers ?? [] })
const sections = computed(() => sectionsOf(store.project.markers ?? [], arrangementEnd(state(), store.project.bpm || 120)))
const clipsIn = (s: { start: number; end: number }): number =>
  store.project.lanes.reduce((n, l) => n + l.clips.filter((c) => c.timelineStart >= s.start - 0.001 && c.timelineStart < s.end - 0.001).length, 0)
const mm = (sec: number): string => `${Math.floor(sec / 60)}:${(sec % 60).toFixed(2).padStart(5, '0')}`
const newId = (): string => crypto.randomUUID()

const frozen = computed(() => store.project.lanes.some((l) => !!l.frozen))
function apply(next: ArrangementState | null, key: 'duplicate' | 'move' | 'remove', name: string): void {
  if (!next) return
  if (frozen.value) { say.value = t('arrange.frozen'); return }
  store.project.lanes = next.lanes
  store.project.markers = next.markers
  store.snapshot()
  say.value = t(`arrange.done.${key}`, { name })
  emit('changed')
}
function duplicate(id: string, name: string): void { apply(duplicateSection(state(), id, store.project.bpm || 120, newId)?.state ?? null, 'duplicate', name) }
function move(id: string, name: string, to: number): void { apply(moveSection(state(), id, to, store.project.bpm || 120, newId), 'move', name) }
function remove(id: string, name: string, ripple: boolean): void { apply(deleteSection(state(), id, store.project.bpm || 120, newId, ripple), 'remove', name) }
</script>

<template>
  <section class="flex flex-col gap-2 text-xs" :aria-label="t('arrange.title')" data-testid="arrange-panel">
    <p class="text-text-dim">{{ t('arrange.hint') }}</p>
    <p v-if="!sections.length" class="text-text-dim" data-testid="arrange-empty">{{ t('arrange.empty') }}</p>
    <ul v-else class="flex flex-col gap-1" data-testid="arrange-list">
      <li v-for="s in sections" :key="s.id" class="flex flex-wrap items-center gap-2 rounded border border-border/60 px-2 py-1" data-testid="arrange-row">
        <b class="min-w-[6rem]">{{ s.name }}</b>
        <span class="tabular-nums text-text-dim">{{ t('arrange.range', { start: mm(s.start), end: mm(s.end) }) }} · {{ t('arrange.clips', { n: clipsIn(s) }, clipsIn(s)) }}</span>
        <span class="ml-auto flex flex-wrap gap-1">
          <button type="button" class="rounded border border-border px-2 py-0.5 hover:bg-panel-2 disabled:opacity-40" :disabled="s.index === 0" data-testid="arrange-earlier" @click="move(s.id, s.name, s.index - 1)">{{ t('arrange.earlier') }}</button>
          <button type="button" class="rounded border border-border px-2 py-0.5 hover:bg-panel-2 disabled:opacity-40" :disabled="s.index === sections.length - 1" data-testid="arrange-later" @click="move(s.id, s.name, s.index + 1)">{{ t('arrange.later') }}</button>
          <button type="button" class="rounded border border-accent1 bg-accent1/10 px-2 py-0.5 text-accent1" :title="t('arrange.duplicateHint')" data-testid="arrange-duplicate" @click="duplicate(s.id, s.name)">{{ t('arrange.duplicate') }}</button>
          <button type="button" class="rounded border border-border px-2 py-0.5 hover:bg-panel-2" :title="t('arrange.removeHint')" data-testid="arrange-delete" @click="remove(s.id, s.name, true)">{{ t('arrange.remove') }}</button>
          <button type="button" class="rounded border border-border px-2 py-0.5 hover:bg-panel-2" data-testid="arrange-delete-keep" @click="remove(s.id, s.name, false)">{{ t('arrange.removeKeep') }}</button>
        </span>
      </li>
    </ul>
    <p v-if="frozen" class="text-text-dim" data-testid="arrange-frozen">{{ t('arrange.frozen') }}</p>
    <p v-if="say" class="text-text" role="status" data-testid="arrange-status">{{ say }}</p>
  </section>
</template>
