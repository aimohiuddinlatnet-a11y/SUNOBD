<script setup lang="ts">
// One panel for recording, markers and automation (kept out of EditorPage's own template). Tabs: Record, Markers,
// Automation. Mounted by EditorPage; everything else comes from the editor store and the transport it passes in.
import { computed, nextTick, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useEditorStore } from '../../stores/editor'
import { useStudioTools } from '../../composables/useStudioTools'
import RecordPanel from './RecordPanel.vue'
import AutomationPanel from './AutomationPanel.vue'
import ArrangementPanel from './ArrangementPanel.vue'
import { markerAt, nextMarker, prevMarker, markersToText } from '../../audio/markers'
import type { RecTransport } from '../../composables/useRecordingSession'
import type { CountInBars } from '../../audio/recordingMath'

defineProps<{
  transport: RecTransport
  save: (file: File, title: string) => Promise<{ url: string; title: string }>
  register: (url: string, buffer: AudioBuffer) => void
  countInBars: CountInBars
}>()
const emit = defineEmits<{ (e: 'close'): void; (e: 'changed'): void; (e: 'seek', t: number): void; (e: 'update:countInBars', v: CountInBars): void }>()

const store = useEditorStore()
const tools = useStudioTools()
const { t } = useI18n()
type Tab = 'record' | 'markers' | 'automation' | 'arrange'
const tab = ref<Tab>('record')
/** The tab ids; the labels are the `editor.studioDock.tabs.<id>` messages. */
const TABS: { id: Tab }[] = [{ id: 'record' }, { id: 'markers' }, { id: 'automation' }, { id: 'arrange' }]

/** Tablist keyboard model: Left/Right/Home/End move to (and open) the neighbouring tab; only the open tab is in the Tab order. */
function onTabKey(ev: KeyboardEvent): void {
  const i = TABS.findIndex((x) => x.id === tab.value)
  const to = ev.key === 'ArrowRight' ? (i + 1) % TABS.length : ev.key === 'ArrowLeft' ? (i - 1 + TABS.length) % TABS.length : ev.key === 'Home' ? 0 : ev.key === 'End' ? TABS.length - 1 : -1
  if (to < 0) return
  ev.preventDefault(); ev.stopPropagation()
  tab.value = TABS[to].id
  void nextTick(() => (ev.currentTarget as HTMLElement | null)?.querySelector<HTMLElement>(`[data-tab-id="${TABS[to].id}"]`)?.focus())
}
const here = computed(() => markerAt(tools.markers.value, store.playheadSec))
function addHere(section = false): void { tools.addMarkerAt(store.playheadSec, undefined, section) }
function rename(id: string, name: string): void { tools.renameMarkerTo(id, name) }
function jump(dir: 1 | -1): void {
  const m = dir > 0 ? nextMarker(tools.markers.value, store.playheadSec) : prevMarker(tools.markers.value, store.playheadSec)
  if (m) emit('seek', m.t)
}
const asText = computed(() => markersToText(tools.markers.value))
</script>

<template>
  <div class="flex w-full flex-col gap-2 rounded-lg border border-border/60 bg-panel/70 p-3 shadow-sm backdrop-blur-md" data-testid="studio-dock">
    <div class="flex flex-wrap items-center gap-2">
      <div class="flex min-w-0 flex-wrap items-center gap-2" role="tablist" :aria-label="t('editor.studioDock.tablist')" @keydown="onTabKey">
        <button
          v-for="tb in TABS" :key="tb.id" type="button" role="tab" :aria-selected="tab === tb.id" :tabindex="tab === tb.id ? 0 : -1"
          class="rounded border px-3 py-1 text-xs font-medium" :class="tab === tb.id ? 'border-accent1 bg-accent1/10 text-accent1' : 'border-border text-text-dim hover:bg-panel'"
          :data-testid="'tab-' + tb.id" :data-tab-id="tb.id" @click="tab = tb.id"
        >{{ t(`editor.studioDock.tabs.${tb.id}`) }}</button>
      </div>
      <button type="button" class="ml-auto rounded border border-border px-2 py-1 text-xs text-text-dim hover:text-text" :aria-label="t('editor.studioDock.close')" @click="emit('close')">{{ t('editor.studioDock.close') }}</button>
    </div>

    <div v-show="tab === 'record'">
      <RecordPanel :transport="transport" :save="save" :register="register" :count-in-bars="countInBars" @update:count-in-bars="(v) => emit('update:countInBars', v)" />
    </div>

    <section v-show="tab === 'markers'" class="flex flex-col gap-2 text-xs" :aria-label="t('editor.studioDock.markers.panel')" data-testid="markers-panel">
      <div class="flex flex-wrap items-center gap-2">
        <button type="button" class="rounded border border-accent1 bg-accent1/10 px-3 py-1.5 font-medium text-accent1" data-testid="add-marker" @click="addHere(false)">{{ t('editor.studioDock.markers.add') }}</button>
        <button type="button" class="rounded border border-border px-2 py-1.5 hover:bg-panel" data-testid="add-section" @click="addHere(true)">{{ t('editor.studioDock.addSection') }}</button>
        <button type="button" class="rounded border border-border px-2 py-1.5 hover:bg-panel" @click="jump(-1)">{{ t('editor.studioDock.markers.prev') }}</button>
        <button type="button" class="rounded border border-border px-2 py-1.5 hover:bg-panel" @click="jump(1)">{{ t('editor.studioDock.markers.next') }}</button>
        <span v-if="here" class="text-text-dim">{{ t('editor.studioDock.markers.inLabel') }} <b class="text-text">{{ here.name }}</b></span>
      </div>
      <ul v-if="tools.markers.value.length" class="flex flex-col gap-1" data-testid="marker-list">
        <li v-for="m in tools.markers.value" :key="m.id" class="flex items-center gap-2">
          <button type="button" class="w-20 rounded border border-border px-1 py-0.5 text-left tabular-nums hover:bg-panel" :aria-label="t('editor.studioDock.markers.goTo', { name: m.name })" @click="emit('seek', m.t)">{{ m.t.toFixed(2) }} s</button>
          <input :value="m.name" class="min-w-0 flex-1 rounded border border-border bg-panel-2 px-1.5 py-0.5" :aria-label="t('editor.studioDock.markers.nameAria', { name: m.name })" @change="rename(m.id, ($event.target as HTMLInputElement).value)" />
          <span v-if="m.section" class="text-status-done">{{ t('editor.studioDock.markers.section') }}</span>
          <button type="button" class="rounded border border-border px-2 py-0.5 text-text-dim hover:text-text" :aria-label="t('editor.studioDock.markers.deleteAria', { name: m.name })" @click="tools.removeMarkerById(m.id)">{{ t('editor.studioDock.markers.delete') }}</button>
        </li>
      </ul>
      <p v-else class="text-text-dim">{{ t('editor.studioDock.markers.empty') }}</p>
      <details v-if="tools.markers.value.length" class="text-text-dim"><summary class="cursor-pointer">{{ t('editor.studioDock.markers.listAsText') }}</summary><pre class="mt-1 select-all whitespace-pre-wrap rounded bg-panel-2 p-2 text-text">{{ asText }}</pre></details>
    </section>

    <div v-show="tab === 'automation'"><AutomationPanel /></div>

    <div v-show="tab === 'arrange'"><ArrangementPanel @changed="emit('changed')" /></div>
  </div>
</template>
