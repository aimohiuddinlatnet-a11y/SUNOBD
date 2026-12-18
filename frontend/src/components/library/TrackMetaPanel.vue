<script setup lang="ts">
// A track's description (editable), its edit history and its lineage (parent / remixes), from the backend's recorded links.
import { onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import * as api from '../../api/dataSafety'

const props = defineProps<{ trackId: number; description?: string; readonly?: boolean }>()
const emit = defineEmits<{ saved: [description: string] }>()
const { t } = useI18n()
const text = ref(props.description ?? '')
const revisions = ref<api.TrackRevision[]>([])
const graph = ref<api.LineageGraph | null>(null)
const error = ref('')
const lrc = ref('')
const timingSource = ref<string | null>(null)

async function load() {
  error.value = ''
  try {
    ;[revisions.value, graph.value] = await Promise.all([api.listTrackRevisions(props.trackId), api.getLineage(props.trackId)])
    const tm = await api.getLyricTiming(props.trackId)
    timingSource.value = tm.source
    lrc.value = tm.lines.map((l) => `[${fmt(l.t)}]${l.text}`).join('\n')
  } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
const fmt = (t: number): string => `${String(Math.floor(t / 60)).padStart(2, '0')}:${(t % 60).toFixed(2).padStart(5, '0')}`
async function saveTiming() {
  try { const r = await api.putLyricTiming(props.trackId, lrc.value); timingSource.value = r.source; error.value = '' } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
async function estimateTiming() {
  try { const r = await api.estimateLyricTiming(props.trackId); timingSource.value = r.source; lrc.value = r.lines.map((l) => `[${fmt(l.t)}]${l.text}`).join('\n'); error.value = '' } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
const confidences = ref<(number | null)[]>([])
const aligning = ref(false)
const unalignedCount = ref(0)
async function alignTiming() {
  aligning.value = true
  try {
    const r = await api.alignLyricTiming(props.trackId)
    timingSource.value = r.source
    lrc.value = r.lines.map((l) => `[${fmt(l.t)}]${l.text}`).join('\n')
    confidences.value = r.lines.map((l) => l.confidence)
    unalignedCount.value = r.unaligned?.length ?? 0
    error.value = ''
  } catch (e) { error.value = e instanceof Error ? e.message : String(e) } finally { aligning.value = false }
}
async function save() {
  try {
    await api.updateTrackMeta(props.trackId, { description: text.value })
    emit('saved', text.value)
    revisions.value = await api.listTrackRevisions(props.trackId)
  } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
const relationOf = (id: number): string => graph.value?.edges.find((e) => e.to === id)?.relation ?? ''
watch(() => props.trackId, load)
watch(() => props.description, (v) => { text.value = v ?? '' })
onMounted(load)
</script>

<template>
  <div class="space-y-3 rounded-lg border border-border p-3 text-sm" data-testid="track-meta">
    <label class="block">
      <span class="text-xs font-medium text-text-dim">{{ t('libraryMeta.description') }}</span>
      <textarea v-model="text" rows="2" maxlength="5000" :disabled="readonly" class="mt-1 w-full rounded-lg border border-border bg-panel-2 p-2 text-sm text-text" :placeholder="t('libraryMeta.descriptionPlaceholder')" data-testid="track-description"></textarea>
    </label>
    <button v-if="!readonly" type="button" class="rounded-lg border border-border px-3 py-1 text-sm text-text hover:bg-accent1/10" data-testid="track-description-save" @click="save">{{ t('libraryMeta.save') }}</button>
    <p v-if="error" class="text-xs text-status-failed">{{ error }}</p>
    <div>
      <h4 class="text-xs font-medium text-text-dim">{{ t('libraryMeta.timing') }}</h4>
      <p class="text-xs text-text-dim">{{ t('libraryMeta.timingHint') }}<span v-if="timingSource"> ({{ timingSource }})</span></p>
      <textarea v-model="lrc" rows="4" :disabled="readonly" class="mt-1 w-full rounded-lg border border-border bg-panel-2 p-2 font-mono text-xs text-text" placeholder="[00:12.50]first line" data-testid="lrc-text"></textarea>
      <p v-if="confidences.length" class="mt-1 text-xs tabular-nums text-text-dim" data-testid="lrc-confidence">
        {{ t('libraryMeta.confidence') }}: <span v-for="(c, i) in confidences" :key="i" :class="(c ?? 0) < 0.3 ? 'text-status-failed' : ''">{{ i + 1 }}={{ c === null ? '-' : c.toFixed(2) }}<span v-if="i < confidences.length - 1">, </span></span>
      </p>
      <p v-if="unalignedCount" class="text-xs text-text-dim" data-testid="lrc-unaligned">{{ t('libraryMeta.unaligned', { n: unalignedCount }) }}</p>
      <div v-if="!readonly" class="mt-1 flex flex-wrap gap-2">
        <button type="button" class="rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-accent1/10" data-testid="lrc-save" @click="saveTiming">{{ t('libraryMeta.save') }}</button>
        <button type="button" class="rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-accent1/10" data-testid="lrc-estimate" @click="estimateTiming">{{ t('libraryMeta.estimate') }}</button>
        <button type="button" :disabled="aligning" class="rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-accent1/10" data-testid="lrc-align" @click="alignTiming">{{ aligning ? t('libraryMeta.aligning') : t('libraryMeta.align') }}</button>
        <a :href="`/api/tracks/${trackId}/lyrics-timing.lrc`" class="rounded-lg border border-border px-2 py-1 text-xs text-text hover:bg-accent1/10" download>{{ t('libraryMeta.exportLrc') }}</a>
      </div>
    </div>
    <div>
      <h4 class="text-xs font-medium text-text-dim">{{ t('libraryMeta.revisions') }}</h4>
      <p v-if="!revisions.length" class="text-xs text-text-dim">{{ t('libraryMeta.noRevisions') }}</p>
      <ul v-else class="mt-1 max-h-32 space-y-0.5 overflow-auto text-xs" data-testid="track-revisions">
        <li v-for="r in revisions" :key="r.id"><time class="tabular-nums text-text-dim">{{ r.created_at }}</time> · {{ r.title }}<span v-if="r.description"> · {{ r.description }}</span></li>
      </ul>
    </div>
    <div>
      <h4 class="text-xs font-medium text-text-dim">{{ t('libraryMeta.lineage') }}</h4>
      <p v-if="!graph || graph.nodes.length < 2" class="text-xs text-text-dim">{{ t('libraryMeta.lineageNone') }}</p>
      <ul v-else class="mt-1 space-y-0.5 text-xs" data-testid="track-lineage">
        <li v-for="n in graph.nodes" :key="n.id" :class="n.role === 'self' ? 'font-semibold text-text' : 'text-text-dim'">
          <template v-if="n.role === 'self'">{{ n.title || '#' + n.id }} ({{ t('libraryMeta.self') }})</template>
          <template v-else>
            {{ n.role === 'ancestor' ? '↑' : '↳' }} {{ n.missing ? '#' + n.id : n.title || '#' + n.id }}
            <span v-if="relationOf(n.role === 'descendant' ? n.id : graph.track_id)">· {{ t('libraryMeta.relation.' + relationOf(n.role === 'descendant' ? n.id : graph.track_id)) }}</span>
          </template>
        </li>
      </ul>
    </div>
  </div>
</template>
