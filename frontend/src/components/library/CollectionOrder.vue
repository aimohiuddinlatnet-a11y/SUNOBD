<script setup lang="ts">
// The order of a playlist / album: drag a row (or use the arrows) and the new order is saved at once.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import * as api from '../../api/dataSafety'

const props = defineProps<{ collectionId: number; trackIds: number[]; titleOf: (id: number) => string; kind?: string; artworkTrackId?: number | null }>()
const emit = defineEmits<{ changed: [ids: number[]]; meta: [meta: { kind?: string; artwork_track_id?: number | null }] }>()
const kind = computed(() => props.kind ?? 'playlist')
const artwork = computed(() => props.artworkTrackId ?? null)
async function setKind(album: boolean) {
  try { await api.setCollectionMeta(props.collectionId, { kind: album ? 'album' : 'playlist' }); emit('meta', { kind: album ? 'album' : 'playlist' }) } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
async function setArtwork(v: string) {
  try { await api.setCollectionMeta(props.collectionId, { artwork_track_id: v === '' ? null : Number(v) }); emit('meta', { artwork_track_id: v === '' ? null : Number(v) }) } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
const { t } = useI18n()
const error = ref('')
const saved = ref(false)
const dragging = ref<number | null>(null)
const ids = computed(() => props.trackIds)

async function commit(next: number[]) {
  error.value = ''
  try {
    const r = await api.reorderCollection(props.collectionId, next)
    saved.value = true
    emit('changed', r.track_ids)
  } catch (e) { error.value = e instanceof Error ? e.message : String(e) }
}
function move(index: number, by: number) {
  const next = [...ids.value]
  const to = index + by
  if (to < 0 || to >= next.length) return
  ;[next[index], next[to]] = [next[to], next[index]]
  void commit(next)
}
function drop(target: number) {
  const from = dragging.value
  dragging.value = null
  if (from == null || from === target) return
  const next = [...ids.value]
  const [moved] = next.splice(from, 1)
  next.splice(target, 0, moved)
  void commit(next)
}
</script>

<template>
  <details class="border-b border-border px-4 py-2 text-sm" data-testid="collection-order">
    <summary class="cursor-pointer text-text-dim">{{ t('collectionOrder.title') }} ({{ ids.length }})</summary>
    <ol class="mt-2 space-y-1">
      <li
        v-for="(id, i) in ids" :key="id" draggable="true" class="flex items-center gap-2 rounded-lg border border-border bg-panel-2 px-2 py-1"
        :class="dragging === i ? 'opacity-50' : ''" data-testid="order-row"
        @dragstart="dragging = i" @dragover.prevent @drop.prevent="drop(i)" @dragend="dragging = null"
      >
        <span class="cursor-grab select-none text-text-dim" :title="t('collectionOrder.drag')" aria-hidden="true">⠿</span>
        <span class="w-6 text-xs tabular-nums text-text-dim">{{ i + 1 }}</span>
        <span class="min-w-0 flex-1 truncate text-text">{{ titleOf(id) }}</span>
        <button type="button" class="px-1 text-text-dim hover:text-text disabled:opacity-30" :disabled="i === 0" :aria-label="t('collectionOrder.up')" data-testid="order-up" @click="move(i, -1)">↑</button>
        <button type="button" class="px-1 text-text-dim hover:text-text disabled:opacity-30" :disabled="i === ids.length - 1" :aria-label="t('collectionOrder.down')" data-testid="order-down" @click="move(i, 1)">↓</button>
      </li>
    </ol>
    <div class="mt-2 flex flex-wrap items-center gap-3 text-xs">
      <label class="flex items-center gap-1 text-text-dim"><input type="checkbox" :checked="kind === 'album'" data-testid="album-toggle" @change="setKind(($event.target as HTMLInputElement).checked)" /> {{ t('collectionOrder.album') }}</label>
      <label v-if="kind === 'album'" class="flex items-center gap-1 text-text-dim">{{ t('collectionOrder.artwork') }}
        <select class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :value="artwork ?? ''" data-testid="album-artwork" @change="setArtwork(($event.target as HTMLSelectElement).value)">
          <option value="">–</option>
          <option v-for="id in ids" :key="id" :value="id">{{ titleOf(id) }}</option>
        </select>
      </label>
      <a :href="api.albumExportUrl(collectionId)" class="max-w-[12rem] truncate whitespace-nowrap rounded border border-border px-2 py-0.5 text-text hover:bg-accent1/10" :title="t('collectionOrder.exportHint')" data-testid="album-export" download>{{ t('collectionOrder.export') }}</a>
    </div>
    <p v-if="saved && !error" class="mt-1 text-xs text-status-done" role="status">{{ t('collectionOrder.saved') }}</p>
    <p v-if="error" class="mt-1 text-xs text-status-failed" role="alert">{{ error }}</p>
  </details>
</template>
