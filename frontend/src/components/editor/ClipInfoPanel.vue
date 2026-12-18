<script setup lang="ts">
// Clip info (STU-011): where a clip is, what it plays and how it is processed, and for a library track what made it (model,
// seed, settings, date) read from /api/tracks. A small non-modal card: the Editor's shortcuts keep working. Escape closes it.
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Clip } from '../../audio/timelineTypes'
import { clipInfo } from '../../audio/clipInfo'
import { listTracks } from '../../api/tracks'
import type { SavedTrack } from '../../api/tracks'

const props = defineProps<{ clip: Clip; bpm: number; sourceSeconds: number | null }>()
const emit = defineEmits<{ close: [] }>()
const { t } = useI18n()

const info = computed(() => clipInfo(props.clip, props.bpm, props.sourceSeconds))
const sec = (s: number): string => `${s.toFixed(3)} s`

const track = ref<SavedTrack | null>(null)
const state = ref<'idle' | 'loading' | 'failed'>('idle')
let seq = 0
watch(() => info.value.trackId, async (id) => {
  const my = ++seq
  track.value = null
  if (id == null) { state.value = 'idle'; return }
  state.value = 'loading'
  try {
    const found = (await listTracks()).find((x) => x.id === id) ?? null
    if (my !== seq) return
    track.value = found
    state.value = 'idle'
  } catch {
    if (my === seq) state.value = 'failed'
  }
}, { immediate: true })

const rows = computed<[string, string][]>(() => {
  const i = info.value
  const yn = (b: boolean): string => t(b ? 'clipTools.info.yes' : 'clipTools.info.no')
  const out: [string, string][] = [
    [t('clipTools.info.kind'), t(i.kind === 'midi' ? 'clipTools.info.midi' : 'clipTools.info.audio')],
    [t('clipTools.info.start'), sec(i.start)],
    [t('clipTools.info.end'), sec(i.end)],
    [t('clipTools.info.length'), sec(i.duration)],
    [t('clipTools.info.trim'), `${sec(i.trimStart)} - ${sec(i.trimEnd)}`],
  ]
  if (i.kind === 'audio') {
    if (i.sourceSeconds != null) out.push([t('clipTools.info.sourceLength'), sec(i.sourceSeconds)])
    out.push([
      t('clipTools.info.warp'),
      i.warp.on && i.warp.originalBpm
        ? t('clipTools.info.warpOn', { from: i.warp.originalBpm, to: i.warp.projectBpm, factor: i.warp.factor.toFixed(3) })
        : t('clipTools.info.warpOff'),
    ])
    out.push([t('clipTools.info.reversed'), yn(i.reversed)], [t('clipTools.info.markers'), String(i.markers)])
    out.push([t('clipTools.info.fades'), `${sec(i.fadeIn)} / ${sec(i.fadeOut)}`])
  } else {
    out.push([t('clipTools.info.notes'), String(i.notes ?? 0)])
    if (i.bars != null) out.push([t('clipTools.info.bars'), String(i.bars)])
    out.push([t('clipTools.info.repeats'), yn(i.loop)], [t('clipTools.info.linked'), yn(i.linked)])
  }
  out.push([t('clipTools.info.state'), [i.muted ? t('clipTools.info.muted') : '', i.solo ? t('clipTools.info.solo') : ''].filter(Boolean).join(', ') || '-'])
  return out
})
const trackRows = computed<[string, string][]>(() => {
  const k = track.value
  if (!k) return []
  const out: [string, string][] = [
    [t('clipTools.info.track'), `#${k.id}`],
    [t('clipTools.info.title2'), k.title],
    [t('clipTools.info.origin'), String(k.model)],
    [t('clipTools.info.created'), k.created_at],
  ]
  if (k.seed != null) out.push([t('clipTools.info.seed'), String(k.seed)])
  if (k.duration_ms != null) out.push([t('clipTools.info.trackLength'), sec(k.duration_ms / 1000)])
  // STU-011: the style prompt (generation params) and the lyrics the track was made from
  const style = k.params?.style
  if (typeof style === 'string' && style.trim()) out.push([t('clipTools.info.style'), style.trim().slice(0, 300)])
  if (k.lyrics?.trim()) out.push([t('clipTools.info.lyrics'), k.lyrics.trim().slice(0, 600)])
  return out
})
const params = computed(() => {
  const p = track.value?.params
  if (!p) return []
  return Object.entries(p).filter(([, v]) => v !== null && v !== '' && typeof v !== 'object').slice(0, 16).map(([k, v]) => `${k}: ${String(v)}`)
})

function onKey(e: KeyboardEvent): void { if (e.key === 'Escape') emit('close') }
onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <aside
    role="dialog" :aria-label="t('clipTools.info.title')" data-testid="clip-info"
    class="fixed bottom-4 right-4 z-40 max-h-[70svh] w-[min(22rem,calc(100vw-2rem))] overflow-y-auto rounded-xl border border-border bg-panel p-3 text-xs text-text shadow-xl"
  >
    <div class="mb-2 flex items-center justify-between gap-2">
      <h2 class="min-w-0 truncate text-sm font-semibold">{{ t('clipTools.info.title') }}: {{ info.label }}</h2>
      <button type="button" class="rounded px-2 py-0.5 text-text-dim hover:bg-panel-2 hover:text-text" :aria-label="t('clipTools.info.close')" @click="emit('close')">×</button>
    </div>
    <dl class="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
      <template v-for="[k, v] in rows" :key="k"><dt class="text-text-dim">{{ k }}</dt><dd class="min-w-0 break-words tabular-nums">{{ v }}</dd></template>
    </dl>
    <div v-if="info.kind === 'audio'" class="mt-3 border-t border-border/50 pt-2">
      <p v-if="info.trackId == null" class="text-text-dim">{{ t('clipTools.info.noTrack') }}</p>
      <p v-else-if="state === 'loading'" class="text-text-dim">{{ t('clipTools.info.loading') }}</p>
      <p v-else-if="state === 'failed' || !track" class="text-text-dim">{{ t('clipTools.info.failed') }}</p>
      <template v-else>
        <dl class="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
          <template v-for="[k, v] in trackRows" :key="k"><dt class="text-text-dim">{{ k }}</dt><dd class="min-w-0 whitespace-pre-line break-words tabular-nums">{{ v }}</dd></template>
        </dl>
        <template v-if="params.length">
          <p class="mt-2 text-text-dim">{{ t('clipTools.info.params') }}</p>
          <ul class="mt-1 space-y-0.5"><li v-for="p in params" :key="p" class="break-words">{{ p }}</li></ul>
        </template>
      </template>
    </div>
  </aside>
</template>
