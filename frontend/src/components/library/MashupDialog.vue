<script setup lang="ts">
// "Mashup": combine the chosen library track with a second one (tempo and key matched, layered or crossfaded). The
// backend does the audio work and enforces the source rights of both tracks; a refusal reopens the shared rights dialog.
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useDialogA11y } from '../../composables/useDialogA11y'
import { createMashup } from '../../api/mashup'
import type { MashupRequest } from '../../api/mashup'
import { listTracks } from '../../api/tracks'
import type { SavedTrack } from '../../api/tracks'

const props = defineProps<{ trackId: number; trackTitle: string }>()
const emit = defineEmits<{ close: []; created: [id: number] }>()
const { t } = useI18n()
const dialogEl = ref<HTMLElement | null>(null)
const { onKeydown } = useDialogA11y(dialogEl, () => true, () => emit('close'))
const tracks = ref<SavedTrack[]>([])
const otherId = ref<number | null>(null)
const mode = ref<'layer' | 'crossfade'>('layer')
const reference = ref<'a' | 'b'>('a')
const crossfade = ref(4)
const matchTempo = ref(true)
const matchKey = ref(true)
const title = ref('')
const busy = ref(false)
const message = ref('')
const failed = ref(false)
const others = computed(() => tracks.value.filter((x) => x.id !== props.trackId))
onMounted(async () => { try { tracks.value = await listTracks() } catch { tracks.value = [] } })

async function run(): Promise<void> {
  if (otherId.value === null) { message.value = t('mashup.needTwo'); failed.value = true; return }
  busy.value = true; failed.value = false; message.value = t('mashup.working')
  const req: MashupRequest = { a: { track_id: props.trackId }, b: { track_id: otherId.value }, mode: mode.value, reference: reference.value,
    crossfade_s: crossfade.value, match_tempo: matchTempo.value, match_key: matchKey.value, ...(title.value.trim() ? { title: title.value.trim() } : {}) }
  const names: Record<number, string> = { [props.trackId]: props.trackTitle }
  for (const x of tracks.value) names[x.id] = x.title || `#${x.id}`
  try {
    const r = await createMashup(req, names)
    message.value = t('mashup.done', { title: r.title })
    emit('created', r.id)
  } catch (e) {
    failed.value = true
    message.value = t('mashup.failed', { error: e instanceof Error ? e.message : String(e) })
  } finally { busy.value = false }
}
</script>

<template>
  <Teleport to="body">
    <div class="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4" @keydown="onKeydown">
      <div ref="dialogEl" role="dialog" aria-modal="true" :aria-label="t('mashup.title')" tabindex="-1" data-testid="mashup-dialog"
        class="flex max-h-[90vh] w-full max-w-md flex-col gap-3 overflow-y-auto rounded-xl border border-border bg-bg p-4 text-sm shadow-2xl">
        <h2 class="text-base font-semibold">{{ t('mashup.title') }}</h2>
        <p class="text-xs text-text-dim">{{ t('mashup.note') }}</p>
        <p><span class="text-text-dim">{{ t('mashup.thisTrack') }}:</span> {{ trackTitle || `#${trackId}` }}</p>
        <label class="flex flex-col gap-1">{{ t('mashup.other') }}
          <select v-model="otherId" data-testid="mashup-other" class="rounded border border-border bg-panel px-2 py-1">
            <option :value="null">{{ t('mashup.pick') }}</option>
            <option v-for="x in others" :key="x.id" :value="x.id">{{ x.title || `#${x.id}` }}</option>
          </select>
        </label>
        <label class="flex flex-col gap-1">{{ t('mashup.mode') }}
          <select v-model="mode" data-testid="mashup-mode" class="rounded border border-border bg-panel px-2 py-1">
            <option value="layer">{{ t('mashup.modeLayer') }}</option>
            <option value="crossfade">{{ t('mashup.modeCrossfade') }}</option>
          </select>
        </label>
        <label class="flex flex-col gap-1">{{ t('mashup.reference') }}
          <select v-model="reference" class="rounded border border-border bg-panel px-2 py-1">
            <option value="a">{{ t('mashup.refA') }}</option>
            <option value="b">{{ t('mashup.refB') }}</option>
          </select>
        </label>
        <label v-if="mode === 'crossfade'" class="flex items-center justify-between gap-2">{{ t('mashup.crossfade') }}
          <input v-model.number="crossfade" type="range" min="0" max="8" step="0.5"> {{ crossfade }}
        </label>
        <label class="flex items-center gap-2"><input v-model="matchTempo" type="checkbox"> {{ t('mashup.matchTempo') }}</label>
        <label class="flex items-center gap-2"><input v-model="matchKey" type="checkbox"> {{ t('mashup.matchKey') }}</label>
        <label class="flex flex-col gap-1">{{ t('mashup.titleLabel') }}
          <input v-model="title" maxlength="200" class="rounded border border-border bg-panel px-2 py-1">
        </label>
        <p v-if="message" :class="failed ? 'text-status-failed' : 'text-text-dim'" role="status" data-testid="mashup-message">{{ message }}</p>
        <div class="flex justify-end gap-2">
          <button type="button" class="rounded-lg border border-border px-3 py-1.5 hover:bg-panel" @click="emit('close')">{{ t('mashup.cancel') }}</button>
          <button type="button" data-testid="mashup-run" class="rounded-lg bg-accent1-strong px-3 py-1.5 font-medium text-white disabled:opacity-50" :disabled="busy" @click="run">{{ t('mashup.make') }}</button>
        </div>
      </div>
    </div>
  </Teleport>
</template>
