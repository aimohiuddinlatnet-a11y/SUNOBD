<script setup lang="ts">
// Export: audio formats, stems, scored video, cue sheet CSV/JSON and timeline interchange (EDL/FCPXML/OTIO).
// Encoder availability is shown as the backend reported it; "unknown" is never presented as available.
import { computed, reactive } from 'vue'
import { useI18n } from 'vue-i18n'
import { downloadUrl } from '../../../api/videoScore'
import type { Capabilities, ExportFormat, ExportGateInfo, ExportRequest, Interchange } from '../../../api/videoScore'
import type { ExportState } from '../../../stores/videoScore'
import { BTN_PRIMARY, CARD, FIELD, FOCUS } from './studioUi'
import ExportGate from './ExportGate.vue'
import type { ExportConflict } from '../../../stores/videoScore'

const props = defineProps<{ capabilities: Capabilities | null; exportState: ExportState; busy: boolean; ready: boolean; hasTakes: boolean; conflict?: ExportConflict | null; fallbackIds?: string[]; hitTimes?: Record<string, number>; gate?: ExportGateInfo | null; freezeBad?: boolean }>()
const emit = defineEmits<{ (e: 'export', r: ExportRequest): void; (e: 'accept', ids: string[], author: string): void; (e: 'cancelGate'): void }>()
const { t } = useI18n()
const sel = reactive({ wav: true, mp3: false, flac: false, stems: false, video: false, csv: false, json: false, edl: false, fcpxml: false, otio: false })
const videoMode = reactive({ mode: 'copy_video_replace_audio' as 'copy_video_replace_audio' | 'reencode', mix: 'music_only' as 'music_only' | 'dialogue_plus_music' })
const enc = (f: ExportFormat) => { const v = props.capabilities?.encoders?.[f]; return v === true ? 'yes' : v === false ? 'no' : 'unknown' }
const found = computed(() => {
  const f = (props.capabilities?.raw as { ffmpeg?: { formats?: Record<string, { available?: boolean; encoder?: string }>; license?: string } } | undefined)?.ffmpeg
  const names = (['wav', 'flac', 'mp3'] as ExportFormat[]).filter((k) => props.capabilities?.encoders?.[k] === true).map((k) => `${k.toUpperCase()}${f?.formats?.[k]?.encoder ? ` (${f.formats[k].encoder})` : ''}`)
  return { names, license: f?.license ?? '' }
})
const any = computed(() => Object.values(sel).some(Boolean))
function go() {
  const formats = (['wav', 'mp3', 'flac'] as ExportFormat[]).filter((f) => sel[f] && enc(f) !== 'no')
  const interchange = (['csv', 'json', 'edl', 'fcpxml', 'otio'] as Interchange[]).filter((f) => sel[f])
  emit('export', { formats, stems: sel.stems, video: sel.video ? { ...videoMode } : null, interchange })
}
const NLE = ['edl', 'fcpxml', 'otio'] as const
const box = `h-4 w-4 shrink-0 ${FOCUS}`
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio.export.title')">
    <h3 class="text-sm font-semibold">{{ t('scoreStudio.export.title') }}</h3>
    <p v-if="!ready" class="text-sm text-text-dim">{{ t('scoreStudio.export.needProject') }}</p>
    <p v-else-if="!hasTakes" class="text-sm text-text-dim">{{ t('scoreStudio.export.needTakes') }}</p>
    <fieldset class="space-y-1.5"><legend class="text-xs font-medium text-text-dim">{{ t('scoreStudio.export.audio') }}</legend>
      <div class="flex flex-wrap gap-x-5 gap-y-1.5">
        <label v-for="f in (['wav', 'mp3', 'flac'] as const)" :key="f" class="flex items-center gap-2 text-sm" :class="enc(f) === 'no' && 'opacity-60'">
          <input v-model="sel[f]" type="checkbox" :class="box" :disabled="enc(f) === 'no'" />{{ f.toUpperCase() }}
          <span v-if="enc(f) === 'no'" class="text-xs text-status-failed">{{ t('scoreStudio.export.encoderMissing') }}</span>
          <span v-else-if="enc(f) === 'unknown'" class="text-xs text-text-dim">{{ t('scoreStudio.export.encoderUnknown') }}</span>
        </label>
        <label class="flex items-center gap-2 text-sm"><input v-model="sel.stems" type="checkbox" :class="box" />{{ t('scoreStudio.export.stems') }}</label>
      </div>
    </fieldset>
    <p v-if="capabilities" class="text-xs text-text-dim" data-testid="export-encoders">{{ found.names.length ? t('scoreStudio2.export.encoders', { list: found.names.join(', '), license: found.license ? found.license.toUpperCase() : '?' }) : t('scoreStudio2.export.encodersNone') }}</p>
    <p v-if="enc('mp3') === 'no'" class="text-xs text-status-failed" role="status" data-testid="export-mp3-off">{{ t('scoreStudio2.export.mp3Off') }}</p>
    <fieldset class="space-y-1.5"><legend class="text-xs font-medium text-text-dim">{{ t('scoreStudio.export.video') }}</legend>
      <label class="flex items-center gap-2 text-sm"><input v-model="sel.video" type="checkbox" :class="box" />{{ t('scoreStudio.export.scored') }}</label>
      <div v-if="sel.video" class="grid gap-2 ps-6 sm:grid-cols-2">
        <label class="text-xs text-text-dim">{{ t('scoreStudio.export.vidMode') }}<select v-model="videoMode.mode" :class="FIELD"><option value="copy_video_replace_audio">{{ t('scoreStudio.export.copy') }}</option><option value="reencode">{{ t('scoreStudio.export.reencode') }}</option></select></label>
        <label class="text-xs text-text-dim">{{ t('scoreStudio.export.mix') }}<select v-model="videoMode.mix" :class="FIELD"><option value="music_only">{{ t('scoreStudio.export.musicOnly') }}</option><option value="dialogue_plus_music">{{ t('scoreStudio.export.dialogue') }}</option></select></label>
      </div>
    </fieldset>
    <fieldset class="space-y-1.5"><legend class="text-xs font-medium text-text-dim">{{ t('scoreStudio.export.sheet') }}</legend>
      <div class="flex flex-wrap gap-x-5 gap-y-1.5">
        <label class="flex items-center gap-2 text-sm"><input v-model="sel.csv" type="checkbox" :class="box" />CSV</label>
        <label class="flex items-center gap-2 text-sm"><input v-model="sel.json" type="checkbox" :class="box" />JSON</label>
        <label v-for="f in NLE" :key="f" class="flex items-center gap-2 text-sm"><input v-model="sel[f]" type="checkbox" :class="box" />{{ f === 'fcpxml' ? 'FCPXML' : f.toUpperCase() }}
          <span class="rounded border border-border px-1.5 text-xs text-text-dim">{{ t('scoreStudio.export.unverified') }}</span></label>
      </div>
      <p class="text-xs text-text-dim">{{ t('scoreStudio.export.unverifiedNote') }}</p>
    </fieldset>
    <div class="flex flex-wrap items-center gap-3">
      <button type="button" :class="BTN_PRIMARY" :disabled="busy || !ready || !any || exportState.status === 'running'" @click="go">{{ t('scoreStudio.export.run') }}</button>
      <span v-if="exportState.status === 'running'" role="status" class="text-sm text-text-dim">{{ t('scoreStudio.export.running') }}</span>
      <span v-else-if="exportState.status === 'failed'" role="alert" class="text-sm text-status-failed">{{ t('scoreStudio.export.failed') }}</span>
    </div>
    <p v-if="freezeBad" class="rounded border border-status-failed px-2 py-1.5 text-xs font-medium text-status-failed" role="alert" data-testid="freeze-blocked">{{ t('scoreStudio.export.freezeBlocked') }}</p>
    <p v-else-if="gate?.blocked && !conflict" class="text-xs text-status-queued" role="status">{{ t('scoreStudio.export.gateWarn', { n: gate.unresolved_mandatory.length }) }}</p>
    <p v-else-if="gate && gate.applied === false" class="text-xs text-text-dim">{{ t('scoreStudio.export.gateNotApplied') }}</p>
    <ExportGate v-if="conflict" :ids="conflict.hitIds ?? fallbackIds ?? []" :named="conflict.hitIds !== null" :times="hitTimes ?? {}" :busy="busy" :items="conflict.items" :arrangement-id="conflict.arrangementId" @accept="(ids, author) => emit('accept', ids, author)" @cancel="emit('cancelGate')" />
    <ul v-if="exportState.status === 'done'" class="space-y-1 text-sm" aria-live="polite">
      <li v-if="!exportState.artifactIds.length" class="text-text-dim">{{ t('scoreStudio.export.noFiles') }}</li>
      <li v-for="(id, i) in exportState.artifactIds" :key="id"><a :href="downloadUrl(id)" download class="text-accent1-text underline-offset-2 hover:underline" :class="FOCUS">{{ t('scoreStudio.export.file', { n: i + 1 }) }}</a></li>
    </ul>
  </section>
</template>
