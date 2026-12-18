<script setup lang="ts">
// Minimal panel for reference-based style profiles (REF-005/007/009). A profile keeps abstract traits only (tempo, key,
// tone words, density, structure), never the audio. The recording UI (REF-002) is separate: it uploads to
// POST /api/style/recordings and hands the recording id to "from-recording" (the section "Hum or record a reference").
import { onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { apiFetch, apiJson } from '../../api/http'
import { trustHeaders } from '../../api/l23Trust'
import { VoiceRecorder, micSupported } from '../../utils/voiceRecorder'

export interface StyleTraits { bpm: number | null; key: string | null; descriptors: string[]; density: string | null; brightness: string | null; structure: string | null }
export interface StyleProfileRow { id: string; name: string; kind: string; revision: number; traits: StyleTraits; reference_audio_allowed: boolean }
export interface StyleConditioning { caption: string; bpm: number | null; keyscale: string; frozen_profiles: { profile_id: string; revision: number; weight: number }[]; warnings: string[]; reference_audio: { allowed: boolean; source_sha256: string | null } }

const emit = defineEmits<{ apply: [conditioning: StyleConditioning] }>()
const BASES: { value: string; label: string; needsDoc: boolean }[] = [
  { value: 'own_recording', label: 'My own recording', needsDoc: false },
  { value: 'licensed', label: 'Licensed to me', needsDoc: true },
  { value: 'written_permission', label: 'Written permission', needsDoc: true },
  { value: 'cc_license', label: 'Creative Commons licence', needsDoc: true },
  { value: 'public_domain', label: 'Public domain', needsDoc: false },
]
const items = ref<StyleProfileRow[]>([])
const picked = reactive<Record<string, number>>({})
const busy = ref(false)
const error = ref('')
const result = ref<StyleConditioning | null>(null)
const caption = ref('')
const file = ref<File | null>(null)
// ---- REF-002: hum or record with the microphone; the take (a mono WAV) goes to /api/style/recordings ----
export interface StyleRecordingRow { id: string; source: string; duration_sec: number; created_at: string }
const recordings = ref<StyleRecordingRow[]>([])
const chosenRecording = ref('')
const recState = ref<'idle' | 'recording' | 'saving'>('idle')
const recSeconds = ref(0)
const canRecord = micSupported()
let recorder: VoiceRecorder | null = null
let recTimer: ReturnType<typeof setInterval> | null = null
const MAX_REC_SECONDS = 120
function stopTimer() { if (recTimer) { clearInterval(recTimer); recTimer = null } }
async function refreshRecordings() {
  const r = await run(() => apiFetch<{ items: StyleRecordingRow[] }>('/api/style/recordings'))
  if (r) recordings.value = r.items
}
async function startRecording() {
  error.value = ''
  recorder = new VoiceRecorder()
  try {
    await recorder.start()
  } catch (e) {
    recorder = null
    error.value = e instanceof DOMException && e.name === 'NotAllowedError' ? 'The microphone was not allowed. Allow it in the browser to record.' : `Could not open the microphone: ${e instanceof Error ? e.message : String(e)}`
    return
  }
  recSeconds.value = 0
  recState.value = 'recording'
  recTimer = setInterval(() => { recSeconds.value += 1; if (recSeconds.value >= MAX_REC_SECONDS) void stopRecording() }, 1000)
}
async function stopRecording() {
  if (!recorder || recState.value !== 'recording') return
  stopTimer()
  recState.value = 'saving'
  const r = recorder
  recorder = null
  try {
    const take = await r.stop()
    const fd = new FormData()
    fd.append('audio', take.wav, 'hum.wav')
    fd.append('source', 'mic')
    const saved = await run(() => apiFetch<{ recording: StyleRecordingRow }>('/api/style/recordings', { method: 'POST', body: fd }))
    if (saved) { chosenRecording.value = saved.recording.id; await refreshRecordings() }
  } catch (e) {
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    recState.value = 'idle'
  }
}
function discardRecording() { stopTimer(); recorder?.cancel(); recorder = null; recState.value = 'idle' }
async function removeRecording(id: string) {
  if (await run(() => apiFetch(`/api/style/recordings/${id}`, { method: 'DELETE' }))) { if (chosenRecording.value === id) chosenRecording.value = ''; await refreshRecordings() }
}
async function createFromRecording() {
  if (!chosenRecording.value || !(form.name.trim() && form.holder.trim() && form.confirmed && (!needsDoc() || form.doc.trim()))) return
  const att = { rights_holder: form.holder.trim(), basis: form.basis, document_ref: form.doc.trim() || null, confirmed: form.confirmed }
  const r = await run(async () => apiFetch('/api/style/profiles/from-recording', { method: 'POST', headers: { 'Content-Type': 'application/json', ...(await trustHeaders()) }, body: JSON.stringify({ recording_id: chosenRecording.value, name: form.name.trim(), attestation: att, start_sec: trim.start === '' ? null : Number(trim.start), end_sec: trim.end === '' ? null : Number(trim.end) }) }))
  if (r) { form.name = ''; form.confirmed = false; await refreshProfiles() }
}
const trim = reactive({ start: '' as string, end: '' as string })  // REF-002: optional trim of the chosen take, in seconds
const form = reactive({ name: '', holder: '', basis: 'own_recording', doc: '', confirmed: false })

const needsDoc = () => BASES.find((b) => b.value === form.basis)?.needsDoc ?? false
const canCreate = () => !!file.value && form.name.trim() !== '' && form.holder.trim() !== '' && form.confirmed && (!needsDoc() || form.doc.trim() !== '')

async function run<T>(fn: () => Promise<T>): Promise<T | undefined> {
  busy.value = true
  error.value = ''
  try { return await fn() } catch (e) { error.value = e instanceof Error ? e.message : String(e) } finally { busy.value = false }
}
async function refreshProfiles() {
  const r = await run(() => apiFetch<{ items: StyleProfileRow[] }>('/api/style/profiles'))
  if (r) items.value = r.items
}
async function refresh() {
  await refreshProfiles()
  await refreshRecordings()
}
async function create() {
  if (!canCreate() || !file.value) return
  const fd = new FormData()
  fd.append('audio', file.value)
  fd.append('name', form.name.trim())
  fd.append('attestation', JSON.stringify({ rights_holder: form.holder.trim(), basis: form.basis, document_ref: form.doc.trim() || null, confirmed: form.confirmed }))
  const r = await run(async () => apiFetch('/api/style/profiles/from-reference', { method: 'POST', body: fd, headers: await trustHeaders() }))
  if (r) { file.value = null; form.name = ''; form.confirmed = false; await refreshProfiles() }
}
async function remove(id: string) {
  if (await run(() => apiFetch(`/api/style/profiles/${id}`, { method: 'DELETE' }))) { delete picked[id]; await refreshProfiles() }
}
function toggle(id: string, on: boolean) { if (on) picked[id] = 1; else delete picked[id] }
async function build() {
  const chosen = Object.entries(picked).map(([id, weight]) => ({ id, weight }))
  if (!chosen.length) return
  const r = await run(() => apiJson<{ conditioning: StyleConditioning }>('/api/style/conditioning', { profiles: chosen, caption: caption.value }))
  if (r) { result.value = r.conditioning; emit('apply', r.conditioning) }
}
const pct = (id: string) => { const t = Object.values(picked).reduce((a, b) => a + b, 0); return t > 0 ? Math.round((picked[id] / t) * 100) : 0 }
const onProfilesChanged = () => { void refreshProfiles() }  // the reference studio below creates / edits profiles too
onMounted(() => { void refresh(); window.addEventListener('l23:style-profiles', onProfilesChanged) })
onBeforeUnmount(() => { window.removeEventListener('l23:style-profiles', onProfilesChanged); discardRecording() })
</script>

<template>
  <section class="rounded-lg border border-border bg-panel-2 p-4 text-sm" aria-labelledby="style-panel-title">
    <h3 id="style-panel-title" class="mb-1 font-semibold">Style profiles</h3>
    <p class="mb-3 text-xs opacity-70">A profile keeps only broad traits (tempo, key, tone, density, structure). It never stores the audio and never copies a person's voice.</p>
    <p v-if="error" role="alert" class="mb-2 rounded border border-red-500/50 p-2 text-red-400">{{ error }}</p>

    <ul class="mb-3 space-y-2" aria-label="Saved style profiles">
      <li v-if="!items.length" class="opacity-70">No style profiles yet.</li>
      <li v-for="p in items" :key="p.id" class="flex flex-wrap items-center gap-2">
        <input :id="`sp-${p.id}`" type="checkbox" :checked="p.id in picked" @change="toggle(p.id, ($event.target as HTMLInputElement).checked)" />
        <label :for="`sp-${p.id}`" class="font-medium">{{ p.name }}</label>
        <span class="opacity-70">{{ p.traits.bpm ?? '?' }} BPM, {{ p.traits.key ?? 'key unknown' }}, rev {{ p.revision }}</span>
        <template v-if="p.id in picked">
          <label class="sr-only" :for="`spw-${p.id}`">Weight for {{ p.name }}</label>
          <input :id="`spw-${p.id}`" v-model.number="picked[p.id]" type="number" min="0" step="0.5" class="w-16 rounded border border-border bg-panel px-1" />
          <span>{{ pct(p.id) }}%</span>
        </template>
        <button type="button" class="ml-auto rounded border border-border px-2 py-0.5" :disabled="busy" @click="remove(p.id)">Delete</button>
      </li>
    </ul>

    <div class="mb-4 flex flex-wrap items-center gap-2">
      <label class="sr-only" for="sp-caption">Extra description</label>
      <input id="sp-caption" v-model="caption" type="text" placeholder="Extra description (optional)" class="min-w-48 flex-1 rounded border border-border bg-panel px-2 py-1" />
      <button type="button" class="accent-gradient rounded px-3 py-1 text-white disabled:opacity-40" :disabled="busy || !Object.keys(picked).length" @click="build">Apply to prompt</button>
    </div>
    <div v-if="result" class="mb-4 rounded border border-border p-2" aria-live="polite">
      <div><strong>Prompt:</strong> {{ result.caption }}</div>
      <div>{{ result.bpm ?? 'no tempo' }} BPM, {{ result.keyscale || 'no key' }}</div>
      <div v-for="w in result.warnings" :key="w" class="opacity-70">{{ w }}</div>
    </div>

    <fieldset class="space-y-2 border-t border-border pt-3">
      <legend class="font-medium">New profile from a reference track</legend>
      <label class="block">Audio file (WAV, MP3 or FLAC)
        <input type="file" accept=".wav,.mp3,.flac,audio/*" class="block" @change="file = ($event.target as HTMLInputElement).files?.[0] ?? null" />
      </label>
      <div class="rounded border border-border p-2" data-testid="style-recorder">
        <div class="font-medium">Or hum or record a reference (at least a few seconds)</div>
        <p class="mb-2 text-xs opacity-70">The take is analysed on this computer; only the broad traits are kept in the profile. The microphone starts only when you press Record.</p>
        <p v-if="!canRecord" class="text-xs opacity-70">This window cannot record from a microphone. Use an audio file instead.</p>
        <div v-else class="flex flex-wrap items-center gap-2">
          <button v-if="recState !== 'recording'" type="button" class="rounded border border-border px-3 py-1 disabled:opacity-40" :disabled="busy || recState === 'saving'" @click="startRecording">Record</button>
          <template v-else>
            <button type="button" class="rounded border border-border px-3 py-1" @click="stopRecording">Stop and save</button>
            <button type="button" class="rounded border border-border px-3 py-1" @click="discardRecording">Discard</button>
            <span role="status" aria-live="polite">Recording {{ recSeconds }} s</span>
          </template>
          <span v-if="recState === 'saving'" role="status">Saving...</span>
        </div>
        <ul v-if="recordings.length" class="mt-2 space-y-1" aria-label="Saved recordings">
          <li v-for="r in recordings" :key="r.id" class="flex items-center gap-2">
            <input :id="`rec-${r.id}`" v-model="chosenRecording" type="radio" name="style-recording" :value="r.id" />
            <label :for="`rec-${r.id}`">{{ r.source === 'mic' ? 'Microphone' : 'Upload' }}, {{ r.duration_sec }} s</label>
            <button type="button" class="ml-auto rounded border border-border px-2 py-0.5" :disabled="busy" @click="removeRecording(r.id)">Delete</button>
          </li>
        </ul>
        <div v-if="chosenRecording" class="mt-2 space-y-1" data-testid="style-audition">
          <audio :key="chosenRecording" controls preload="metadata" :src="`/api/style/recordings/${chosenRecording}/audio`" aria-label="Listen to the chosen recording" class="w-full" />
          <div class="flex flex-wrap items-center gap-2 text-xs">
            <label>Use from (s) <input v-model="trim.start" type="number" min="0" step="0.5" class="w-20 rounded border border-border bg-panel px-1" aria-label="Trim start seconds" /></label>
            <label>to (s) <input v-model="trim.end" type="number" min="0" step="0.5" class="w-20 rounded border border-border bg-panel px-1" aria-label="Trim end seconds" /></label>
            <span class="opacity-70">Leave empty to use the whole take.</span>
          </div>
        </div>
      </div>
      <label class="block">Profile name (not an artist's name)
        <input v-model="form.name" type="text" maxlength="120" class="block w-full rounded border border-border bg-panel px-2 py-1" />
      </label>
      <label class="block">Rights holder
        <input v-model="form.holder" type="text" maxlength="200" class="block w-full rounded border border-border bg-panel px-2 py-1" />
      </label>
      <label class="block">Why you may use it
        <select v-model="form.basis" class="block rounded border border-border bg-panel px-2 py-1">
          <option v-for="b in BASES" :key="b.value" :value="b.value">{{ b.label }}</option>
        </select>
      </label>
      <label v-if="needsDoc()" class="block">Licence or permission reference
        <input v-model="form.doc" type="text" maxlength="300" class="block w-full rounded border border-border bg-panel px-2 py-1" />
      </label>
      <label class="flex items-start gap-2"><input v-model="form.confirmed" type="checkbox" class="mt-1" />
        <span>I confirm I have the rights to analyse this recording. Only the analysis is kept on this computer.</span></label>
      <button type="button" class="rounded border border-border px-3 py-1 disabled:opacity-40" :disabled="busy || !canCreate()" @click="create">Analyse and save profile</button>
      <button type="button" class="ml-2 rounded border border-border px-3 py-1 disabled:opacity-40" :disabled="busy || !chosenRecording || !form.name.trim() || !form.holder.trim() || !form.confirmed || (needsDoc() && !form.doc.trim())" @click="createFromRecording">Save profile from the chosen recording</button>
    </fieldset>
  </section>
</template>
