<script setup lang="ts">
// Reference studio (REF-004/005/006/007/008/011): analyse a library track (tempo/key with confidence + estimated tags),
// save tracks as editable style profiles (a playlist becomes a blend in the panel above), turn a named-artist request into
// approved broad traits, edit and revise saved profiles, and review how close a take is to reference / library audio.
// Everything is computed locally on the CPU. Uploaded tracks go through the same rights dialog as stems and export.
import { onMounted, reactive, ref } from 'vue'
import { apiFetch, apiJson } from '../../api/http'
import { withTrackRights } from '../../composables/useSourceRights'

interface TrackRow { id: number; title: string; model?: string }
interface Traits { bpm: number | null; key: string | null; descriptors: string[]; density: string | null }
interface ProfileRow { id: string; name: string; revision: number; traits: Traits }
interface RefAnalysis {
  analysis: { duration_sec: number; tempo: { bpm: number; confidence: number }; key: { tonic: string | null; mode: string | null; confidence: number } }
  traits: Traits
  tags: { instruments: string[]; mood: string[]; note: string }
}
interface SimResult { track_id: number; title: string; score: number; chroma: number; rhythm: number; transpose_semitones: number; offset_sec: number; overlap_sec: number; tempo_ratio?: number; flagged: boolean }
interface Review { id: string; candidate_track_id: number; threshold: number; top_score: number; flagged: boolean; results: SimResult[]; skipped: { track_id: number; reason: string }[]; decision: string; decision_note: string }
interface Proposal { name_removed: string; known: boolean; traits: Partial<Traits>; note: string }

const tracks = ref<TrackRow[]>([])
const profiles = ref<ProfileRow[]>([])
const error = ref('')
const busy = ref(false)
const pct = (v: number) => `${Math.round(v * 100)}%`

async function run<T>(fn: () => Promise<T>): Promise<T | undefined> {
  busy.value = true
  error.value = ''
  try { return await fn() } catch (e) { error.value = e instanceof Error ? e.message : String(e) } finally { busy.value = false }
}
async function refresh() {
  const t = await run(() => apiFetch<{ data: TrackRow[] }>('/api/tracks'))
  if (t) tracks.value = t.data
  const p = await run(() => apiFetch<{ items: ProfileRow[] }>('/api/style/profiles'))
  if (p) profiles.value = p.items
  window.dispatchEvent(new Event('l23:style-profiles'))
}

// ---- REF-006 analysis ----
const anTrack = ref<number | null>(null)
const an = ref<RefAnalysis | null>(null)
async function analyse() {
  if (anTrack.value == null) return
  const id = anTrack.value
  const r = await run(() => withTrackRights(id, 'reference_analysis', `#${id}`, () => apiFetch<RefAnalysis>(`/api/style/tracks/${id}/analysis`)))
  if (r) an.value = r
}
// ---- REF-005 playlist -> profiles ----
const playlist = reactive<Record<number, boolean>>({})
const playlistMsg = ref('')
async function saveAsProfiles() {
  const ids = Object.keys(playlist).filter((k) => playlist[Number(k)]).map(Number)
  let made = 0
  for (const id of ids) {
    const row = tracks.value.find((t) => t.id === id)
    const r = await run(() => withTrackRights(id, 'style_profile', `#${id}`, () => apiJson('/api/style/profiles/from-track', { track_id: id, name: `Track ${id} ${row?.title ?? ''}`.trim().slice(0, 100) })))
    if (r) made += 1
  }
  playlistMsg.value = `${made} of ${ids.length} tracks saved as editable style profiles. Pick them in "Style profiles" above to blend with weights.`
  await refresh()
}
// ---- REF-007 profile traits editing ----
const editing = ref<string | null>(null)
const edit = reactive({ bpm: '' as string, key: '', descriptors: '' })
function startEdit(p: ProfileRow) {
  editing.value = p.id
  edit.bpm = p.traits.bpm == null ? '' : String(p.traits.bpm)
  edit.key = p.traits.key ?? ''
  edit.descriptors = p.traits.descriptors.join(', ')
}
async function saveEdit() {
  if (!editing.value) return
  const traits = { bpm: edit.bpm === '' ? null : Number(edit.bpm), key: edit.key.trim() || null, descriptors: edit.descriptors.split(',').map((s) => s.trim()).filter(Boolean) }
  const r = await run(() => apiJson(`/api/style/profiles/${editing.value}`, { traits, note: 'edited in the reference studio' }, 'PATCH'))
  if (r) { editing.value = null; await refresh() }
}
// ---- REF-008 named artist shortcut ----
const artistText = ref('')
const proposal = ref<{ cleaned_text: string; message: string; voice_clone_request: boolean; proposals: Proposal[] } | null>(null)
const artistEdit = reactive({ name: '', descriptors: '', bpm: '' })
const artistMsg = ref('')
async function proposeArtist() {
  artistMsg.value = ''
  const r = await run(() => apiJson<NonNullable<typeof proposal.value>>('/api/style/artist-descriptor', { text: artistText.value }))
  if (!r) return
  proposal.value = r
  const first = r.proposals[0]
  artistEdit.name = ''
  artistEdit.descriptors = (first?.traits.descriptors ?? []).join(', ')
  artistEdit.bpm = first?.traits.bpm == null ? '' : String(first.traits.bpm)
}
async function approveArtist() {
  const traits = { bpm: artistEdit.bpm === '' ? null : Number(artistEdit.bpm), descriptors: artistEdit.descriptors.split(',').map((s) => s.trim()).filter(Boolean), density: proposal.value?.proposals[0]?.traits.density ?? null }
  const r = await run(() => apiJson('/api/style/artist-descriptor/approve', { name: artistEdit.name, traits, approved: true }))
  if (r) { artistMsg.value = 'Approved: saved as a trait profile (no voice or identity is copied).'; proposal.value = null; artistText.value = ''; await refresh() }
}
// ---- REF-011 originality review ----
const candidate = ref<number | null>(null)
const against = reactive<Record<number, boolean>>({})
const scanLibrary = ref(false)
const threshold = ref(0.6)
const review = ref<Review | null>(null)
const note = ref('')
async function loadThreshold() {
  const r = await run(() => apiFetch<{ threshold: number }>('/api/style/originality/config'))
  if (r) threshold.value = r.threshold
}
async function saveThreshold() {
  await run(() => apiJson('/api/style/originality/config', { threshold: Number(threshold.value) }, 'PUT'))
}
async function check() {
  if (candidate.value == null) return
  const cid = candidate.value
  const ids = Object.keys(against).filter((k) => against[Number(k)]).map(Number)
  const r = await run(async () => {
    for (const id of ids) await withTrackRights(id, 'originality_review', `#${id}`, () => apiFetch(`/api/style/tracks/${id}/gate`))
    return withTrackRights(cid, 'originality_review', `#${cid}`, () => apiJson<{ review: Review }>('/api/style/originality/check', { track_id: cid, against_track_ids: ids, library: scanLibrary.value, threshold: Number(threshold.value) }))
  })
  if (r) { review.value = r.review; note.value = '' }
}
async function decide(decision: 'accept' | 'regenerate') {
  if (!review.value) return
  const r = await run(() => apiJson<{ review: Review }>(`/api/style/originality/reviews/${review.value!.id}/decision`, { decision, note: note.value }))
  if (r) review.value = r.review
}
const title = (id: number) => tracks.value.find((t) => t.id === id)?.title || `#${id}`
onMounted(async () => { await refresh(); await loadThreshold() })
</script>

<template>
  <section class="mt-4 rounded-lg border border-border bg-panel-2 p-4 text-sm" aria-labelledby="refstudio-title" data-testid="reference-studio">
    <h3 id="refstudio-title" class="mb-1 font-semibold">Reference studio</h3>
    <p class="mb-3 text-xs opacity-70">Analyse a track, save tracks as style profiles, describe a sound without naming a person, and check a take for similarity. All on this computer.</p>
    <p v-if="error" role="alert" class="mb-2 rounded border border-red-500/50 p-2 text-red-400">{{ error }}</p>

    <fieldset class="mb-4 space-y-2 border-t border-border pt-3" data-testid="rs-analysis">
      <legend class="font-medium">Reference analysis</legend>
      <div class="flex flex-wrap items-center gap-2">
        <label class="sr-only" for="rs-an-track">Track to analyse</label>
        <select id="rs-an-track" v-model="anTrack" class="rounded border border-border bg-panel px-2 py-1">
          <option :value="null">Choose a track</option>
          <option v-for="t in tracks" :key="t.id" :value="t.id">{{ t.title || `#${t.id}` }}</option>
        </select>
        <button type="button" class="rounded border border-border px-3 py-1 disabled:opacity-40" :disabled="busy || anTrack == null" @click="analyse">Analyse</button>
      </div>
      <div v-if="an" class="rounded border border-border p-2" aria-live="polite" data-testid="rs-analysis-result">
        <div><strong>Tempo:</strong> {{ an.analysis.tempo.bpm }} BPM, confidence {{ pct(an.analysis.tempo.confidence) }}</div>
        <div><strong>Key:</strong> {{ an.analysis.key.tonic ?? '?' }} {{ an.analysis.key.mode ?? '' }}, confidence {{ pct(an.analysis.key.confidence) }}</div>
        <div><strong>Instruments (estimated):</strong> {{ an.tags.instruments.join(', ') }}</div>
        <div><strong>Mood (estimated):</strong> {{ an.tags.mood.join(', ') }}</div>
        <div class="text-xs opacity-70">{{ an.tags.note }}</div>
      </div>
    </fieldset>

    <fieldset class="mb-4 space-y-2 border-t border-border pt-3" data-testid="rs-playlist">
      <legend class="font-medium">Inspire from several tracks</legend>
      <ul class="max-h-32 space-y-1 overflow-y-auto" aria-label="Library tracks">
        <li v-for="t in tracks" :key="t.id" class="flex items-center gap-2">
          <input :id="`rs-pl-${t.id}`" v-model="playlist[t.id]" type="checkbox" /><label :for="`rs-pl-${t.id}`">{{ t.title || `#${t.id}` }}</label>
        </li>
        <li v-if="!tracks.length" class="opacity-70">No tracks yet.</li>
      </ul>
      <button type="button" class="rounded border border-border px-3 py-1 disabled:opacity-40" :disabled="busy || !Object.values(playlist).some(Boolean)" @click="saveAsProfiles">Save selected tracks as style profiles</button>
      <p v-if="playlistMsg" role="status" class="text-xs">{{ playlistMsg }}</p>
    </fieldset>

    <fieldset class="mb-4 space-y-2 border-t border-border pt-3" data-testid="rs-edit">
      <legend class="font-medium">Edit a saved profile</legend>
      <ul class="space-y-1" aria-label="Editable profiles">
        <li v-for="p in profiles" :key="p.id" class="flex flex-wrap items-center gap-2">
          <span class="font-medium">{{ p.name }}</span><span class="opacity-70">rev {{ p.revision }}, {{ p.traits.bpm ?? '?' }} BPM, {{ p.traits.key ?? 'no key' }}</span>
          <button type="button" class="ml-auto rounded border border-border px-2 py-0.5" :aria-label="`Edit ${p.name}`" @click="startEdit(p)">Edit</button>
        </li>
        <li v-if="!profiles.length" class="opacity-70">No profiles yet.</li>
      </ul>
      <div v-if="editing" class="space-y-2 rounded border border-border p-2">
        <label class="block">Tempo (BPM)<input v-model="edit.bpm" type="number" min="30" max="300" class="block w-24 rounded border border-border bg-panel px-2 py-1" /></label>
        <label class="block">Key<input v-model="edit.key" type="text" maxlength="20" class="block w-40 rounded border border-border bg-panel px-2 py-1" /></label>
        <label class="block">Descriptors (comma separated)<input v-model="edit.descriptors" type="text" class="block w-full rounded border border-border bg-panel px-2 py-1" /></label>
        <button type="button" class="rounded border border-border px-3 py-1" :disabled="busy" @click="saveEdit">Save as new revision</button>
        <button type="button" class="ml-2 rounded border border-border px-3 py-1" @click="editing = null">Cancel</button>
      </div>
    </fieldset>

    <fieldset class="mb-4 space-y-2 border-t border-border pt-3" data-testid="rs-artist">
      <legend class="font-medium">Describe a sound (artist names become traits)</legend>
      <label class="block">Your description<input v-model="artistText" type="text" maxlength="300" placeholder="for example: a song in the style of Daft Punk" class="block w-full rounded border border-border bg-panel px-2 py-1" /></label>
      <button type="button" class="rounded border border-border px-3 py-1 disabled:opacity-40" :disabled="busy || !artistText.trim()" @click="proposeArtist">Show trait rewrite</button>
      <div v-if="proposal" class="space-y-2 rounded border border-border p-2" aria-live="polite" data-testid="rs-artist-proposal">
        <p>{{ proposal.message }}</p>
        <p v-if="proposal.voice_clone_request" class="text-amber-400">Copying a person's voice is not available. Only the broad musical traits below are used.</p>
        <p v-if="proposal.proposals[0]?.note" class="text-xs opacity-70">{{ proposal.proposals[0].note }}</p>
        <p class="text-xs">Text without the name: <em>{{ proposal.cleaned_text || '(empty)' }}</em></p>
        <label class="block">Traits (editable)<input v-model="artistEdit.descriptors" type="text" class="block w-full rounded border border-border bg-panel px-2 py-1" /></label>
        <label class="block">Tempo (BPM)<input v-model="artistEdit.bpm" type="number" min="30" max="300" class="block w-24 rounded border border-border bg-panel px-2 py-1" /></label>
        <label class="block">Profile name (not a person's name)<input v-model="artistEdit.name" type="text" maxlength="120" class="block w-full rounded border border-border bg-panel px-2 py-1" /></label>
        <button type="button" class="accent-gradient rounded px-3 py-1 text-white disabled:opacity-40" :disabled="busy || !artistEdit.name.trim()" @click="approveArtist">Approve these traits</button>
      </div>
      <p v-if="artistMsg" role="status" class="text-xs">{{ artistMsg }}</p>
    </fieldset>

    <fieldset class="space-y-2 border-t border-border pt-3" data-testid="rs-originality">
      <legend class="font-medium">Originality review</legend>
      <label class="block">Take to check
        <select v-model="candidate" class="block rounded border border-border bg-panel px-2 py-1"><option :value="null">Choose a track</option><option v-for="t in tracks" :key="t.id" :value="t.id">{{ t.title || `#${t.id}` }}</option></select>
      </label>
      <div class="text-xs opacity-70">Compare with (reference tracks):</div>
      <ul class="max-h-28 space-y-1 overflow-y-auto" aria-label="Reference tracks to compare with">
        <li v-for="t in tracks" :key="t.id" class="flex items-center gap-2"><input :id="`rs-ag-${t.id}`" v-model="against[t.id]" type="checkbox" /><label :for="`rs-ag-${t.id}`">{{ t.title || `#${t.id}` }}</label></li>
      </ul>
      <label class="flex items-center gap-2"><input v-model="scanLibrary" type="checkbox" /> Also scan my whole library</label>
      <label class="flex items-center gap-2">Flag at or above
        <input v-model.number="threshold" type="number" min="0.05" max="0.99" step="0.05" class="w-20 rounded border border-border bg-panel px-2 py-1" @change="saveThreshold" />
      </label>
      <button type="button" class="rounded border border-border px-3 py-1 disabled:opacity-40" :disabled="busy || candidate == null || (!scanLibrary && !Object.values(against).some(Boolean))" @click="check">Check similarity</button>
      <div v-if="review" class="space-y-2 rounded border border-border p-2" aria-live="polite" data-testid="rs-review">
        <div :class="review.flagged ? 'text-amber-400' : 'text-emerald-400'" data-testid="rs-review-verdict">
          {{ review.flagged ? `Too close: highest similarity ${pct(review.top_score)} (limit ${pct(review.threshold)})` : `Looks original: highest similarity ${pct(review.top_score)} (limit ${pct(review.threshold)})` }}
        </div>
        <table class="w-full text-left text-xs"><thead><tr><th>Compared with</th><th>Score</th><th>Melody/harmony</th><th>Rhythm</th><th>Shift</th></tr></thead>
          <tbody><tr v-for="r in review.results.slice(0, 8)" :key="r.track_id" :class="r.flagged ? 'text-amber-400' : ''">
            <td>{{ title(r.track_id) }}</td><td>{{ pct(r.score) }}</td><td>{{ pct(r.chroma) }}</td><td>{{ pct(r.rhythm) }}</td><td>{{ r.transpose_semitones }} st, {{ r.offset_sec }} s</td></tr></tbody></table>
        <p v-if="review.skipped.length" class="text-xs opacity-70">{{ review.skipped.length }} tracks were skipped (no permission or unreadable).</p>
        <label class="block">Note (optional)<input v-model="note" type="text" maxlength="500" class="block w-full rounded border border-border bg-panel px-2 py-1" /></label>
        <div class="flex gap-2">
          <button type="button" class="rounded border border-border px-3 py-1" :disabled="busy" @click="decide('accept')">Accept this take</button>
          <button type="button" class="rounded border border-border px-3 py-1" :disabled="busy" @click="decide('regenerate')">Regenerate instead</button>
        </div>
        <p role="status" data-testid="rs-decision">Decision: {{ review.decision }}</p>
      </div>
    </fieldset>
  </section>
</template>
