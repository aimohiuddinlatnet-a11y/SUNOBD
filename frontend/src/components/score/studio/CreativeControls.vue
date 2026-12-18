<script setup lang="ts">
// Mode selector (Emotional / Scene Sync / Precision), the 12 creative controls (each one sends a settings.update op)
// and the cue sheet draft. A mode change re-drafts the cue sheet of this project (undoable); the confirmation says so.
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Mode, ProjectSettings } from '../../../api/videoScore'
import { formatUs, MODES, parseTime } from './studioMath'
import { BTN, BTN_PRIMARY, CARD, FIELD, FOCUS, LABEL } from './studioUi'

const props = defineProps<{ mode: Mode; settings: ProjectSettings; busy: boolean }>()
const emit = defineEmits<{
  (e: 'mode', m: Mode): void
  (e: 'settings', patch: Partial<ProjectSettings>): void
  (e: 'draft', prompt: string, useLlm: boolean): void
}>()
const { t } = useI18n()
const prompt = ref('')
const useLlm = ref(false)
const pendingMode = ref<Mode | null>(null)
const val = (e: Event) => (e.target as HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement).value
const list = (s: string) => s.split(',').map((x) => x.trim()).filter(Boolean)
function climax(e: Event) {
  const raw = val(e).trim()
  if (!raw) { emit('settings', { climax_us: null }); return }
  const us = parseTime(raw)
  if (us === null) { (e.target as HTMLInputElement).value = props.settings.climax_us === null ? '' : formatUs(props.settings.climax_us); return }
  emit('settings', { climax_us: us })
}
function bpm(e: Event) {
  const raw = val(e).trim()
  const n = raw === '' ? null : Number(raw)
  if (n === null || (n > 0 && n <= 400)) emit('settings', { tempo_bpm: n })
}
function pickMode(m: Mode) { if (m !== props.mode) pendingMode.value = m }
function applyMode() { if (pendingMode.value) emit('mode', pendingMode.value); pendingMode.value = null }
function modeKey(e: KeyboardEvent, i: number) {
  const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
  if (!d) return
  e.preventDefault()
  pickMode(MODES[(i + d + MODES.length) % MODES.length])
}
</script>

<template>
  <section :class="[CARD, 'space-y-4']" :aria-label="t('scoreStudio.controls.title')">
    <div>
      <h3 class="text-sm font-semibold" id="vs-mode-h">{{ t('scoreStudio.mode.title') }}</h3>
      <div class="mt-2 inline-flex flex-wrap gap-1 rounded-xl border border-border bg-panel-2 p-1" role="radiogroup" aria-labelledby="vs-mode-h">
        <button v-for="(m, i) in MODES" :key="m" type="button" role="radio" :aria-checked="m === mode" :tabindex="m === mode ? 0 : -1" :disabled="busy" class="rounded-lg px-3 py-1.5 text-sm" :class="[FOCUS, m === mode ? 'bg-accent1-strong text-white' : 'text-text-dim hover:bg-hover hover:text-text']" @click="pickMode(m)" @keydown="modeKey($event, i)">{{ t(`scoreStudio.mode.${m}`) }}</button>
      </div>
      <p class="mt-1 text-xs text-text-dim">{{ t(`scoreStudio.mode.${mode}Hint`) }}</p>
      <div v-if="pendingMode" role="alertdialog" :aria-label="t('scoreStudio.mode.confirmTitle')" class="mt-2 flex flex-wrap items-center gap-2 rounded-lg border border-border bg-panel-2 p-3 text-sm">
        <span class="min-w-0 flex-1">{{ t('scoreStudio.mode.confirm', { mode: t(`scoreStudio.mode.${pendingMode}`) }) }}</span>
        <button type="button" :class="BTN_PRIMARY" @click="applyMode">{{ t('scoreStudio.mode.apply') }}</button>
        <button type="button" :class="BTN" @click="pendingMode = null">{{ t('common.cancel') }}</button>
      </div>
    </div>

    <div>
      <label :class="LABEL" for="vs-draft-prompt">{{ t('scoreStudio.draft.prompt') }}</label>
      <textarea id="vs-draft-prompt" v-model="prompt" :class="[FIELD, 'min-h-16']" :placeholder="t('scoreStudio.draft.promptPh')"></textarea>
      <div class="mt-2 flex flex-wrap items-center gap-3">
        <label class="flex items-center gap-2 text-sm"><input v-model="useLlm" type="checkbox" :class="FOCUS" />{{ t('scoreStudio.draft.llm') }}</label>
        <button type="button" :class="[BTN_PRIMARY, 'ms-auto']" :disabled="busy" @click="emit('draft', prompt, useLlm)">{{ t('scoreStudio.draft.run') }}</button>
      </div>
      <p class="mt-1 text-xs text-text-dim">{{ t('scoreStudio.draft.replaces') }}</p>
    </div>

    <div class="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
      <div><label :class="LABEL" for="vs-c-genre">{{ t('scoreStudio.controls.genre') }}</label><input id="vs-c-genre" :class="FIELD" :value="settings.genre" :disabled="busy" @change="emit('settings', { genre: val($event) })" /></div>
      <div><label :class="LABEL" for="vs-c-mood">{{ t('scoreStudio.controls.mood') }}</label><input id="vs-c-mood" :class="FIELD" :value="settings.mood" :disabled="busy" @change="emit('settings', { mood: val($event) })" /></div>
      <div><label :class="LABEL" for="vs-c-inst">{{ t('scoreStudio.controls.instruments') }}</label><input id="vs-c-inst" :class="FIELD" :value="settings.instruments.join(', ')" :placeholder="t('scoreStudio.controls.instrumentsPh')" :disabled="busy" @change="emit('settings', { instruments: list(val($event)) })" /></div>
      <div><label :class="LABEL" for="vs-c-bpm">{{ t('scoreStudio.controls.tempo') }}</label><input id="vs-c-bpm" type="number" min="20" max="400" :class="FIELD" :value="settings.tempo_bpm ?? ''" :placeholder="t('scoreStudio.cue.auto')" :disabled="busy" @change="bpm" /></div>
      <div><label :class="LABEL" for="vs-c-int">{{ t('scoreStudio.controls.intensity') }}</label><input id="vs-c-int" type="range" min="0" max="1" step="0.05" class="h-6 w-full cursor-pointer" :value="settings.intensity" :disabled="busy" :aria-valuetext="Math.round(settings.intensity * 100) + '%'" @change="emit('settings', { intensity: Number(val($event)) })" /></div>
      <div><label :class="LABEL" for="vs-c-open">{{ t('scoreStudio.controls.opening') }}</label><input id="vs-c-open" :class="FIELD" :value="settings.opening" :disabled="busy" @change="emit('settings', { opening: val($event) })" /></div>
      <div><label :class="LABEL" for="vs-c-dev">{{ t('scoreStudio.controls.development') }}</label><input id="vs-c-dev" :class="FIELD" :value="settings.development" :disabled="busy" @change="emit('settings', { development: val($event) })" /></div>
      <div><label :class="LABEL" for="vs-c-climax">{{ t('scoreStudio.controls.climax') }}</label><input id="vs-c-climax" :class="FIELD" :value="settings.climax_us === null ? '' : formatUs(settings.climax_us)" :placeholder="t('scoreStudio.controls.climaxPh')" :disabled="busy" @change="climax" /></div>
      <div><label :class="LABEL" for="vs-c-end">{{ t('scoreStudio.controls.ending') }}</label>
        <select id="vs-c-end" :class="FIELD" :value="settings.ending" :disabled="busy" @change="emit('settings', { ending: val($event) as ProjectSettings['ending'] })">
          <option value="hard_stop">{{ t('scoreStudio.ending.hard_stop') }}</option><option value="ring_out">{{ t('scoreStudio.ending.ring_out') }}</option><option value="fade">{{ t('scoreStudio.ending.fade') }}</option>
        </select></div>
      <div class="flex items-end"><label class="flex items-center gap-2 text-sm"><input type="checkbox" :class="FOCUS" :checked="settings.vocal" :disabled="busy" @change="emit('settings', { vocal: ($event.target as HTMLInputElement).checked })" />{{ t('scoreStudio.controls.vocal') }}</label></div>
      <div><label :class="LABEL" for="vs-c-sync">{{ t('scoreStudio.controls.sync') }}</label><input id="vs-c-sync" type="range" min="0" max="1" step="0.05" class="h-6 w-full cursor-pointer" :value="settings.sync_strength" :disabled="busy" :aria-valuetext="Math.round(settings.sync_strength * 100) + '%'" @change="emit('settings', { sync_strength: Number(val($event)) })" /></div>
      <div v-if="mode === 'precision'" class="sm:col-span-2"><label class="flex items-center gap-2 text-sm"><input id="vs-c-ext" type="checkbox" :class="FOCUS" :checked="settings.precision_extended_stretch === true" :disabled="busy" aria-describedby="vs-c-ext-h" @change="emit('settings', { precision_extended_stretch: ($event.target as HTMLInputElement).checked })" />{{ t('scoreStudio.controls.extendedStretch') }}</label><p id="vs-c-ext-h" class="mt-1 text-xs text-text-dim">{{ t('scoreStudio.controls.extendedStretchHint') }}</p></div>
      <div><label :class="LABEL" for="vs-c-duck">{{ t('scoreStudio.controls.ducking') }}</label><input id="vs-c-duck" type="number" min="0" max="40" step="1" :class="FIELD" :value="settings.ducking.depth_db" :disabled="busy" @change="(() => { const n = Number(val($event)); if (n >= 0 && n <= 40) emit('settings', { ducking: { ...settings.ducking, depth_db: n } }) })()" /></div>
    </div>
  </section>
</template>
