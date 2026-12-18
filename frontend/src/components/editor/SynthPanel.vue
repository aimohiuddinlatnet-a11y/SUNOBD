<script setup lang="ts">
// The polyphonic synthesizer (audio/synth): presets, two oscillators with unison, filter + filter envelope, amp
// envelope, two LFOs, an 8-slot modulation matrix, polyphony / voice stealing, an on-screen keyboard and a MIDI keyboard.
// A floating panel (position: fixed) so it needs no dock; the sound comes from the AudioWorklet kernel.
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useSynth } from '../../composables/useSynth'
import { useEditorStore } from '../../stores/editor'
import { MAX_USER_PATCHES, cleanName, deletePatch, fullPatch, readPatchLibrary, savePatch } from '../../audio/synth/synthPatchIO'
import { MAX_MOD_SLOTS, MOD_DESTS, MOD_SOURCES } from '../../audio/synth/synthEngine'
import type { ModDest, ModSource, OscWave } from '../../audio/synth/synthEngine'
import { SYNTH_PRESETS } from '../../audio/synth/synthPresets'

const emit = defineEmits<{ close: [] }>()
const { t } = useI18n()
const synth = useSynth()
const store = useEditorStore()
const { patch } = synth
const presetName = ref(SYNTH_PRESETS[1].name)
const baseNote = 48
const keys = computed(() => Array.from({ length: 25 }, (_, i) => ({ note: baseNote + i, black: [1, 3, 6, 8, 10].includes(i % 12) })))
const down = ref(new Set<number>())
const WAVES: OscWave[] = ['saw', 'square', 'tri', 'sine', 'wt']

function onPreset(): void { synth.setPreset(presetName.value) }

// ---- STU-022: the user's patch library (kept in the project) and STU-019: a lane played by this synth ----
const library = computed(() => readPatchLibrary(store.project.synthPatches))
const patchName = ref('')
const libNote = ref('')
const selLane = computed(() => {
  const l = store.project.lanes.find((x) => x.id === store.selectedLaneId)
  return l && l.kind === 'instrument' && !l.frozen ? l : null
})
function saveToLibrary(): void {
  try {
    const name = cleanName(patchName.value, patch.value.name || 'Patch')
    store.project.synthPatches = savePatch(library.value, name, { ...patch.value, name })
    store.commitSnapshot()
    libNote.value = t('synth.libSaved', { name })
    patchName.value = ''
  } catch { libNote.value = t('synth.libFull', { n: MAX_USER_PATCHES }) }
}
function recall(name: string): void {
  const p = library.value.find((x) => x.name === name)
  if (!p) return
  patch.value = fullPatch(p)
  synth.pushPatch()
}
function removeFromLibrary(name: string): void {
  store.project.synthPatches = deletePatch(library.value, name)
  store.commitSnapshot()
}
function useOnLane(): void {
  const l = selLane.value
  if (!l?.sound) return
  store.setLaneSound(l.id, { ...l.sound, wt: JSON.parse(JSON.stringify(patch.value)) }, true)
  libNote.value = t('synth.laneUsed', { name: l.name })
}
function loadFromLane(): void {
  const wt = selLane.value?.sound?.wt
  if (!wt) return
  patch.value = fullPatch(wt)
  synth.pushPatch()
}
function clearLane(): void {
  const l = selLane.value
  if (!l?.sound) return
  const { wt: _wt, ...rest } = l.sound
  store.setLaneSound(l.id, rest, true)
}
function changed(): void { synth.pushPatch() }
function press(note: number): void { down.value.add(note); synth.noteOn(note, 100) }
/** "C3" for MIDI 48: the keys carry a note name for screen readers (the number alone says nothing). */
const NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
const noteName = (n: number): string => `${NAMES[n % 12]}${Math.floor(n / 12) - 1}`
/** Enter / Space play the focused key and release plays it off, so the keyboard works without a pointer; they stop here
 *  because the editor page would otherwise also start or stop playback on Space. */
function keyDown(ev: KeyboardEvent, note: number): void {
  if (ev.key !== 'Enter' && ev.key !== ' ') return
  ev.preventDefault(); ev.stopPropagation()
  if (!ev.repeat && !down.value.has(note)) press(note)
}
function keyUp(ev: KeyboardEvent, note: number): void {
  if (ev.key !== 'Enter' && ev.key !== ' ') return
  ev.preventDefault(); ev.stopPropagation()
  lift(note)
}
function lift(note: number): void { if (down.value.delete(note)) synth.noteOff(note) }
function addSlot(): void {
  if (patch.value.mod.length >= MAX_MOD_SLOTS) return
  patch.value.mod.push({ src: 'lfo1' as ModSource, dst: 'cutoff' as ModDest, amount: 0.5 })
  changed()
}
function removeSlot(i: number): void { patch.value.mod.splice(i, 1); changed() }
function toggleMidi(): void { if (synth.midi.state.value === 'on' || synth.midi.state.value === 'asking') synth.midi.stop(); else void synth.midi.start() }
const midiText = computed(() => {
  const s = synth.midi.state.value
  return s === 'on' ? t('synth.midiOn', { name: synth.midi.deviceName.value }) : s === 'none' ? t('synth.midiNone')
    : s === 'denied' ? t('synth.midiDenied') : s === 'unsupported' ? t('synth.midiUnsupported') : t('synth.midiOff')
})
async function demo(): Promise<void> {
  const seq = [0, 4, 7, 12, 7, 4].map((o, i) => ({ note: 57 + o, start: i * 0.25, duration: 0.22, velocity: 70 + i * 6 }))
  await synth.playPhrase([...seq, { note: 45, start: 0, duration: 1.5, velocity: 90 }], 3)
}
watch(patch, () => { /* edits are pushed explicitly through @input handlers */ })
onBeforeUnmount(() => synth.panic())
void synth.start()
</script>

<template>
  <section
    class="fixed bottom-4 right-4 z-40 flex max-h-[80vh] w-[min(46rem,calc(100vw-2rem))] flex-col overflow-hidden rounded-xl border border-border bg-bg shadow-xl"
    data-testid="synth-panel" :aria-label="t('synth.title')" @keydown.esc.stop="emit('close')"
  >
    <header class="flex items-center gap-2 border-b border-border/60 px-3 py-2">
      <h2 class="text-sm font-semibold">{{ t('synth.title') }}</h2>
      <label class="ml-auto flex items-center gap-1 text-xs">
        {{ t('synth.preset') }}
        <select v-model="presetName" class="rounded border border-border bg-panel px-1 py-0.5" data-testid="synth-preset" @change="onPreset">
          <option v-for="p in SYNTH_PRESETS" :key="p.name" :value="p.name">{{ p.name }}</option>
        </select>
      </label>
      <button type="button" class="rounded border border-border/60 px-2 py-0.5 text-xs hover:bg-panel" :aria-label="t('synth.close')" @click="emit('close')">x</button>
    </header>
    <p v-if="synth.failed.value" class="px-3 py-2 text-xs text-red-400" data-testid="synth-failed">{{ t('synth.loadFailed') }}</p>
    <div class="grid grid-cols-1 gap-3 overflow-y-auto p-3 text-xs sm:grid-cols-2">
      <fieldset v-for="o in 2" :key="o" class="rounded border border-border/50 p-2">
        <legend class="px-1 font-medium">{{ t('synth.osc', { n: o }) }}</legend>
        <label class="flex items-center justify-between gap-2">{{ t('synth.wave') }}
          <select v-model="patch.osc[o - 1].wave" :data-testid="`synth-wave-${o}`" class="rounded border border-border bg-panel px-1" @change="changed">
            <option v-for="w in WAVES" :key="w" :value="w">{{ t(`synth.waves.${w}`) }}</option>
          </select>
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.level') }}
          <input v-model.number="patch.osc[o - 1].level" type="range" min="0" max="1" step="0.01" @input="changed">
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.semis') }}
          <input v-model.number="patch.osc[o - 1].semis" type="range" min="-24" max="24" step="1" @input="changed">
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.cents') }}
          <input v-model.number="patch.osc[o - 1].cents" type="range" min="-100" max="100" step="1" @input="changed">
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.unison') }}
          <input v-model.number="patch.osc[o - 1].unison" type="range" min="1" max="8" step="1" :data-testid="`synth-unison-${o}`" @input="changed">
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.detune') }}
          <input v-model.number="patch.osc[o - 1].detune" type="range" min="0" max="100" step="1" @input="changed">
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.spread') }}
          <input v-model.number="patch.osc[o - 1].spread" type="range" min="0" max="1" step="0.01" @input="changed">
        </label>
        <label v-if="patch.osc[o - 1].wave === 'square'" class="flex items-center justify-between gap-2">{{ t('synth.pw') }}
          <input v-model.number="patch.osc[o - 1].pw" type="range" min="0.05" max="0.95" step="0.01" @input="changed">
        </label>
        <label v-if="patch.osc[o - 1].wave === 'wt'" class="flex items-center justify-between gap-2">{{ t('synth.wtPos') }}
          <input v-model.number="patch.osc[o - 1].wt" type="range" min="0" max="1" step="0.01" @input="changed">
        </label>
      </fieldset>

      <fieldset class="rounded border border-border/50 p-2">
        <legend class="px-1 font-medium">{{ t('synth.filter') }}</legend>
        <label class="flex items-center justify-between gap-2">{{ t('synth.filter') }}
          <select v-model="patch.filter.type" class="rounded border border-border bg-panel px-1" @change="changed">
            <option v-for="f in ['lp', 'hp', 'bp']" :key="f" :value="f">{{ t(`synth.filterTypes.${f}`) }}</option>
          </select>
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.cutoff') }}
          <input v-model.number="patch.filter.cutoff" type="range" min="40" max="18000" step="10" data-testid="synth-cutoff" @input="changed">
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.res') }}
          <input v-model.number="patch.filter.res" type="range" min="0" max="0.95" step="0.01" @input="changed">
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.envAmt') }}
          <input v-model.number="patch.filter.envAmt" type="range" min="-6" max="6" step="0.1" @input="changed">
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.keyTrack') }}
          <input v-model.number="patch.filter.keyTrack" type="range" min="0" max="1" step="0.01" @input="changed">
        </label>
      </fieldset>

      <fieldset v-for="env in (['ampEnv', 'fltEnv'] as const)" :key="env" class="rounded border border-border/50 p-2">
        <legend class="px-1 font-medium">{{ t(`synth.${env}`) }}</legend>
        <label v-for="k in (['a', 'd', 's', 'r'] as const)" :key="k" class="flex items-center justify-between gap-2">{{ t(`synth.${k}`) }}
          <input v-model.number="patch[env][k]" type="range" min="0" :max="k === 's' ? 1 : 4" :step="k === 's' ? 0.01 : 0.005" @input="changed">
        </label>
      </fieldset>

      <fieldset v-for="l in 2" :key="'lfo' + l" class="rounded border border-border/50 p-2">
        <legend class="px-1 font-medium">{{ t('synth.lfo', { n: l }) }}</legend>
        <label class="flex items-center justify-between gap-2">{{ t('synth.wave') }}
          <select v-model="patch.lfo[l - 1].wave" class="rounded border border-border bg-panel px-1" @change="changed">
            <option v-for="w in ['sine', 'tri', 'saw', 'square', 'sh']" :key="w" :value="w">{{ t(`synth.lfoWaves.${w}`) }}</option>
          </select>
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.rate') }}
          <input v-model.number="patch.lfo[l - 1].rate" type="range" min="0.05" max="30" step="0.05" @input="changed">
        </label>
        <label class="flex items-center justify-between gap-2">{{ t('synth.delay') }}
          <input v-model.number="patch.lfo[l - 1].delay" type="range" min="0" max="4" step="0.05" @input="changed">
        </label>
      </fieldset>

      <fieldset class="rounded border border-border/50 p-2 sm:col-span-2" data-testid="synth-matrix">
        <legend class="px-1 font-medium">{{ t('synth.matrix') }}</legend>
        <div v-for="(m, i) in patch.mod" :key="i" class="mb-1 flex items-center gap-2">
          <select v-model="m.src" class="rounded border border-border bg-panel px-1" :aria-label="t('synth.source')" @change="changed">
            <option v-for="s in MOD_SOURCES" :key="s" :value="s">{{ t(`synth.sources.${s}`) }}</option>
          </select>
          <span aria-hidden="true">-></span>
          <select v-model="m.dst" class="rounded border border-border bg-panel px-1" :aria-label="t('synth.dest')" @change="changed">
            <option v-for="d in MOD_DESTS" :key="d" :value="d">{{ t(`synth.dests.${d}`) }}</option>
          </select>
          <input v-model.number="m.amount" type="range" min="-4" max="4" step="0.05" class="flex-1" :aria-label="t('synth.amount')" @input="changed">
          <button type="button" class="rounded border border-border/60 px-1.5 hover:bg-panel" :aria-label="t('synth.removeSlot')" @click="removeSlot(i)">x</button>
        </div>
        <button type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel disabled:opacity-40" data-testid="synth-add-slot"
          :disabled="patch.mod.length >= MAX_MOD_SLOTS" @click="addSlot">{{ t('synth.addSlot') }}</button>
      </fieldset>

      <fieldset class="rounded border border-border/50 p-2 sm:col-span-2" data-testid="synth-library">
        <legend class="px-1 font-medium">{{ t('synth.lib') }}</legend>
        <div class="mb-2 flex flex-wrap items-center gap-2">
          <input v-model="patchName" type="text" maxlength="40" class="min-w-0 flex-1 rounded border border-border bg-panel px-2 py-0.5" :placeholder="t('synth.libName')" :aria-label="t('synth.libName')" data-testid="synth-patch-name" @keydown.enter.prevent="saveToLibrary">
          <button type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel" data-testid="synth-patch-save" @click="saveToLibrary">{{ t('synth.libSave') }}</button>
        </div>
        <p v-if="!library.length" class="text-text-dim">{{ t('synth.libEmpty') }}</p>
        <ul class="mb-2 flex flex-col gap-1" data-testid="synth-patch-list">
          <li v-for="p in library" :key="p.name" class="flex items-center gap-2" :data-patch="p.name">
            <span class="min-w-0 flex-1 truncate">{{ p.name }}</span>
            <button type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel" data-testid="synth-patch-recall" @click="recall(p.name)">{{ t('synth.libRecall') }}</button>
            <button type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel" :aria-label="`${t('synth.libDelete')} ${p.name}`" @click="removeFromLibrary(p.name)">{{ t('synth.libDelete') }}</button>
          </li>
        </ul>
        <p v-if="libNote" class="mb-1 text-text-dim" role="status" data-testid="synth-lib-note">{{ libNote }}</p>
        <div class="flex flex-wrap items-center gap-2 border-t border-border/40 pt-2" data-testid="synth-lane">
          <span v-if="!selLane" class="text-text-dim">{{ t('synth.laneNone') }}</span>
          <template v-else>
            <button type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel" data-testid="synth-use-lane" @click="useOnLane">{{ t('synth.laneUse', { name: selLane.name }) }}</button>
            <button v-if="selLane.sound?.wt" type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel" data-testid="synth-load-lane" @click="loadFromLane">{{ t('synth.laneLoad', { name: selLane.name }) }}</button>
            <button v-if="selLane.sound?.wt" type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel" @click="clearLane">{{ t('synth.laneClear') }}</button>
            <span v-if="selLane.sound?.wt" class="text-text-dim">{{ t('synth.laneBounce') }}</span>
          </template>
        </div>
      </fieldset>

      <fieldset class="rounded border border-border/50 p-2 sm:col-span-2">
        <legend class="px-1 font-medium">{{ t('synth.voices') }}</legend>
        <div class="flex flex-wrap items-center gap-3">
          <label class="flex items-center gap-2">{{ t('synth.voices') }}
            <input v-model.number="patch.poly.voices" type="range" min="1" max="16" step="1" data-testid="synth-voices" @input="changed"> {{ patch.poly.voices }}
          </label>
          <label class="flex items-center gap-2">{{ t('synth.steal') }}
            <select v-model="patch.poly.steal" class="rounded border border-border bg-panel px-1" @change="changed">
              <option value="oldest">{{ t('synth.stealOldest') }}</option>
              <option value="quietest">{{ t('synth.stealQuietest') }}</option>
            </select>
          </label>
          <label class="flex items-center gap-2">{{ t('synth.master') }}
            <input v-model.number="patch.master" type="range" min="0" max="1" step="0.01" @input="changed">
          </label>
        </div>
      </fieldset>
    </div>

    <footer class="flex flex-col gap-2 border-t border-border/60 p-3 text-xs">
      <div class="relative flex h-16 select-none" :aria-label="t('synth.keyboard')" role="group" data-testid="synth-keys">
        <button
          v-for="k in keys" :key="k.note" type="button" :data-note="k.note"
          class="h-full flex-1 border border-border/60"
          :class="[k.black ? 'bg-text/80' : 'bg-panel', down.has(k.note) ? 'ring-2 ring-accent1' : '']"
          :aria-label="noteName(k.note)" :aria-pressed="down.has(k.note)" :title="noteName(k.note)"
          @pointerdown.prevent="press(k.note)" @pointerup="lift(k.note)" @pointerleave="lift(k.note)" @keydown="keyDown($event, k.note)" @keyup="keyUp($event, k.note)" @blur="lift(k.note)"
        />
      </div>
      <div class="flex flex-wrap items-center gap-2">
        <button type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel" @click="toggleMidi">{{ t('synth.midi') }}: {{ midiText }}</button>
        <button type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel" data-testid="synth-demo" @click="demo">{{ t('synth.demo') }}</button>
        <button type="button" class="rounded border border-border/60 px-2 py-0.5 hover:bg-panel" @click="synth.panic()">{{ t('synth.panic') }}</button>
      </div>
    </footer>
  </section>
</template>
