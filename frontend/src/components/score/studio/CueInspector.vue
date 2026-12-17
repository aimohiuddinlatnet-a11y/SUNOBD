<script setup lang="ts">
// Per-cue details: prompt, BPM, key, intensity, hit points. Text fields commit on blur (one revision per edit, not per key).
import { computed } from 'vue'
import { useI18n } from 'vue-i18n'
import type { Cue, CueSheet, HitClass, HitKind, HitPoint, SnapMode } from '../../../api/videoScore'
import { formatUs, hitsOf, HIT_KINDS, parseTime, SNAPS } from './studioMath'
import { BTN, CARD, FIELD, FOCUS, LABEL } from './studioUi'
import HitClassSelect from './HitClassSelect.vue'

const props = defineProps<{ cue: Cue; cuesheet: CueSheet; playheadUs: number; busy: boolean }>()
const emit = defineEmits<{
  (e: 'update', patch: Partial<Cue>): void
  (e: 'addHit', us: number): void
  (e: 'updateHit', id: string, patch: Partial<HitPoint>): void
  (e: 'removeHit', id: string): void
  (e: 'classifyHit', id: string, cls: HitClass): void
}>()
const { t } = useI18n()
const hits = computed(() => hitsOf(props.cuesheet, props.cue.id))
const inCue = computed(() => props.playheadUs >= props.cue.start_us && props.playheadUs < props.cue.end_us)
const txt = (e: Event) => (e.target as HTMLInputElement | HTMLTextAreaElement).value
function commitIf<K extends keyof Cue>(key: K, value: Cue[K]) { if (props.cue[key] !== value) emit('update', { [key]: value } as Partial<Cue>) }
function hitTime(h: HitPoint, e: Event) {
  const us = parseTime(txt(e))
  if (us === null || us < props.cue.start_us || us >= props.cue.end_us) { (e.target as HTMLInputElement).value = formatUs(h.target_us); return }
  if (us !== h.target_us) emit('updateHit', h.id, { target_us: us })
}
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio.inspector.title')">
    <h3 class="text-sm font-semibold">{{ t('scoreStudio.inspector.title') }}: {{ cue.title || t('scoreStudio.cue.untitled') }}</h3>
    <div>
      <label :class="LABEL" for="vs-cue-title">{{ t('scoreStudio.cue.name') }}</label>
      <input id="vs-cue-title" :class="FIELD" :value="cue.title" :disabled="busy" @change="commitIf('title', txt($event))" />
    </div>
    <div>
      <label :class="LABEL" for="vs-cue-prompt">{{ t('scoreStudio.inspector.prompt') }}</label>
      <textarea id="vs-cue-prompt" :class="[FIELD, 'min-h-24']" :value="cue.prompt" :disabled="busy" :placeholder="t('scoreStudio.inspector.promptPh')" @change="commitIf('prompt', txt($event))"></textarea>
    </div>
    <div class="grid grid-cols-2 gap-3 sm:grid-cols-4">
      <div><label :class="LABEL" for="vs-cue-bpm">{{ t('scoreStudio.cue.bpm') }}</label><input id="vs-cue-bpm" type="number" min="20" max="400" :class="FIELD" :value="cue.tempo_bpm ?? ''" :placeholder="t('scoreStudio.cue.auto')" :disabled="busy" @change="(() => { const v = txt($event); const n = v === '' ? null : Number(v); if (n === null || (n > 0 && n <= 400)) commitIf('tempo_bpm', n) })()" /></div>
      <div><label :class="LABEL" for="vs-cue-key">{{ t('scoreStudio.inspector.key') }}</label><input id="vs-cue-key" :class="FIELD" :value="cue.key ?? ''" :placeholder="t('scoreStudio.cue.auto')" :disabled="busy" @change="commitIf('key', txt($event) || null)" /></div>
      <div><label :class="LABEL" for="vs-cue-i0">{{ t('scoreStudio.inspector.intensityStart') }}</label><input id="vs-cue-i0" type="range" min="0" max="1" step="0.05" class="h-6 w-full cursor-pointer" :value="cue.intensity_start" :disabled="busy" :aria-valuetext="Math.round(cue.intensity_start * 100) + '%'" @change="commitIf('intensity_start', Number(txt($event)))" /></div>
      <div><label :class="LABEL" for="vs-cue-i1">{{ t('scoreStudio.inspector.intensityEnd') }}</label><input id="vs-cue-i1" type="range" min="0" max="1" step="0.05" class="h-6 w-full cursor-pointer" :value="cue.intensity_end" :disabled="busy" :aria-valuetext="Math.round(cue.intensity_end * 100) + '%'" @change="commitIf('intensity_end', Number(txt($event)))" /></div>
    </div>
    <label class="flex items-center gap-2 text-sm"><input type="checkbox" :checked="cue.locked" :disabled="busy" :class="FOCUS" @change="emit('update', { locked: ($event.target as HTMLInputElement).checked })" />{{ t('scoreStudio.inspector.lock') }}</label>

    <div>
      <div class="flex items-center gap-2">
        <h4 class="text-xs font-semibold">{{ t('scoreStudio.inspector.hits') }}</h4>
        <button type="button" :class="[BTN, 'ms-auto']" :disabled="busy || !inCue" :title="inCue ? '' : t('scoreStudio.inspector.hitOutside')" @click="emit('addHit', playheadUs)">{{ t('scoreStudio.inspector.addHit') }}</button>
      </div>
      <p v-if="!hits.length" class="mt-1 text-xs text-text-dim">{{ t('scoreStudio.inspector.noHits') }}</p>
      <ul v-else class="mt-2 space-y-2">
        <li v-for="h in hits" :key="h.id" class="grid grid-cols-2 items-end gap-2 rounded-lg bg-panel-2 p-2 sm:grid-cols-4 lg:grid-cols-7">
          <HitClassSelect :hit-id="h.id" :cls="h.hit_class ?? null" :disabled="busy" @change="emit('classifyHit', h.id, $event)" />
          <div><label :class="LABEL" :for="`h-t-${h.id}`">{{ t('scoreStudio.inspector.hitTime') }}</label><input :id="`h-t-${h.id}`" :class="FIELD" :value="formatUs(h.target_us)" :disabled="busy" @change="hitTime(h, $event)" /></div>
          <div><label :class="LABEL" :for="`h-k-${h.id}`">{{ t('scoreStudio.inspector.hitKind') }}</label><select :id="`h-k-${h.id}`" :class="FIELD" :value="h.kind" :disabled="busy" @change="emit('updateHit', h.id, { kind: txt($event) as HitKind })"><option v-for="k in HIT_KINDS" :key="k" :value="k">{{ t(`scoreStudio.hitKind.${k}`) }}</option></select></div>
          <div><label :class="LABEL" :for="`h-w-${h.id}`">{{ t('scoreStudio.inspector.hitWeight') }}</label><input :id="`h-w-${h.id}`" type="range" min="0" max="1" step="0.05" class="h-6 w-full cursor-pointer" :value="h.weight" :disabled="busy" @change="emit('updateHit', h.id, { weight: Number(txt($event)) })" /></div>
          <div><label :class="LABEL" :for="`h-o-${h.id}`">{{ t('scoreStudio.inspector.hitTol') }}</label><input :id="`h-o-${h.id}`" type="number" min="0" step="5" :class="FIELD" :value="h.tolerance_ms" :disabled="busy" @change="emit('updateHit', h.id, { tolerance_ms: Math.max(0, Math.round(Number(txt($event)))) })" /></div>
          <div><label :class="LABEL" :for="`h-s-${h.id}`">{{ t('scoreStudio.inspector.hitSnap') }}</label><select :id="`h-s-${h.id}`" :class="FIELD" :value="h.snap" :disabled="busy" @change="emit('updateHit', h.id, { snap: txt($event) as SnapMode })"><option v-for="s in SNAPS" :key="s" :value="s">{{ t(`scoreStudio.snap.${s}`) }}</option></select></div>
          <div class="flex items-center justify-between gap-2 sm:justify-end">
            <span v-if="h.error_ms !== null" class="text-xs text-text-dim">{{ t('scoreStudio.inspector.hitErr', { ms: Math.round(h.error_ms) }) }}</span>
            <button type="button" :class="BTN" :disabled="busy" @click="emit('removeHit', h.id)">{{ t('scoreStudio.inspector.removeHit') }}</button>
          </div>
        </li>
      </ul>
    </div>
  </section>
</template>
