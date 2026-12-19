<script setup lang="ts">
// Automation lanes (DAW-020, STU-027) and MIDI learn (DAW-021, STU-028): pick a track (or the master) and a parameter,
// draw its curve, or record it by moving the slider (or a learned hardware knob) while the transport plays. The curve
// is saved in the project, played by the transport and rendered by the export through the same scheduling.
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useEditorStore } from '../../stores/editor'
import { useStudioTools } from '../../composables/useStudioTools'
import { useMidiLearn } from '../../composables/useMidiLearn'
import AutomationEditor from './AutomationEditor.vue'
import { AUTO_PARAMS, AutomationRecorder, fromUnit, mergeRecorded, paramInfo, toUnit, writing } from '../../audio/automation'
import type { AutoParamId, AutoPoint } from '../../audio/automation'
import { describeMapping, removeMapping } from '../../audio/midiLearn'

const { t } = useI18n()
const store = useEditorStore()
const tools = useStudioTools()

const laneId = ref<string>('')
const param = ref<AutoParamId>('volume')
const lanes = computed(() => [...store.project.lanes.map((l) => ({ id: l.id, name: l.name || t('editor.studioPanels.automation.defaultTrack') })), { id: 'master', name: t('editor.studioPanels.automation.master') }])
watch(() => store.project.lanes.map((l) => l.id).join(), () => { if (!lanes.value.some((l) => l.id === laneId.value)) laneId.value = store.selectedLaneId ?? lanes.value[0]?.id ?? '' }, { immediate: true })
watch(() => store.selectedLaneId, (id) => { if (id && !recording.value) laneId.value = id })
const params = computed(() => AUTO_PARAMS.filter((p) => !(laneId.value === 'master' && p.id === 'pan')))
watch(laneId, () => { if (!params.value.some((p) => p.id === param.value)) param.value = 'volume' })

const curve = computed(() => (laneId.value === 'master' ? undefined : tools.curveOf(laneId.value, param.value)))
const points = computed<AutoPoint[]>(() => curve.value?.points ?? [])
const paramLabel = (id: AutoParamId): string => t('editor.studioPanels.automation.params.' + id)
const info = computed(() => ({ ...paramInfo(param.value), label: paramLabel(param.value) }))
const duration = computed(() => Math.max(8, store.totalDuration, ...points.value.map((p) => p.t)))
const isMaster = computed(() => laneId.value === 'master')

function onChange(next: AutoPoint[], commit: boolean): void {
  if (isMaster.value) return
  tools.setCurve(laneId.value, param.value, next, commit)
}

// ---- the live value (a slider or a learned controller) ----
const live = computed(() => tools.currentValue(laneId.value, param.value))
const sliderPos = computed(() => toUnit(param.value, live.value))
function onSlider(e: Event): void {
  const v = fromUnit(param.value, Number((e.target as HTMLInputElement).value))
  setLive(laneId.value, param.value, v)
}
function setLive(lane: string, p: AutoParamId, v: number): void {
  tools.setLive(lane, p, v)
  if (recording.value && lane === laneId.value && p === param.value) touched = true
}
const display = (v: number) => (info.value.unit === 'Hz' ? `${Math.round(v)} Hz` : info.value.unit === 'dB' ? `${v.toFixed(1)} dB` : v.toFixed(2))

// ---- recording automation ----
const recording = ref(false)
let recorder: AutomationRecorder | null = null
let touched = false
let timer: ReturnType<typeof setInterval> | null = null
let key = ''

function armRecord(): void {
  if (isMaster.value) return
  recording.value = true
  touched = false
  recorder = new AutomationRecorder(param.value)
  key = `${laneId.value}:${param.value}`
  writing.add(key) // the stored curve is not played while the hand writes it
  timer = setInterval(sample, 30)
}
function sample(): void {
  if (!recorder || !store.playing || !touched) return
  recorder.push(store.playheadSec, tools.currentValue(laneId.value, param.value))
}
function finishRecord(): void {
  if (timer) clearInterval(timer)
  timer = null
  writing.delete(key)
  const r = recorder
  recorder = null
  const lane = laneId.value
  const p = param.value
  recording.value = false
  if (!r || r.count === 0) return
  const merged = mergeRecorded(tools.curveOf(lane, p)?.points ?? [], r.result(), p, r.from, r.to)
  tools.setCurve(lane, p, merged, true)
}
function toggleRecord(): void { if (recording.value) finishRecord(); else armRecord() }
// the take ends with the transport
watch(() => store.playing, (on) => { if (!on && recording.value) finishRecord() }) // also an armed take nothing touched: the button must pop back
watch([laneId, param], () => { if (recording.value) finishRecord() })

// ---- MIDI learn ----
const midi = useMidiLearn({
  getMap: () => tools.midiMap.value, setMap: (m) => tools.setMidiMap(m),
  apply: (lane, p, v) => setLive(lane === 'master' ? 'master' : lane, p, v),
})
const targetName = (id: string) => lanes.value.find((l) => l.id === id)?.name ?? t('editor.studioPanels.automation.removedTrack')
const midiText = computed(() => {
  switch (midi.state.value) {
    case 'asking': return t('editor.studioPanels.automation.midi.asking')
    case 'denied': return t('editor.studioPanels.automation.midi.denied')
    case 'unsupported': return t('editor.studioPanels.automation.midi.unsupported')
    case 'none': return t('editor.studioPanels.automation.midi.none')
    case 'on': return t('editor.studioPanels.automation.midi.on', { device: midi.deviceName.value })
    default: return ''
  }
})

onBeforeUnmount(() => { if (recording.value) finishRecord(); writing.delete(key) })
defineExpose({ midi })
</script>

<template>
  <section class="flex flex-col gap-3 text-xs" :aria-label="t('editor.studioPanels.automation.region')" data-testid="automation-panel">
    <div class="flex flex-wrap items-center gap-3">
      <label class="flex items-center gap-1.5 text-text-dim">
        {{ t('editor.studioPanels.automation.track') }}
        <select v-model="laneId" class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :aria-label="t('editor.studioPanels.automation.trackAria')" data-testid="auto-lane">
          <option v-for="l in lanes" :key="l.id" :value="l.id">{{ l.name }}</option>
        </select>
      </label>
      <label class="flex items-center gap-1.5 text-text-dim">
        {{ t('editor.studioPanels.automation.parameter') }}
        <select v-model="param" class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :aria-label="t('editor.studioPanels.automation.parameterAria')" data-testid="auto-param">
          <option v-for="p in params" :key="p.id" :value="p.id">{{ paramLabel(p.id) }}</option>
        </select>
      </label>
      <label v-if="curve" class="flex items-center gap-1.5 text-text-dim">
        <input type="checkbox" :checked="curve.enabled !== false" @change="tools.setCurveEnabled(laneId, param, ($event.target as HTMLInputElement).checked)" />
        {{ t('editor.studioPanels.automation.playCurve') }}
      </label>
      <button v-if="curve" type="button" class="rounded border border-border px-2 py-1 text-text-dim hover:text-text" data-testid="auto-clear" @click="tools.removeCurve(laneId, param)">{{ t('editor.studioPanels.automation.clearCurve') }}</button>
    </div>

    <p v-if="isMaster" class="text-text-dim">{{ t('editor.studioPanels.automation.masterNote') }}</p>

    <AutomationEditor :points="points" :param="param" :duration="duration" :playhead="store.playheadSec" :disabled="isMaster" @change="onChange" />
    <p class="text-text-dim">{{ t('editor.studioPanels.automation.graphHint') }} {{ t('editor.studioPanels.automation.points', { n: points.length }, points.length) }}</p>

    <div class="flex flex-wrap items-center gap-3 rounded border border-border/60 p-2">
      <label class="flex items-center gap-2">
        {{ info.label }}
        <input type="range" min="0" max="1" step="0.001" :value="sliderPos" class="w-48" :aria-label="t('editor.studioPanels.automation.live', { label: info.label })" data-testid="auto-slider" @input="onSlider" />
        <span class="w-16 tabular-nums text-text-dim">{{ display(live) }}</span>
      </label>
      <button
        type="button" class="rounded border px-2 py-1 font-medium" :class="recording ? 'border-status-failed bg-status-failed/20 text-status-failed' : 'border-border hover:bg-panel'"
        :disabled="isMaster" :aria-pressed="recording" data-testid="auto-record" @click="toggleRecord"
      >{{ recording ? t('editor.studioPanels.automation.recording') : t('editor.studioPanels.automation.record') }}</button>
      <p class="w-full text-text-dim">
        {{ t('editor.studioPanels.automation.recordHint') }}
      </p>
    </div>

    <div class="flex flex-col gap-2 rounded border border-border/60 p-2" data-testid="midi-learn">
      <div class="flex flex-wrap items-center gap-2">
        <span class="font-medium">{{ t('editor.studioPanels.automation.midiLearn') }}</span>
        <button v-if="midi.state.value === 'off' || midi.state.value === 'denied' || midi.state.value === 'unsupported'" type="button" class="rounded border border-border px-2 py-1 hover:bg-panel" data-testid="midi-enable" @click="midi.start()">{{ t('editor.studioPanels.automation.enableMidi') }}</button>
        <button
          v-else type="button" class="rounded border px-2 py-1" :class="midi.learning.value ? 'border-accent1 bg-accent1/10 text-accent1' : 'border-border hover:bg-panel'"
          data-testid="midi-learn-button" @click="midi.learning.value ? midi.cancelLearn() : midi.learn(laneId, param)"
        >{{ midi.learning.value ? t('editor.studioPanels.automation.learnCancel') : t('editor.studioPanels.automation.learn', { track: targetName(laneId), param: info.label }) }}</button>
        <span class="text-text-dim">{{ midiText }}</span>
        <span v-if="midi.lastMessage.value" class="tabular-nums text-text-dim">{{ midi.lastMessage.value }}</span>
      </div>
      <ul v-if="tools.midiMap.value.length" class="flex flex-col gap-1">
        <li v-for="m in tools.midiMap.value" :key="m.id" class="flex items-center gap-2">
          <span class="w-24 tabular-nums">{{ describeMapping(m) }}</span>
          <span class="min-w-0 flex-1 truncate">{{ targetName(m.laneId) }} / {{ paramLabel(m.param) }}</span>
          <button type="button" class="rounded border border-border px-2 py-0.5 text-text-dim hover:text-text" @click="tools.setMidiMap(removeMapping(tools.midiMap.value, m.id))">{{ t('editor.studioPanels.automation.remove') }}</button>
        </li>
      </ul>
      <p v-else class="text-text-dim">{{ t('editor.studioPanels.automation.noMapping') }}</p>
    </div>
  </section>
</template>
