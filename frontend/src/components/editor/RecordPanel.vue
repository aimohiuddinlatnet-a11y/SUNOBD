<script setup lang="ts">
// Recording from an audio input (STU-013/014/015/016, DAW-008): enable the input (the browser asks), pick it, arm a
// track, monitor with a feedback guard, count-in / pre-roll / loop recording, calibrate the latency. The take is saved
// in the local library only; nothing is sent anywhere else.
import { computed, onBeforeUnmount, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useEditorStore } from '../../stores/editor'
import { useAudioInput } from '../../composables/useAudioInput'
import { useRecordingSession } from '../../composables/useRecordingSession'
import type { RecTransport } from '../../composables/useRecordingSession'
import { useLatencyCalibration } from '../../composables/useLatencyCalibration'
import { COUNT_IN_OPTIONS, PRE_ROLL_OPTIONS, clampCountIn } from '../../audio/recordingMath'
import type { CountInBars } from '../../audio/recordingMath'
import { compClips, setComp, takeAt } from '../../audio/takes'

const props = defineProps<{
  transport: RecTransport
  save: (file: File, title: string) => Promise<{ url: string; title: string }>
  register: (url: string, buffer: AudioBuffer) => void
  countInBars: CountInBars
}>()
const emit = defineEmits<{ (e: 'update:countInBars', v: CountInBars): void }>()

const { t } = useI18n()
const store = useEditorStore()
const input = useAudioInput({ getCtx: () => props.transport.ctx() })
const rec = useRecordingSession({
  input, transport: props.transport, store: store as never, save: props.save, register: props.register,
})
const cal = useLatencyCalibration(input, () => props.transport.ctx())

watch(() => props.countInBars, (v) => { rec.countInBars.value = clampCountIn(v) }, { immediate: true })
watch(() => rec.countInBars.value, (v) => { if (v !== props.countInBars) emit('update:countInBars', v) })

const audioLanes = computed(() => store.project.lanes.filter((l) => l.kind === undefined || l.kind === 'audio'))
const armTarget = computed({
  get: () => (input.armed.value ? input.armedLaneId.value ?? '' : 'off'),
  set: (v: string) => { if (v === 'off') input.disarm(); else input.arm(v || null) },
})
const levelPct = computed(() => Math.round(Math.min(1, input.level.value) * 100))
const busy = computed(() => rec.state.value !== 'idle')
const lane = computed(() => store.project.lanes.find((l) => l.id === (input.armedLaneId.value ?? store.selectedLaneId)))
const takeSet = computed(() => lane.value?.takeSet)

const permissionText = computed(() => {
  switch (input.permission.value) {
    case 'asking': return t('editor.studioPanels.record.permission.asking')
    case 'denied': return t('editor.studioPanels.record.permission.denied')
    case 'unsupported': return t('editor.studioPanels.record.permission.unsupported')
    case 'error': return t('editor.studioPanels.record.permission.error', { error: input.error.value })
    default: return ''
  }
})

async function toggleRecord(): Promise<void> {
  if (busy.value) await rec.stop()
  else await rec.start()
}
function pickTake(id: string): void {
  const l = lane.value
  if (!l?.takeSet) return
  const tk = l.takeSet.takes.find((k) => k.id === id)
  if (!tk) return
  // the whole span of the take is heard from it
  const end = tk.clip.timelineStart + (tk.clip.trimEnd - tk.clip.trimStart)
  l.takeSet = setComp(l.takeSet, tk.clip.timelineStart, end, id)
  l.clips = compClips(l.takeSet)
  store.snapshot()
}
function silenceComp(): void {
  const l = lane.value
  if (!l?.takeSet) return
  const set = l.takeSet
  l.takeSet = { takes: set.takes, comp: [] }
  l.clips = []
  store.snapshot()
}
function heardTake(): string { const tk = lane.value?.takeSet && takeAt(lane.value.takeSet, store.playheadSec); return tk ? tk.name : '' }

onBeforeUnmount(() => { rec.cancel(); input.close() })
defineExpose({ input, rec, cal })
</script>

<template>
  <section class="flex flex-col gap-3 text-xs" :aria-label="t('editor.studioPanels.record.region')" data-testid="record-panel">
    <div v-if="!input.active.value" class="flex flex-col gap-2">
      <p class="text-text-dim">
        {{ t('editor.studioPanels.record.intro') }}
      </p>
      <div>
        <button type="button" class="rounded border border-accent1 bg-accent1/10 px-3 py-1.5 font-medium text-accent1 hover:bg-accent1/20" data-testid="enable-input" :disabled="input.permission.value === 'asking'" @click="input.open()">
          {{ t('editor.studioPanels.record.enableInput') }}
        </button>
      </div>
      <p v-if="permissionText" class="rounded bg-panel-2 p-2 text-status-failed" role="alert">{{ permissionText }}</p>
    </div>

    <template v-else>
      <div class="flex flex-wrap items-center gap-3">
        <label class="flex items-center gap-1.5 text-text-dim">
          {{ t('editor.studioPanels.record.input') }}
          <select class="max-w-[14rem] rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :value="input.deviceId.value" :disabled="busy" :aria-label="t('editor.studioPanels.record.inputAria')" data-testid="input-device" @change="input.selectDevice(($event.target as HTMLSelectElement).value)">
            <option v-for="d in input.inputs.value" :key="d.id" :value="d.id">{{ d.label }}</option>
          </select>
        </label>
        <label class="flex items-center gap-1.5 text-text-dim">
          {{ t('editor.studioPanels.record.arm') }}
          <select v-model="armTarget" class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :disabled="busy" :aria-label="t('editor.studioPanels.record.armAria')" data-testid="arm-track">
            <option value="off">{{ t('editor.studioPanels.record.off') }}</option>
            <option value="">{{ t('editor.studioPanels.record.newTrack') }}</option>
            <option v-for="l in audioLanes" :key="l.id" :value="l.id">{{ l.name || t('editor.studioPanels.record.defaultTrack') }}</option>
          </select>
        </label>
        <div class="flex items-center gap-1.5" :title="t('editor.studioPanels.record.inputLevel')">
          <span class="text-text-dim">{{ t('editor.studioPanels.record.level') }}</span>
          <div class="relative h-2 w-28 overflow-hidden rounded-full border border-border/60 bg-panel-2" role="meter" :aria-label="t('editor.studioPanels.record.inputLevel')" aria-valuemin="0" aria-valuemax="100" :aria-valuenow="levelPct" data-testid="input-meter">
            <div class="h-full transition-[width] duration-75" :class="input.clipping.value ? 'bg-status-failed' : 'bg-status-done'" :style="{ width: levelPct + '%' }"></div>
          </div>
          <span v-if="input.clipping.value" class="font-medium text-status-failed">{{ t('editor.studioPanels.record.clip') }}</span>
        </div>
        <button type="button" class="ml-auto rounded border border-border px-2 py-1 text-text-dim hover:text-text" :disabled="busy" @click="input.close()">{{ t('editor.studioPanels.record.release') }}</button>
      </div>

      <div class="flex flex-wrap items-center gap-3 rounded border border-border/60 p-2">
        <label class="flex items-center gap-1.5">
          <input type="checkbox" :checked="input.monitoring.value" data-testid="monitor-toggle" @change="input.setMonitor(($event.target as HTMLInputElement).checked)" />
          {{ t('editor.studioPanels.record.monitor') }}
        </label>
        <label class="flex items-center gap-1.5 text-text-dim">
          {{ t('editor.studioPanels.record.level') }}
          <input type="range" min="0" max="1" step="0.05" :value="input.monitorGain.value" :aria-label="t('editor.studioPanels.record.monitorLevel')" @input="input.setMonitorGain(Number(($event.target as HTMLInputElement).value))" />
        </label>
        <label class="flex items-center gap-1.5 text-text-dim">
          <input type="checkbox" :checked="input.headphonesConfirmed.value" data-testid="headphones-confirm" @change="input.confirmHeadphones(($event.target as HTMLInputElement).checked)" />
          {{ t('editor.studioPanels.record.headphones') }}
        </label>
        <p v-if="input.feedbackWarning.value === 'headphones'" class="w-full rounded bg-status-failed/10 p-1.5 text-status-failed" role="alert" data-testid="feedback-warning">
          {{ t('editor.studioPanels.record.feedbackHeadphones') }}
        </p>
        <p v-if="input.feedbackWarning.value === 'runaway'" class="w-full rounded bg-status-failed/10 p-1.5 text-status-failed" role="alert" data-testid="feedback-runaway">
          {{ t('editor.studioPanels.record.feedbackRunaway') }}
        </p>
      </div>

      <div class="flex flex-wrap items-center gap-3">
        <label class="flex items-center gap-1.5 text-text-dim">
          {{ t('editor.studioPanels.record.countIn') }}
          <select class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :value="rec.countInBars.value" :disabled="busy" :aria-label="t('editor.studioPanels.record.countInAria')" data-testid="countin-select" @change="rec.countInBars.value = clampCountIn(Number(($event.target as HTMLSelectElement).value))">
            <option v-for="b in COUNT_IN_OPTIONS" :key="b" :value="b">{{ b === 0 ? t('editor.studioPanels.record.off') : b === 1 ? t('editor.studioPanels.record.bar') : t('editor.studioPanels.record.bars', { n: b }) }}</option>
          </select>
        </label>
        <label class="flex items-center gap-1.5 text-text-dim">
          {{ t('editor.studioPanels.record.preRoll') }}
          <select v-model.number="rec.preRollSec.value" class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :disabled="busy || rec.loopRecord.value" :aria-label="t('editor.studioPanels.record.preRollAria')" data-testid="preroll-select">
            <option v-for="s in PRE_ROLL_OPTIONS" :key="s" :value="s">{{ s === 0 ? t('editor.studioPanels.record.off') : t('editor.studioPanels.record.seconds', { n: s }) }}</option>
          </select>
        </label>
        <label class="flex items-center gap-1.5 text-text-dim" :title="t('editor.studioPanels.record.loopRecordHint')">
          <input v-model="rec.loopRecord.value" type="checkbox" :disabled="busy" data-testid="loop-record" />
          {{ t('editor.studioPanels.record.loopRecord') }}
        </label>
        <button
          type="button" class="flex items-center gap-1.5 rounded border px-3 py-1.5 font-medium"
          :class="busy ? 'border-status-failed bg-status-failed/20 text-status-failed' : 'border-status-failed text-status-failed hover:bg-status-failed/10'"
          :disabled="!input.armed.value && !busy" data-testid="record-button" @click="toggleRecord"
        >
          <span class="inline-block h-2.5 w-2.5 rounded-full bg-status-failed" :class="busy && 'animate-pulse'"></span>
          {{ rec.state.value === 'countin' ? t('editor.studioPanels.record.countingIn') : rec.state.value === 'recording' ? t('editor.studioPanels.record.stopRecording') : rec.state.value === 'saving' ? t('editor.studioPanels.record.saving') : t('editor.studioPanels.record.record') }}
        </button>
      </div>

      <div class="flex flex-wrap items-center gap-3 rounded border border-border/60 p-2">
        <button type="button" class="rounded border border-border px-2 py-1 hover:bg-panel" :disabled="busy || cal.state.value === 'running'" data-testid="calibrate" @click="cal.run()">
          {{ cal.state.value === 'running' ? t('editor.studioPanels.record.measuring') : t('editor.studioPanels.record.calibrate') }}
        </button>
        <span class="text-text-dim" data-testid="latency-readout">
          {{ t('editor.studioPanels.record.offset') }} <b class="text-text">{{ input.latencyMs.value != null ? input.latencyMs.value.toFixed(1) + ' ms' : t('editor.studioPanels.record.notCalibrated') }}</b>
          <template v-if="input.latencyMs.value == null"> {{ t('editor.studioPanels.record.browserEstimate', { ms: (rec.latencySec() * 1000).toFixed(0) }) }}</template>
        </span>
        <span class="text-text-dim" data-testid="latency-applied">{{ t('editor.studioPanels.record.applied') }} <b class="text-text">{{ (rec.latencySec() * 1000).toFixed(1) }} ms</b> {{ t('editor.studioPanels.record.appliedNote') }}</span>
        <p class="w-full text-text-dim">
          {{ t('editor.studioPanels.record.calibrateHelp') }}
        </p>
        <p v-if="cal.state.value === 'failed'" class="w-full text-status-failed" role="alert">
          {{ cal.result.value?.problem === 'none' ? t('editor.studioPanels.record.noClick') : t('editor.studioPanels.record.couldNotMeasure') }}
        </p>
        <p v-else-if="cal.result.value?.problem === 'unstable'" class="w-full text-status-failed" role="alert">{{ t('editor.studioPanels.record.unstable', { ms: (cal.result.value.spreadSec * 1000).toFixed(1) }) }}</p>
      </div>
    </template>

    <p v-if="rec.message.value" class="text-text-dim" role="status" data-testid="record-message">{{ rec.message.value }}</p>
    <p v-if="rec.warning.value" class="text-status-failed" role="alert">{{ rec.warning.value }}</p>

    <div v-if="takeSet" class="rounded border border-border/60 p-2" data-testid="take-list">
      <div class="mb-1 flex items-center gap-2 font-medium">
        {{ t('editor.studioPanels.record.takesOn', { name: lane?.name ?? '' }) }}
        <span v-if="heardTake()" class="font-normal text-text-dim">{{ t('editor.studioPanels.record.heardAt', { take: heardTake() }) }}</span>
        <button type="button" class="ml-auto rounded border border-border px-2 py-0.5 text-text-dim hover:text-text" @click="silenceComp">{{ t('editor.studioPanels.record.muteComp') }}</button>
      </div>
      <ul class="flex flex-col gap-1">
        <li v-for="tk in takeSet.takes" :key="tk.id" class="flex items-center gap-2">
          <span class="min-w-0 flex-1 truncate">{{ tk.name }}</span>
          <span class="tabular-nums text-text-dim">{{ tk.clip.timelineStart.toFixed(2) }}-{{ (tk.clip.timelineStart + tk.clip.trimEnd - tk.clip.trimStart).toFixed(2) }} s</span>
          <button type="button" class="rounded border border-border px-2 py-0.5 hover:bg-panel" :data-testid="'use-take-' + tk.id" @click="pickTake(tk.id)">{{ t('editor.studioPanels.record.useTake') }}</button>
        </li>
      </ul>
    </div>
  </section>
</template>
