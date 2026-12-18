<script setup lang="ts">
// Recording from an audio input (STU-013/014/015/016, DAW-008): enable the input (the browser asks), pick it, arm a
// track, monitor with a feedback guard, count-in / pre-roll / loop recording, calibrate the latency. The take is saved
// in the local library only; nothing is sent anywhere else.
import { computed, onBeforeUnmount, watch } from 'vue'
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
    case 'asking': return 'Waiting for the browser\'s permission prompt...'
    case 'denied': return 'The browser blocked the microphone. Allow it for this site in the address bar, then try again.'
    case 'unsupported': return 'This browser cannot record audio input.'
    case 'error': return `The input could not be opened: ${input.error.value}`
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
  const t = l.takeSet.takes.find((k) => k.id === id)
  if (!t) return
  // the whole span of the take is heard from it
  const end = t.clip.timelineStart + (t.clip.trimEnd - t.clip.trimStart)
  l.takeSet = setComp(l.takeSet, t.clip.timelineStart, end, id)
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
function heardTake(): string { const t = lane.value?.takeSet && takeAt(lane.value.takeSet, store.playheadSec); return t ? t.name : '' }

onBeforeUnmount(() => { rec.cancel(); input.close() })
defineExpose({ input, rec, cal })
</script>

<template>
  <section class="flex flex-col gap-3 text-xs" aria-label="Record audio" data-testid="record-panel">
    <div v-if="!input.active.value" class="flex flex-col gap-2">
      <p class="text-text-dim">
        Record a microphone or line input onto a track. The browser will ask for permission to use the microphone; the recording stays on this
        computer (it is saved to your local library only).
      </p>
      <div>
        <button type="button" class="rounded border border-accent1 bg-accent1/10 px-3 py-1.5 font-medium text-accent1 hover:bg-accent1/20" data-testid="enable-input" :disabled="input.permission.value === 'asking'" @click="input.open()">
          Enable audio input
        </button>
      </div>
      <p v-if="permissionText" class="rounded bg-panel-2 p-2 text-status-failed" role="alert">{{ permissionText }}</p>
    </div>

    <template v-else>
      <div class="flex flex-wrap items-center gap-3">
        <label class="flex items-center gap-1.5 text-text-dim">
          Input
          <select class="max-w-[14rem] rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :value="input.deviceId.value" :disabled="busy" aria-label="Audio input device" data-testid="input-device" @change="input.selectDevice(($event.target as HTMLSelectElement).value)">
            <option v-for="d in input.inputs.value" :key="d.id" :value="d.id">{{ d.label }}</option>
          </select>
        </label>
        <label class="flex items-center gap-1.5 text-text-dim">
          Arm
          <select v-model="armTarget" class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :disabled="busy" aria-label="Armed track" data-testid="arm-track">
            <option value="off">Off</option>
            <option value="">New track</option>
            <option v-for="l in audioLanes" :key="l.id" :value="l.id">{{ l.name || 'Track' }}</option>
          </select>
        </label>
        <div class="flex items-center gap-1.5" :title="'Input level'">
          <span class="text-text-dim">Level</span>
          <div class="relative h-2 w-28 overflow-hidden rounded-full border border-border/60 bg-panel-2" role="meter" aria-label="Input level" aria-valuemin="0" aria-valuemax="100" :aria-valuenow="levelPct" data-testid="input-meter">
            <div class="h-full transition-[width] duration-75" :class="input.clipping.value ? 'bg-status-failed' : 'bg-status-done'" :style="{ width: levelPct + '%' }"></div>
          </div>
          <span v-if="input.clipping.value" class="font-medium text-status-failed">clip</span>
        </div>
        <button type="button" class="ml-auto rounded border border-border px-2 py-1 text-text-dim hover:text-text" :disabled="busy" @click="input.close()">Release input</button>
      </div>

      <div class="flex flex-wrap items-center gap-3 rounded border border-border/60 p-2">
        <label class="flex items-center gap-1.5">
          <input type="checkbox" :checked="input.monitoring.value" data-testid="monitor-toggle" @change="input.setMonitor(($event.target as HTMLInputElement).checked)" />
          Monitor input
        </label>
        <label class="flex items-center gap-1.5 text-text-dim">
          Level
          <input type="range" min="0" max="1" step="0.05" :value="input.monitorGain.value" aria-label="Monitor level" @input="input.setMonitorGain(Number(($event.target as HTMLInputElement).value))" />
        </label>
        <label class="flex items-center gap-1.5 text-text-dim">
          <input type="checkbox" :checked="input.headphonesConfirmed.value" data-testid="headphones-confirm" @change="input.confirmHeadphones(($event.target as HTMLInputElement).checked)" />
          I am using headphones
        </label>
        <p v-if="input.feedbackWarning.value === 'headphones'" class="w-full rounded bg-status-failed/10 p-1.5 text-status-failed" role="alert" data-testid="feedback-warning">
          Monitoring through speakers makes the microphone hear itself (howling feedback). Use headphones, or turn the level down.
        </p>
        <p v-if="input.feedbackWarning.value === 'runaway'" class="w-full rounded bg-status-failed/10 p-1.5 text-status-failed" role="alert" data-testid="feedback-runaway">
          Feedback detected: the monitor was switched off. Use headphones before turning it on again.
        </p>
      </div>

      <div class="flex flex-wrap items-center gap-3">
        <label class="flex items-center gap-1.5 text-text-dim">
          Count-in
          <select class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :value="rec.countInBars.value" :disabled="busy" aria-label="Count-in bars" data-testid="countin-select" @change="rec.countInBars.value = clampCountIn(Number(($event.target as HTMLSelectElement).value))">
            <option v-for="b in COUNT_IN_OPTIONS" :key="b" :value="b">{{ b === 0 ? 'Off' : b === 1 ? '1 bar' : b + ' bars' }}</option>
          </select>
        </label>
        <label class="flex items-center gap-1.5 text-text-dim">
          Pre-roll
          <select v-model.number="rec.preRollSec.value" class="rounded border border-border bg-panel-2 px-1 py-0.5 text-text" :disabled="busy || rec.loopRecord.value" aria-label="Pre-roll seconds" data-testid="preroll-select">
            <option v-for="s in PRE_ROLL_OPTIONS" :key="s" :value="s">{{ s === 0 ? 'Off' : s + ' s' }}</option>
          </select>
        </label>
        <label class="flex items-center gap-1.5 text-text-dim" :title="'With a loop region on, every pass is kept as a take on the track'">
          <input v-model="rec.loopRecord.value" type="checkbox" :disabled="busy" data-testid="loop-record" />
          Loop record (takes)
        </label>
        <button
          type="button" class="flex items-center gap-1.5 rounded border px-3 py-1.5 font-medium"
          :class="busy ? 'border-status-failed bg-status-failed/20 text-status-failed' : 'border-status-failed text-status-failed hover:bg-status-failed/10'"
          :disabled="!input.armed.value && !busy" data-testid="record-button" @click="toggleRecord"
        >
          <span class="inline-block h-2.5 w-2.5 rounded-full bg-status-failed" :class="busy && 'animate-pulse'"></span>
          {{ rec.state.value === 'countin' ? 'Counting in... (Stop)' : rec.state.value === 'recording' ? 'Stop recording' : rec.state.value === 'saving' ? 'Saving...' : 'Record' }}
        </button>
      </div>

      <div class="flex flex-wrap items-center gap-3 rounded border border-border/60 p-2">
        <button type="button" class="rounded border border-border px-2 py-1 hover:bg-panel" :disabled="busy || cal.state.value === 'running'" data-testid="calibrate" @click="cal.run()">
          {{ cal.state.value === 'running' ? 'Measuring...' : 'Calibrate latency' }}
        </button>
        <span class="text-text-dim" data-testid="latency-readout">
          Offset: <b class="text-text">{{ input.latencyMs.value != null ? input.latencyMs.value.toFixed(1) + ' ms' : 'not calibrated' }}</b>
          <template v-if="input.latencyMs.value == null"> (the browser's own estimate is used: {{ (rec.latencySec() * 1000).toFixed(0) }} ms)</template>
        </span>
        <span class="text-text-dim" data-testid="latency-applied">Applied to takes: <b class="text-text">{{ (rec.latencySec() * 1000).toFixed(1) }} ms</b> (offset + the mixer strips' own delay)</span>
        <p class="w-full text-text-dim">
          Connect the output to the input with a cable (or hold the microphone to the speaker); clicks are played and their arrival is measured.
          Takes are moved earlier by this offset.
        </p>
        <p v-if="cal.state.value === 'failed'" class="w-full text-status-failed" role="alert">
          {{ cal.result.value?.problem === 'none' ? 'No click was heard on the input. Check the connection and the level.' : 'Could not measure.' }}
        </p>
        <p v-else-if="cal.result.value?.problem === 'unstable'" class="w-full text-status-failed" role="alert">The clicks arrived at uneven times (spread {{ (cal.result.value.spreadSec * 1000).toFixed(1) }} ms): the value may be off.</p>
      </div>
    </template>

    <p v-if="rec.message.value" class="text-text-dim" role="status" data-testid="record-message">{{ rec.message.value }}</p>
    <p v-if="rec.warning.value" class="text-status-failed" role="alert">{{ rec.warning.value }}</p>

    <div v-if="takeSet" class="rounded border border-border/60 p-2" data-testid="take-list">
      <div class="mb-1 flex items-center gap-2 font-medium">
        Takes on "{{ lane?.name }}"
        <span v-if="heardTake()" class="font-normal text-text-dim">(heard at the playhead: {{ heardTake() }})</span>
        <button type="button" class="ml-auto rounded border border-border px-2 py-0.5 text-text-dim hover:text-text" @click="silenceComp">Mute comp</button>
      </div>
      <ul class="flex flex-col gap-1">
        <li v-for="t in takeSet.takes" :key="t.id" class="flex items-center gap-2">
          <span class="min-w-0 flex-1 truncate">{{ t.name }}</span>
          <span class="tabular-nums text-text-dim">{{ t.clip.timelineStart.toFixed(2) }}-{{ (t.clip.timelineStart + t.clip.trimEnd - t.clip.trimStart).toFixed(2) }} s</span>
          <button type="button" class="rounded border border-border px-2 py-0.5 hover:bg-panel" :data-testid="'use-take-' + t.id" @click="pickTake(t.id)">Use this take</button>
        </li>
      </ul>
    </div>
  </section>
</template>
