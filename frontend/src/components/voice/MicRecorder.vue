<script setup lang="ts">
// One take from the microphone: record, stop, listen back, discard or hand the WAV to the parent.
import { computed, onBeforeUnmount, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { micSupported, VoiceRecorder, type VoiceTake } from '../../utils/voiceRecorder'
import { fmtTime } from '../../utils/voiceUi'
import { BTN, BTN_PRIMARY } from '../score/studio/studioUi'

defineProps<{ disabled?: boolean; useLabel: string }>()
const emit = defineEmits<{ (e: 'use', take: VoiceTake): void; (e: 'discard'): void }>()
const { t } = useI18n()
const rec = new VoiceRecorder()
const recording = ref(false)
const elapsed = ref(0)
const take = ref<VoiceTake | null>(null)
const url = ref('')
const error = ref('')
let timer: ReturnType<typeof setInterval> | null = null
const supported = computed(() => micSupported())

function tick() { elapsed.value += 1 }
function clearTimer() { if (timer) { clearInterval(timer); timer = null } }
function clearTake() { if (url.value) URL.revokeObjectURL(url.value); url.value = ''; take.value = null }

async function start() {
  error.value = ''
  clearTake()
  try {
    await rec.start()
    recording.value = true
    elapsed.value = 0
    timer = setInterval(tick, 1000)
  } catch (e) {
    const name = e instanceof DOMException ? e.name : ''
    error.value = name === 'NotAllowedError' ? t('voiceLab.mic.denied') : name === 'NotFoundError' ? t('voiceLab.mic.none') : t('voiceLab.mic.failed')
  }
}
async function stop() {
  clearTimer()
  recording.value = false
  try {
    take.value = await rec.stop()
    url.value = URL.createObjectURL(take.value.wav)
  } catch {
    error.value = t('voiceLab.mic.decode')
  }
}
function discard() { clearTake(); emit('discard') }
onBeforeUnmount(() => { clearTimer(); rec.cancel(); clearTake() })
</script>

<template>
  <div class="space-y-2">
    <p v-if="!supported" role="alert" class="text-sm text-status-failed">{{ t('voiceLab.mic.unsupported') }}</p>
    <div class="flex flex-wrap items-center gap-2">
      <button v-if="!recording" type="button" :class="BTN_PRIMARY" :disabled="disabled || !supported" @click="start">{{ t('voiceLab.mic.record') }}</button>
      <button v-else type="button" :class="BTN_PRIMARY" @click="stop">{{ t('voiceLab.mic.stop') }}</button>
      <span v-if="recording" class="inline-flex items-center gap-1.5 text-sm" role="status"><span class="h-2.5 w-2.5 animate-pulse rounded-full bg-status-failed" aria-hidden="true" />{{ t('voiceLab.mic.recording', { time: fmtTime(elapsed) }) }}</span>
    </div>
    <div v-if="take" class="space-y-2">
      <audio :src="url" controls class="w-full" :aria-label="t('voiceLab.mic.playback')" />
      <p class="text-xs text-text-dim">{{ t('voiceLab.mic.takeInfo', { s: take.durationS.toFixed(1), hz: take.sampleRate }) }}</p>
      <div class="flex flex-wrap gap-2">
        <button type="button" :class="BTN_PRIMARY" :disabled="disabled" @click="emit('use', take!)">{{ useLabel }}</button>
        <button type="button" :class="BTN" @click="discard">{{ t('voiceLab.mic.discard') }}</button>
      </div>
    </div>
    <p v-if="error" role="alert" class="text-sm text-status-failed">{{ error }}</p>
  </div>
</template>
