<script setup lang="ts">
// Generate / regenerate / take selection for the selected cue, with per-take audio audition that plays in sync with the
// video: the video is muted and positioned at the cue start, the take audio starts at 0, and the audio is re-seeked
// whenever it drifts from the video by more than 120 ms (needsResync).
import CodeText from './CodeText.vue'
import TechDetail from './TechDetail.vue'
import { onBeforeUnmount, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { takeAudioUrl } from '../../../api/videoScore'
import type { Cue, Take } from '../../../api/videoScore'
import { auditionAudioTime, formatUs, needsResync, US } from './studioMath'
import { BTN, BTN_PRIMARY, CARD, FIELD, FOCUS, LABEL } from './studioUi'

const props = defineProps<{ projectId: string; cue: Cue; takes: Take[]; video: HTMLVideoElement | null; busy: boolean; generating: boolean }>()
const emit = defineEmits<{ (e: 'generate'): void; (e: 'regenerate', o: { prompt_override?: string; seed?: number; task?: 'repaint' }): void; (e: 'select', takeId: string): void }>()
const { t } = useI18n()
const audio = ref<HTMLAudioElement | null>(null)
const auditioning = ref<string | null>(null)
const audioError = ref(false)
const promptOverride = ref('')
const seed = ref('')
const keepContext = ref(false)
let wasMuted = false
let off: (() => void) | null = null

function stop() {
  audio.value?.pause()
  props.video?.pause()
  if (props.video) props.video.muted = wasMuted
  off?.(); off = null
  auditioning.value = null
}
async function audition(take: Take) {
  const v = props.video, a = audio.value
  if (!a) return
  if (auditioning.value === take.id) { stop(); return }
  stop()
  audioError.value = false
  a.src = takeAudioUrl(props.projectId, take.id)
  const startSec = props.cue.start_us / US
  const endSec = props.cue.end_us / US
  if (v) { wasMuted = v.muted; v.muted = true; v.currentTime = startSec }
  a.currentTime = 0
  auditioning.value = take.id
  const tick = () => {
    if (!v) return
    if (v.currentTime >= endSec) { stop(); return }
    if (needsResync(v.currentTime, startSec, a.currentTime)) a.currentTime = auditionAudioTime(v.currentTime, startSec)
  }
  v?.addEventListener('timeupdate', tick)
  off = () => v?.removeEventListener('timeupdate', tick)
  try {
    await a.play()
    await v?.play()
  } catch { audioError.value = true; stop() }
}
function regen() {
  const n = seed.value.trim() === '' ? undefined : Math.round(Number(seed.value))
  emit('regenerate', { prompt_override: promptOverride.value.trim() || undefined, seed: n !== undefined && Number.isFinite(n) ? n : undefined, task: keepContext.value && props.takes.length ? 'repaint' : undefined })
}
onBeforeUnmount(stop)
</script>

<template>
  <section :class="[CARD, 'space-y-3']" :aria-label="t('scoreStudio.takes.title')">
    <div class="flex flex-wrap items-center gap-2">
      <h3 class="text-sm font-semibold">{{ t('scoreStudio.takes.title') }}</h3>
      <span class="text-xs text-text-dim"><CodeText family="gen" :code="cue.gen_status" /></span>
      <button type="button" :class="[BTN_PRIMARY, 'ms-auto']" :disabled="busy || generating" @click="emit('generate')">{{ t('scoreStudio.takes.generateAll') }}</button>
    </div>
    <div class="grid gap-2 sm:grid-cols-[1fr_8rem_auto] sm:items-end">
      <div><label :class="LABEL" for="vs-regen-p">{{ t('scoreStudio.takes.promptOverride') }}</label><input id="vs-regen-p" v-model="promptOverride" :class="FIELD" :placeholder="t('scoreStudio.takes.promptOverridePh')" /></div>
      <div><label :class="LABEL" for="vs-regen-s">{{ t('scoreStudio.takes.seed') }}</label><input id="vs-regen-s" v-model="seed" type="number" step="1" :class="FIELD" :placeholder="t('scoreStudio.cue.auto')" /></div>
      <button type="button" :class="BTN" :disabled="busy || generating || cue.locked" @click="regen">{{ t('scoreStudio.takes.regenerate') }}</button>
    </div>
    <label class="flex items-center gap-2 text-xs"><input v-model="keepContext" type="checkbox" class="h-4 w-4" :class="FOCUS" :disabled="!takes.length" />{{ t('scoreStudio.regen.keepContext') }}</label>
    <p v-if="keepContext" class="text-xs text-text-dim">{{ t('scoreStudio.regen.keepContextHelp') }}</p>
    <p v-if="generating" role="status" class="text-sm text-text-dim">{{ t('scoreStudio.takes.working') }}</p>
    <p v-if="cue.gen_status === 'failed'" role="alert" class="text-sm text-status-failed">{{ t('scoreStudio.takes.failed') }}</p>
    <p v-if="!takes.length && !generating" class="text-sm text-text-dim">{{ t('scoreStudio.takes.none') }}</p>
    <ul v-if="takes.length" class="space-y-1.5">
      <li v-for="(tk, i) in takes" :key="tk.id" class="flex flex-wrap items-center gap-2 rounded-lg bg-panel-2 px-3 py-2 text-sm" :class="tk.id === cue.take_id && 'ring-2 ring-accent1'">
        <span class="font-medium">{{ t('scoreStudio.takes.take', { n: i + 1 }) }}</span>
        <span class="text-xs text-text-dim">{{ formatUs((tk.duration_samples / tk.sample_rate) * US) }}<template v-if="tk.seed !== null"> - {{ t('scoreStudio.takes.seedValue', { n: tk.seed }) }}</template> <TechDetail :text="[tk.ace_task, tk.ace_model].filter(Boolean).join(' / ')" /></span>
        <span v-if="tk.id === cue.take_id" class="rounded bg-accent1-strong px-1.5 text-xs text-white">{{ t('scoreStudio.takes.selected') }}</span>
        <div class="ms-auto flex gap-1.5">
          <button type="button" :class="BTN" :aria-pressed="auditioning === tk.id" @click="audition(tk)">{{ auditioning === tk.id ? t('scoreStudio.takes.stop') : t('scoreStudio.takes.audition') }}</button>
          <button type="button" :class="BTN" :disabled="busy || tk.id === cue.take_id" @click="emit('select', tk.id)">{{ t('scoreStudio.takes.use') }}</button>
        </div>
      </li>
    </ul>
    <p v-if="audioError" role="alert" class="text-sm text-status-failed">{{ t('scoreStudio.takes.audioError') }}</p>
    <audio ref="audio" class="hidden" preload="none" :class="FOCUS" @ended="stop" @error="audioError = !!auditioning; stop()"></audio>
    <p class="text-xs text-text-dim">{{ t('scoreStudio.takes.syncNote') }}</p>
  </section>
</template>
