<script setup lang="ts">
// The live challenge: the backend issues a random phrase (English or Bangla, valid 10 minutes, single use) that the
// singer reads into the microphone now. A pasted or uploaded file is not accepted for it. A named reviewer then
// listens and verifies (ActivationPanel); there is no automatic phrase check.
import { computed, onBeforeUnmount, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { voiceApi, type IssuedChallenge, type ProfileDetail, type Quality } from '../../api/voice'
import type { VoiceTake } from '../../utils/voiceRecorder'
import { describeError, fmtTime, type Shown } from '../../utils/voiceUi'
import MicRecorder from './MicRecorder.vue'
import QualityReport from './QualityReport.vue'
import { BTN, CARD, FIELD, LABEL } from '../score/studio/studioUi'

const props = defineProps<{ profile: ProfileDetail }>()
const emit = defineEmits<{ (e: 'changed'): void; (e: 'quality', assetId: string, q: Quality): void }>()
const { t, te } = useI18n()
const language = ref<'en' | 'bn'>('en')
const issued = ref<IssuedChallenge | null>(null)
const remaining = ref(0)
const busy = ref(false)
const err = ref<Shown | null>(null)
const lastQuality = ref<Quality | null>(null)
const uploaded = ref(false)
let timer: ReturnType<typeof setInterval> | null = null

const expired = computed(() => !!issued.value && remaining.value <= 0)
const usable = computed(() => !!issued.value && !expired.value && !uploaded.value)
const blocked = computed(() => props.profile.status === 'revoked' || !!props.profile.deleted_at)
const latest = computed(() => props.profile.challenges[props.profile.challenges.length - 1] ?? null)

function tick() { remaining.value = Math.max(0, Math.round((Date.parse(issued.value!.expires_at) - Date.now()) / 1000)) }
async function issue() {
  busy.value = true
  err.value = null
  uploaded.value = false
  lastQuality.value = null
  try {
    issued.value = await voiceApi.issueChallenge(props.profile.id, language.value)
    tick()
    if (timer) clearInterval(timer)
    timer = setInterval(tick, 1000)
    emit('changed')
  } catch (e) { err.value = describeError(e, t, te) } finally { busy.value = false }
}
async function send(take: VoiceTake) {
  if (!issued.value) return
  busy.value = true
  err.value = null
  try {
    const a = await voiceApi.addAsset(props.profile.id, take.wav, { role: 'challenge', source: 'mic', challenge_id: issued.value.id })
    uploaded.value = true
    if (a.provenance?.quality) { lastQuality.value = a.provenance.quality; emit('quality', a.id, a.provenance.quality) }
    emit('changed')
  } catch (e) { err.value = describeError(e, t, te) } finally { busy.value = false }
}
onBeforeUnmount(() => { if (timer) clearInterval(timer) })
</script>

<template>
  <section :class="CARD" aria-labelledby="vl-ch-h">
    <h2 id="vl-ch-h" class="text-base font-semibold">{{ t('voiceLab.challenge.title') }}</h2>
    <p class="mt-1 text-sm text-text-dim">{{ t('voiceLab.challenge.intro') }}</p>
    <p v-if="blocked" class="mt-2 text-sm text-status-failed" role="alert">{{ t('voiceLab.challenge.blocked') }}</p>
    <template v-else>
      <div class="mt-3 flex flex-wrap items-end gap-2">
        <div>
          <label for="vl-ch-lang" :class="LABEL">{{ t('voiceLab.challenge.language') }}</label>
          <select id="vl-ch-lang" v-model="language" :class="[FIELD, 'mt-1']">
            <option value="en">English</option>
            <option value="bn">বাংলা</option>
          </select>
        </div>
        <button type="button" :class="BTN" :disabled="busy" @click="issue">{{ t(issued ? 'voiceLab.challenge.newPhrase' : 'voiceLab.challenge.issue') }}</button>
      </div>
      <div v-if="issued" class="mt-4 space-y-3">
        <p class="text-xs text-text-dim">{{ t('voiceLab.challenge.readThis') }}</p>
        <p data-testid="challenge-phrase" :lang="issued.language" class="rounded-lg border border-border bg-panel-2 p-3 text-xl font-semibold leading-snug break-words">{{ issued.phrase }}</p>
        <p class="text-sm" role="timer" :class="expired ? 'text-status-failed' : 'text-text-dim'">{{ expired ? t('voiceLab.challenge.expired') : t('voiceLab.challenge.expiresIn', { time: fmtTime(remaining) }) }}</p>
        <p v-if="uploaded" class="text-sm" role="status">{{ t('voiceLab.challenge.used') }}</p>
        <MicRecorder v-else-if="usable" :use-label="t('voiceLab.challenge.send')" :disabled="busy" @use="send" />
        <QualityReport v-if="lastQuality" :q="lastQuality" />
      </div>
      <p v-if="err" role="alert" class="mt-3 text-sm text-status-failed">{{ err.text }} <span class="text-text-dim">{{ err.hint }}</span><code class="ms-1 break-all text-xs text-text-dim">{{ err.code }}</code></p>
      <p v-if="latest" class="mt-3 text-xs text-text-dim">{{ t('voiceLab.challenge.latest', { state: t(`voiceLab.challengeStatus.${latest.status}`) }) }}</p>
    </template>
  </section>
</template>
