<script setup lang="ts">
// Recording intake: the profile's stored recordings with the quality report measured at intake, and two ways to add
// more (a take from the microphone, or a WAV file the singer is entitled to use). Reference/training takes need an
// active profile whose consent allows it; the backend refuses otherwise and the reason is shown.
import { ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { voiceApi, type ProfileDetail, type Quality } from '../../api/voice'
import type { VoiceTake } from '../../utils/voiceRecorder'
import { describeError, type Shown } from '../../utils/voiceUi'
import MicRecorder from './MicRecorder.vue'
import QualityReport from './QualityReport.vue'
import { BTN, BTN_PRIMARY, CARD, FIELD, LABEL } from '../score/studio/studioUi'

const props = defineProps<{ profile: ProfileDetail; qualities: Record<string, Quality> }>()
const emit = defineEmits<{ (e: 'changed'): void; (e: 'quality', assetId: string, q: Quality): void }>()
const { t, te } = useI18n()
const role = ref('sample')
const file = ref<File | null>(null)
const trimStart = ref('')
const trimEnd = ref('')
const busy = ref(false)
const err = ref<Shown | null>(null)
const open = ref<string | null>(null)
const previewUrl = ref('')

async function add(wav: Blob, source: 'mic' | 'upload') {
  busy.value = true
  err.value = null
  try {
    const a = await voiceApi.addAsset(props.profile.id, wav, { role: role.value, source, trim_start_s: Number(trimStart.value) || 0, trim_end_s: trimEnd.value ? Number(trimEnd.value) : null })
    if (a.provenance?.quality) emit('quality', a.id, a.provenance.quality)
    file.value = null
    emit('changed')
  } catch (e) { err.value = describeError(e, t, te) } finally { busy.value = false }
}
const fromMic = (take: VoiceTake) => add(take.wav, 'mic')
function pick(e: Event) { file.value = (e.target as HTMLInputElement).files?.[0] ?? null }
async function preview(id: string) {
  err.value = null
  try { if (previewUrl.value) URL.revokeObjectURL(previewUrl.value); previewUrl.value = await voiceApi.assetAudioUrl(props.profile.id, id); open.value = id }
  catch (e) { err.value = describeError(e, t, te) }
}
</script>

<template>
  <section :class="CARD" aria-labelledby="vl-as-h">
    <h2 id="vl-as-h" class="text-base font-semibold">{{ t('voiceLab.assets.title') }}</h2>
    <p class="mt-1 text-sm text-text-dim">{{ t('voiceLab.assets.intro') }}</p>
    <p v-if="!profile.assets.length" class="mt-3 text-sm text-text-dim">{{ t('voiceLab.assets.none') }}</p>
    <ul v-else class="mt-3 space-y-2" data-testid="asset-list">
      <li v-for="a in profile.assets" :key="a.id" class="rounded-lg border border-border p-3 text-sm">
        <div class="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span class="font-medium">{{ t(`voiceLab.role.${a.role}`) }}</span>
          <span class="text-text-dim">{{ t(`voiceLab.source.${a.source}`) }}</span>
          <span class="text-text-dim">{{ a.duration_s.toFixed(1) }} s, {{ a.sample_rate }} Hz</span>
          <code class="text-xs text-text-dim" :title="a.sha256">{{ a.sha256.slice(0, 10) }}</code>
          <button type="button" :class="[BTN, 'ms-auto']" @click="preview(a.id)">{{ t('voiceLab.assets.preview') }}</button>
        </div>
        <QualityReport v-if="qualities[a.id]" :q="qualities[a.id]" class="mt-2" />
        <p v-else class="mt-1 text-xs text-text-dim">{{ t('voiceLab.assets.noReport') }}</p>
        <audio v-if="open === a.id && previewUrl" :src="previewUrl" controls class="mt-2 w-full" :aria-label="t('voiceLab.act.previewLabel')" />
      </li>
    </ul>

    <div class="mt-4 space-y-3 border-t border-border pt-3">
      <h3 class="text-sm font-semibold">{{ t('voiceLab.assets.add') }}</h3>
      <div class="grid gap-3 sm:grid-cols-3">
        <div>
          <label for="vl-as-role" :class="LABEL">{{ t('voiceLab.assets.role') }}</label>
          <select id="vl-as-role" v-model="role" :class="[FIELD, 'mt-1']">
            <option v-for="r in ['sample', 'reference', 'train', 'holdout']" :key="r" :value="r">{{ t(`voiceLab.role.${r}`) }}</option>
          </select>
        </div>
        <div>
          <label for="vl-as-ts" :class="LABEL">{{ t('voiceLab.assets.trimStart') }}</label>
          <input id="vl-as-ts" v-model="trimStart" type="number" min="0" step="0.1" inputmode="decimal" :class="[FIELD, 'mt-1']" />
        </div>
        <div>
          <label for="vl-as-te" :class="LABEL">{{ t('voiceLab.assets.trimEnd') }}</label>
          <input id="vl-as-te" v-model="trimEnd" type="number" min="0" step="0.1" inputmode="decimal" :class="[FIELD, 'mt-1']" />
        </div>
      </div>
      <MicRecorder :use-label="t('voiceLab.assets.useTake')" :disabled="busy" @use="fromMic" />
      <div>
        <label for="vl-as-file" :class="LABEL">{{ t('voiceLab.assets.uploadWav') }}</label>
        <input id="vl-as-file" type="file" accept=".wav,audio/wav,audio/x-wav" :class="[FIELD, 'mt-1']" @change="pick" />
        <button type="button" :class="[BTN_PRIMARY, 'mt-2']" :disabled="!file || busy" @click="add(file!, 'upload')">{{ t('voiceLab.assets.upload') }}</button>
        <p class="mt-1 text-xs text-text-dim">{{ t('voiceLab.assets.rights') }}</p>
      </div>
      <p v-if="err" role="alert" class="text-sm text-status-failed">{{ err.text }} <span class="text-text-dim">{{ err.hint }}</span><code class="ms-1 break-all text-xs text-text-dim">{{ err.code }}</code></p>
    </div>
  </section>
</template>
