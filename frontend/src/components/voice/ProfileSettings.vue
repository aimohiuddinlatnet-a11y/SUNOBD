<script setup lang="ts">
// Pitch and range: an explicit whole-semitone shift (-24..+24) and the singer's range as MIDI notes. Nothing is
// shifted implicitly; the chosen shift is recorded with each job.
import { computed, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { voiceApi, type ProfileDetail } from '../../api/voice'
import { describeError, midiName, type Shown } from '../../utils/voiceUi'
import { BTN_PRIMARY, CARD, FIELD, LABEL } from '../score/studio/studioUi'

const props = defineProps<{ profile: ProfileDetail }>()
const emit = defineEmits<{ (e: 'changed'): void }>()
const { t, te } = useI18n()
const shift = ref<string | number>(String(props.profile.pitch_shift ?? 0))
const low = ref<string | number>(props.profile.range_low_midi == null ? '' : String(props.profile.range_low_midi))
const high = ref<string | number>(props.profile.range_high_midi == null ? '' : String(props.profile.range_high_midi))
const busy = ref(false)
const err = ref<Shown | null>(null)
const saved = ref(false)
watch(() => props.profile, (p) => {
  shift.value = String(p.pitch_shift ?? 0)
  low.value = p.range_low_midi == null ? '' : String(p.range_low_midi)
  high.value = p.range_high_midi == null ? '' : String(p.range_high_midi)
})
const isInt = (s: unknown) => /^-?\d+$/.test(String(s ?? '').trim())
const shiftOk = computed(() => isInt(shift.value) && Math.abs(Number(shift.value)) <= 24)
const midiOk = (s: unknown) => String(s ?? '').trim() === '' || (isInt(s) && Number(s) >= 0 && Number(s) <= 127)
const rangeOk = computed(() => midiOk(low.value) && midiOk(high.value) && (String(low.value) === '' || String(high.value) === '' || Number(low.value) <= Number(high.value)))
const note = (s: unknown) => (isInt(s) && Number(s) >= 0 && Number(s) <= 127 ? midiName(Number(s)) : '')

async function save() {
  busy.value = true
  err.value = null
  saved.value = false
  try {
    await voiceApi.settings(props.profile.id, { pitch_shift: Number(shift.value), range_low_midi: String(low.value).trim() === '' ? null : Number(low.value), range_high_midi: String(high.value).trim() === '' ? null : Number(high.value) })
    saved.value = true
    emit('changed')
  } catch (e) { err.value = describeError(e, t, te) } finally { busy.value = false }
}
</script>

<template>
  <section :class="CARD" aria-labelledby="vl-set-h">
    <h2 id="vl-set-h" class="text-base font-semibold">{{ t('voiceLab.settings.title') }}</h2>
    <form class="mt-3 grid gap-3 sm:grid-cols-3" @submit.prevent="save">
      <div>
        <label for="vl-set-shift" :class="LABEL">{{ t('voiceLab.settings.shift') }}</label>
        <input id="vl-set-shift" v-model="shift" type="number" min="-24" max="24" step="1" inputmode="numeric" :class="[FIELD, 'mt-1']" :aria-invalid="!shiftOk" aria-describedby="vl-set-help" />
      </div>
      <div>
        <label for="vl-set-low" :class="LABEL">{{ t('voiceLab.settings.low') }} <span v-if="note(low)">({{ note(low) }})</span></label>
        <input id="vl-set-low" v-model="low" type="number" min="0" max="127" step="1" inputmode="numeric" :class="[FIELD, 'mt-1']" :aria-invalid="!midiOk(low)" aria-describedby="vl-set-help" />
      </div>
      <div>
        <label for="vl-set-high" :class="LABEL">{{ t('voiceLab.settings.high') }} <span v-if="note(high)">({{ note(high) }})</span></label>
        <input id="vl-set-high" v-model="high" type="number" min="0" max="127" step="1" inputmode="numeric" :class="[FIELD, 'mt-1']" :aria-invalid="!midiOk(high)" aria-describedby="vl-set-help" />
      </div>
      <p id="vl-set-help" class="text-xs text-text-dim sm:col-span-3">{{ t('voiceLab.settings.help') }}</p>
      <p v-if="!shiftOk || !rangeOk" role="alert" class="text-sm text-status-failed sm:col-span-3">{{ t('voiceLab.settings.invalid') }}</p>
      <p v-if="err" role="alert" class="text-sm text-status-failed sm:col-span-3">{{ err.text }} <span class="text-text-dim">{{ err.hint }}</span><code class="ms-1 break-all text-xs text-text-dim">{{ err.code }}</code></p>
      <p v-if="saved" role="status" class="text-sm text-status-done sm:col-span-3">{{ t('voiceLab.settings.saved') }}</p>
      <div class="sm:col-span-3"><button type="submit" :class="BTN_PRIMARY" :disabled="!shiftOk || !rangeOk || busy">{{ t('common.save') }}</button></div>
    </form>
  </section>
</template>
