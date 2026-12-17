<script setup lang="ts">
// The reviewer's decision on a pending consent. The reviewer is a named person; this is not auto-approved, and
// a collaborator consent cannot be approved without a signed-document reference.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { voiceApi, type Consent, type ConsentKind } from '../../api/voice'
import { describeError, type Shown } from '../../utils/voiceUi'
import { BTN, BTN_PRIMARY, FIELD, LABEL } from '../score/studio/studioUi'

const props = defineProps<{ consentId: string; kind: ConsentKind; idPrefix: string; documentRef?: string | null }>()
const emit = defineEmits<{ (e: 'reviewed', c: Consent): void }>()
const { t, te } = useI18n()
const reviewer = ref('')
const docRef = ref(props.documentRef ?? '')
const busy = ref(false)
const err = ref<Shown | null>(null)
const needsDoc = computed(() => props.kind !== 'self')
const can = computed(() => reviewer.value.trim() && (!needsDoc.value || docRef.value.trim()))

async function decide(decision: 'approve' | 'reject') {
  busy.value = true
  err.value = null
  try { emit('reviewed', await voiceApi.reviewConsent(props.consentId, decision, reviewer.value.trim(), docRef.value.trim() || null)) }
  catch (e) { err.value = describeError(e, t, te) }
  finally { busy.value = false }
}
</script>

<template>
  <div class="space-y-3">
    <p class="text-sm text-text-dim">{{ t('voiceLab.review.intro') }}</p>
    <div>
      <label :for="`${idPrefix}-reviewer`" :class="LABEL">{{ t('voiceLab.review.reviewer') }}</label>
      <input :id="`${idPrefix}-reviewer`" v-model="reviewer" :class="[FIELD, 'mt-1']" autocomplete="off" />
    </div>
    <div>
      <label :for="`${idPrefix}-doc`" :class="LABEL">{{ t(needsDoc ? 'voiceLab.review.docRequired' : 'voiceLab.review.docOptional') }}</label>
      <input :id="`${idPrefix}-doc`" v-model="docRef" :class="[FIELD, 'mt-1']" autocomplete="off" />
    </div>
    <p v-if="err" role="alert" class="text-sm text-status-failed">{{ err.text }} <span class="text-text-dim">{{ err.hint }}</span><code class="ms-1 break-all text-xs text-text-dim">{{ err.code }}</code></p>
    <div class="flex flex-wrap gap-2">
      <button type="button" :class="BTN_PRIMARY" :disabled="!can || busy" @click="decide('approve')">{{ t('voiceLab.review.approve') }}</button>
      <button type="button" :class="BTN" :disabled="!reviewer.trim() || busy" @click="decide('reject')">{{ t('voiceLab.review.reject') }}</button>
    </div>
  </div>
</template>
