<script setup lang="ts">
// Enrolment wizard: 1 who/what/commercial/expiry (records a PENDING consent), 2 a named reviewer decides,
// 3 the profile is created (it starts disabled; the challenge and the reviewer's verification follow in the profile).
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { voiceApi, type Consent, type ConsentKind } from '../../api/voice'
import { describeError, type Shown } from '../../utils/voiceUi'
import ConsentReview from './ConsentReview.vue'
import { BTN, BTN_PRIMARY, CARD, FIELD, LABEL } from '../score/studio/studioUi'

const emit = defineEmits<{ (e: 'created', profileId: string): void; (e: 'cancel'): void }>()
const { t, te } = useI18n()
const PURPOSES = ['render', 'preview', 'training', 'export'] as const
const step = ref(1)
const subject = ref('')
const kind = ref<ConsentKind>('self')
const purposes = ref<string[]>(['preview'])
const allProjects = ref(false)
const projects = ref('')
const commercial = ref(false)
const expiry = ref('')
const docRef = ref('')
const consent = ref<Consent | null>(null)
const name = ref('')
const busy = ref(false)
const err = ref<Shown | null>(null)

const step1Ok = computed(() => subject.value.trim() && purposes.value.length && (allProjects.value || projects.value.trim()))
const approved = computed(() => consent.value?.status === 'approved')
const stepNames = ['voiceLab.wizard.s1', 'voiceLab.wizard.s2', 'voiceLab.wizard.s3']

async function createConsent() {
  busy.value = true
  err.value = null
  try {
    consent.value = await voiceApi.createConsent({
      subject_name: subject.value.trim(), kind: kind.value, allowed_purposes: purposes.value,
      allowed_projects: allProjects.value ? ['*'] : projects.value.split(',').map((s) => s.trim()).filter(Boolean),
      commercial: commercial.value, expires_at: expiry.value ? new Date(expiry.value).toISOString() : null,
      document_ref: docRef.value.trim() || null,
    })
    step.value = 2
  } catch (e) { err.value = describeError(e, t, te) } finally { busy.value = false }
}
function reviewed(c: Consent) { consent.value = c; if (c.status === 'approved') { step.value = 3; if (!name.value) name.value = subject.value } }
async function enroll() {
  busy.value = true
  err.value = null
  try { emit('created', (await voiceApi.enroll(name.value.trim(), subject.value.trim(), consent.value!.id)).id) }
  catch (e) { err.value = describeError(e, t, te) } finally { busy.value = false }
}
</script>

<template>
  <section :class="CARD" aria-labelledby="vl-wz-h">
    <h2 id="vl-wz-h" class="text-base font-semibold">{{ t('voiceLab.wizard.title') }}</h2>
    <ol class="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-sm" :aria-label="t('voiceLab.wizard.steps')">
      <li v-for="(k, i) in stepNames" :key="k" :aria-current="step === i + 1 ? 'step' : undefined" :class="step === i + 1 ? 'font-semibold text-text' : 'text-text-dim'">{{ i + 1 }}. {{ t(k) }}</li>
    </ol>

    <form v-if="step === 1" class="mt-4 space-y-3" @submit.prevent="createConsent">
      <p class="text-sm text-text-dim">{{ t('voiceLab.wizard.s1Intro') }}</p>
      <div>
        <label for="vl-c-subject" :class="LABEL">{{ t('voiceLab.wizard.who') }}</label>
        <input id="vl-c-subject" v-model="subject" required :class="[FIELD, 'mt-1']" autocomplete="off" />
      </div>
      <div>
        <label for="vl-c-kind" :class="LABEL">{{ t('voiceLab.wizard.kind') }}</label>
        <select id="vl-c-kind" v-model="kind" :class="[FIELD, 'mt-1']">
          <option v-for="k in ['self', 'collaborator', 'licensed_dataset']" :key="k" :value="k">{{ t(`voiceLab.kind.${k}`) }}</option>
        </select>
        <p class="mt-1 text-xs text-text-dim">{{ t(`voiceLab.kindHelp.${kind}`) }}</p>
      </div>
      <fieldset>
        <legend :class="LABEL">{{ t('voiceLab.wizard.purposes') }}</legend>
        <div class="mt-1 flex flex-wrap gap-x-4 gap-y-1">
          <label v-for="p in PURPOSES" :key="p" class="flex items-center gap-2 text-sm"><input v-model="purposes" type="checkbox" :value="p" class="h-4 w-4 accent-[var(--color-accent1-strong)]" />{{ t(`voiceLab.purpose.${p}`) }}</label>
        </div>
      </fieldset>
      <div>
        <label class="flex items-center gap-2 text-sm"><input v-model="allProjects" type="checkbox" class="h-4 w-4 accent-[var(--color-accent1-strong)]" />{{ t('voiceLab.wizard.allProjects') }}</label>
        <div v-if="!allProjects" class="mt-2">
          <label for="vl-c-projects" :class="LABEL">{{ t('voiceLab.wizard.projects') }}</label>
          <input id="vl-c-projects" v-model="projects" :class="[FIELD, 'mt-1']" autocomplete="off" />
        </div>
      </div>
      <label class="flex items-center gap-2 text-sm"><input v-model="commercial" type="checkbox" class="h-4 w-4 accent-[var(--color-accent1-strong)]" />{{ t('voiceLab.wizard.commercial') }}</label>
      <div>
        <label for="vl-c-expiry" :class="LABEL">{{ t('voiceLab.wizard.expiry') }}</label>
        <input id="vl-c-expiry" v-model="expiry" type="datetime-local" :class="[FIELD, 'mt-1']" />
        <p class="mt-1 text-xs text-text-dim">{{ t('voiceLab.wizard.expiryHelp') }}</p>
      </div>
      <div>
        <label for="vl-c-doc" :class="LABEL">{{ t('voiceLab.wizard.docRef') }}</label>
        <input id="vl-c-doc" v-model="docRef" :class="[FIELD, 'mt-1']" autocomplete="off" />
      </div>
      <p v-if="err" role="alert" class="text-sm text-status-failed">{{ err.text }} <span class="text-text-dim">{{ err.hint }}</span><code class="ms-1 break-all text-xs text-text-dim">{{ err.code }}</code></p>
      <div class="flex flex-wrap gap-2">
        <button type="submit" :class="BTN_PRIMARY" :disabled="!step1Ok || busy">{{ t('voiceLab.wizard.record') }}</button>
        <button type="button" :class="BTN" @click="emit('cancel')">{{ t('common.cancel') }}</button>
      </div>
    </form>

    <div v-else-if="step === 2 && consent" class="mt-4 space-y-3">
      <p class="text-sm" role="status">{{ t('voiceLab.wizard.consentState', { state: t(`voiceLab.consentStatus.${consent.status}`) }) }}</p>
      <ConsentReview v-if="consent.status === 'pending'" :consent-id="consent.id" :kind="consent.kind" :document-ref="consent.document_ref" id-prefix="vl-wz" @reviewed="reviewed" />
      <p v-else class="text-sm text-status-failed" role="alert">{{ t('voiceLab.wizard.notApproved') }}</p>
      <button type="button" :class="BTN" @click="emit('cancel')">{{ t('common.cancel') }}</button>
    </div>

    <form v-else-if="step === 3" class="mt-4 space-y-3" @submit.prevent="enroll">
      <p class="text-sm" role="status">{{ t('voiceLab.wizard.consentState', { state: t('voiceLab.consentStatus.approved') }) }}</p>
      <div>
        <label for="vl-p-name" :class="LABEL">{{ t('voiceLab.wizard.profileName') }}</label>
        <input id="vl-p-name" v-model="name" required :class="[FIELD, 'mt-1']" autocomplete="off" />
      </div>
      <p class="text-xs text-text-dim">{{ t('voiceLab.wizard.disabledNote') }}</p>
      <p v-if="err" role="alert" class="text-sm text-status-failed">{{ err.text }} <span class="text-text-dim">{{ err.hint }}</span><code class="ms-1 break-all text-xs text-text-dim">{{ err.code }}</code></p>
      <div class="flex flex-wrap gap-2">
        <button type="submit" :class="BTN_PRIMARY" :disabled="!name.trim() || !approved || busy">{{ t('voiceLab.wizard.create') }}</button>
        <button type="button" :class="BTN" @click="emit('cancel')">{{ t('common.cancel') }}</button>
      </div>
    </form>
  </section>
</template>
