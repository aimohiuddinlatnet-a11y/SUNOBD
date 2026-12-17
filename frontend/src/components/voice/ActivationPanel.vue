<script setup lang="ts">
// Reviewer verification state and activation. Three things must be true before a profile can be used: the consent is
// approved, the live challenge was recorded and verified by a named reviewer, and a reviewer activates the profile.
// The backend decides; this panel only shows the state and sends the reviewer's decision.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { voiceApi, type Consent, type ProfileDetail } from '../../api/voice'
import { describeError, type Shown } from '../../utils/voiceUi'
import ConsentReview from './ConsentReview.vue'
import { BTN, BTN_PRIMARY, CARD, FIELD, LABEL } from '../score/studio/studioUi'

const props = defineProps<{ profile: ProfileDetail; challengeAssetId: string | null }>()
const emit = defineEmits<{ (e: 'changed'): void }>()
const { t, te } = useI18n()
const reviewer = ref('')
const busy = ref(false)
const err = ref<Shown | null>(null)
const previewUrl = ref('')

const consentStatus = computed(() => props.profile.consent?.status ?? 'unknown')
const consentKind = computed(() => props.profile.consent?.kind ?? 'self')
const recorded = computed(() => [...props.profile.challenges].reverse().find((c) => c.status === 'recorded') ?? null)
const verified = computed(() => props.profile.challenges.find((c) => c.status === 'verified') ?? null)
const rejected = computed(() => props.profile.challenges.some((c) => c.status === 'rejected'))
const active = computed(() => props.profile.status === 'active')
const checks = computed(() => [
  { k: 'consent', ok: consentStatus.value === 'approved', state: t(`voiceLab.consentStatus.${consentStatus.value}`, consentStatus.value) },
  { k: 'challenge', ok: !!verified.value, state: verified.value ? t('voiceLab.act.verifiedBy', { who: verified.value.verified_by ?? '?' }) : recorded.value ? t('voiceLab.act.awaitingReview') : rejected.value ? t('voiceLab.act.rejected') : t('voiceLab.act.notRecorded') },
  { k: 'active', ok: active.value, state: t(`voiceLab.profileStatus.${props.profile.status}`, props.profile.status) },
])

async function run(fn: () => Promise<unknown>) {
  busy.value = true
  err.value = null
  try { await fn(); emit('changed') } catch (e) { err.value = describeError(e, t, te) } finally { busy.value = false }
}
const verify = (d: 'verify' | 'reject') => run(() => voiceApi.reviewChallenge(recorded.value!.id, d, reviewer.value.trim()))
const activate = () => run(() => voiceApi.activate(props.profile.id, reviewer.value.trim()))
async function preview() {
  err.value = null
  try { if (previewUrl.value) URL.revokeObjectURL(previewUrl.value); previewUrl.value = await voiceApi.assetAudioUrl(props.profile.id, props.challengeAssetId!) }
  catch (e) { err.value = describeError(e, t, te) }
}
function consentReviewed(_c: Consent) { emit('changed') }
</script>

<template>
  <section :class="CARD" aria-labelledby="vl-act-h">
    <h2 id="vl-act-h" class="text-base font-semibold">{{ t('voiceLab.act.title') }}</h2>
    <ul class="mt-2 space-y-1 text-sm" data-testid="activation-checks">
      <li v-for="c in checks" :key="c.k" class="flex flex-wrap gap-x-2">
        <span :class="c.ok ? 'text-status-done' : 'text-status-queued'" aria-hidden="true">{{ c.ok ? '[x]' : '[ ]' }}</span>
        <span class="font-medium">{{ t(`voiceLab.act.check.${c.k}`) }}</span>
        <span class="text-text-dim">{{ c.state }}</span>
      </li>
    </ul>

    <div v-if="consentStatus === 'pending' && profile.consent" class="mt-4 border-t border-border pt-3">
      <h3 class="text-sm font-semibold">{{ t('voiceLab.act.reviewConsent') }}</h3>
      <ConsentReview :consent-id="profile.consent.id" :kind="consentKind" id-prefix="vl-act" class="mt-2" @reviewed="consentReviewed" />
    </div>

    <div v-if="!active && consentStatus === 'approved'" class="mt-4 space-y-3 border-t border-border pt-3">
      <div>
        <label for="vl-act-reviewer" :class="LABEL">{{ t('voiceLab.review.reviewer') }}</label>
        <input id="vl-act-reviewer" v-model="reviewer" :class="[FIELD, 'mt-1']" autocomplete="off" />
      </div>
      <div v-if="recorded" class="space-y-2">
        <p class="text-sm">{{ t('voiceLab.act.listen') }}</p>
        <button v-if="challengeAssetId" type="button" :class="BTN" @click="preview">{{ t('voiceLab.act.loadPreview') }}</button>
        <audio v-if="previewUrl" :src="previewUrl" controls class="w-full" :aria-label="t('voiceLab.act.previewLabel')" />
        <div class="flex flex-wrap gap-2">
          <button type="button" :class="BTN_PRIMARY" :disabled="!reviewer.trim() || busy" @click="verify('verify')">{{ t('voiceLab.act.verify') }}</button>
          <button type="button" :class="BTN" :disabled="!reviewer.trim() || busy" @click="verify('reject')">{{ t('voiceLab.review.reject') }}</button>
        </div>
      </div>
      <p v-else-if="!verified" class="text-sm text-text-dim">{{ t('voiceLab.act.needChallenge') }}</p>
      <button v-if="verified" type="button" :class="BTN_PRIMARY" :disabled="!reviewer.trim() || busy" @click="activate">{{ t('voiceLab.act.activate') }}</button>
    </div>
    <p v-if="err" role="alert" class="mt-3 text-sm text-status-failed">{{ err.text }} <span class="text-text-dim">{{ err.hint }}</span><code class="ms-1 break-all text-xs text-text-dim">{{ err.code }}</code></p>
  </section>
</template>
