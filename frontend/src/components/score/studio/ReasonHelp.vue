<script setup lang="ts">
// Plain-language help for one backend reason code: a keyboard-operable "what does this mean?" disclosure (the tooltip text is
// also the aria-description) and the suggested action. A code with no help text renders nothing; the code itself is never shown.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { BTN_ICON, LABEL } from './studioUi'

const props = defineProps<{ code: string | null | undefined }>()
const { t, te } = useI18n()
const open = ref(false)
const has = (family: string) => !!props.code && (te(`scoreStudio.hits.${family}.${props.code}`) || te(`scoreStudio.hits.${family}.${props.code}`, 'en'))
const tip = computed(() => (has('reasonTip') ? t(`scoreStudio.hits.reasonTip.${props.code}`) : ''))
const action = computed(() => (has('reasonAction') ? t(`scoreStudio.hits.reasonAction.${props.code}`) : ''))
const uid = `vs-rh-${Math.random().toString(36).slice(2, 8)}`
</script>

<template>
  <span v-if="tip || action" class="contents">
    <button v-if="tip" type="button" :class="[BTN_ICON, 'ms-1 !h-6 !w-6 border border-border !text-text text-xs font-semibold']" :title="tip" :aria-label="t('scoreStudio.hits.whatMeans')" :aria-expanded="open" :aria-controls="uid" data-testid="reason-help-btn" @click="open = !open" @keydown.esc="open = false">?</button>
    <span v-if="tip" :id="uid" class="block text-xs text-text-dim" :hidden="!open" data-testid="reason-tip">{{ tip }}</span>
    <span v-if="action" class="block text-xs" data-testid="reason-action"><span :class="LABEL">{{ t('scoreStudio.hits.actionLabel') }}: </span>{{ action }}</span>
  </span>
</template>
