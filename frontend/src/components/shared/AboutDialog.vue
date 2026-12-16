<script setup lang="ts">
// About: the product, its version and the attribution it owes upstream (Remiqora, MIT) and to ACE-Step (MIT).
// It opens from the footer; the third-party notices open from here as well, in the footer's licence list.
import { useI18n } from 'vue-i18n'
import HelpModal from './HelpModal.vue'
import pkg from '../../../package.json'

defineProps<{ open: boolean }>()
const emit = defineEmits<{ close: []; notices: [] }>()
const { t } = useI18n()
</script>

<template>
  <HelpModal :open="open" :title="t('footer.aboutTitle')" @close="emit('close')">
    <p class="font-medium text-text">L23 Music Studio <span class="font-normal text-text-dim">{{ t('footer.aboutVersion', { version: pkg.version }) }}</span></p>
    <p>{{ t('footer.aboutBuiltOn') }}</p>
    <p>{{ t('footer.aboutAce') }}</p>
    <p>{{ t('footer.aboutCopyright') }}</p>
    <p>{{ t('footer.aboutRights') }}</p>
    <p>
      <button type="button" class="text-accent1-text hover:underline" aria-haspopup="dialog" @click="emit('notices')">{{ t('footer.aboutNotices') }}</button>
    </p>
  </HelpModal>
</template>
