<script setup lang="ts">
// About: the product, its version and the attribution it owes upstream (Remiqora, MIT) and to ACE-Step (MIT).
// It opens from the footer; the third-party notices open from here as well, in the footer's licence list.
import { ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { getAbout, getGpuProbe, type GpuProbe } from '../../api/system'
import HelpModal from './HelpModal.vue'
import pkg from '../../../package.json'

const props = defineProps<{ open: boolean }>()
const emit = defineEmits<{ close: []; notices: [] }>()
const { t, te } = useI18n()

// the installer's GPU verdict, as recorded; null until read, status 'not_probed' when none exists
const probe = ref<GpuProbe | null>(null)
// D-R9-1: the release label ("v0.9.0 Beta") comes from the one source of truth (the desktop package.json, via the backend);
// a plain browser / dev run has none and shows the plain version
const releaseLabel = ref<string | null>(null)
watch(() => props.open, async (on) => {
  if (!on) return
  getAbout().then((a) => { releaseLabel.value = a.release_label || null }, () => { releaseLabel.value = null })
  try { probe.value = await getGpuProbe() } catch { probe.value = null }
}, { immediate: true })
const probed = () => !!probe.value && probe.value.status !== 'not_probed'
const statusLabel = (s: string) => (te(`footer.aboutGpuStatus.${s}`) ? t(`footer.aboutGpuStatus.${s}`) : s)
</script>

<template>
  <HelpModal :open="open" :title="t('footer.aboutTitle')" @close="emit('close')">
    <p class="font-medium text-text">L23 Music Studio <span class="font-normal text-text-dim"><span data-testid="about-version">{{ releaseLabel ?? t('footer.aboutVersion', { version: pkg.version }) }}</span></span></p>
    <p>{{ t('footer.aboutBuiltOn') }}</p>
    <p>{{ t('footer.aboutAce') }}</p>
    <p>{{ t('footer.aboutCopyright') }}</p>
    <p>{{ t('footer.aboutRights') }}</p>
    <p v-if="probe" data-testid="about-gpu">
      <span class="font-medium text-text">{{ t('footer.aboutGpu') }}:</span>
      <template v-if="probed()">
        {{ probe.device || '?' }}<template v-if="probe.vram_mib"> · {{ (probe.vram_mib / 1024).toFixed(1) }} GB</template><template v-if="probe.capability"> · CC {{ probe.capability }}<template v-if="probe.arch"> ({{ probe.arch }})</template></template><template v-if="probe.torch"> · torch {{ probe.torch }}<template v-if="probe.torch_cuda"> / CUDA {{ probe.torch_cuda }}</template></template> · {{ statusLabel(probe.status) }}
      </template>
      <template v-else>{{ t('footer.aboutGpuNotProbed') }}</template>
    </p>
    <p>
      <button type="button" class="text-accent1-text hover:underline" aria-haspopup="dialog" @click="emit('notices')">{{ t('footer.aboutNotices') }}</button>
    </p>
  </HelpModal>
</template>
