<script setup lang="ts">
// "Set up Claude connection (MCP)": the visible entry for what the desktop menu (Help, Ctrl+Shift+M) already does. The button
// calls ONE parameterless desktop bridge function (window.remiqora.setupClaude); the desktop app's main process shows its own
// confirmation dialog, refuses while Offline mode is on, and only answers this window. Nothing typed here is sent to it.
// Not shown in a browser (no bridge): there the setup scripts / docs/MCP_SETUP.md apply.
import { computed, ref } from 'vue'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const bridge = (): Window['remiqora'] => (typeof window === 'undefined' ? undefined : window.remiqora)
const available = computed(() => typeof bridge()?.setupClaude === 'function')
const busy = ref(false)
const note = ref('')
const outcomeKey: Record<string, string> = { done: 'claudeDone', offline: 'claudeOffline', cancelled: 'claudeCancelled', failed: 'claudeFailed' }

async function run(): Promise<void> {
  const fn = bridge()?.setupClaude
  if (!fn || busy.value) return
  busy.value = true
  note.value = ''
  try {
    const r = await fn()
    note.value = r.ok ? t(`systemSettings.${outcomeKey[r.outcome ?? ''] ?? 'claudeOpened'}`) : r.reason === 'busy' ? t('systemSettings.claudeBusy') : t('systemSettings.claudeRefused')
  } catch {
    note.value = t('systemSettings.claudeRefused')
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div v-if="available" class="grid gap-2 py-4 sm:grid-cols-[14rem_minmax(0,1fr)] sm:gap-6" data-testid="claude-connection-row">
    <div>
      <p id="sys-claude" class="text-sm font-medium text-text">{{ t('systemSettings.claudeTitle') }}</p>
      <p id="sys-claude-hint" class="mt-0.5 text-xs leading-relaxed text-text-dim">{{ t('systemSettings.claudeHint') }}</p>
    </div>
    <div class="flex flex-wrap items-center gap-3 self-start">
      <button
        type="button" data-testid="claude-setup-button" aria-describedby="sys-claude-hint" :disabled="busy" :aria-busy="busy"
        class="inline-flex min-h-9 items-center rounded-lg border border-accent1/50 px-3 py-1.5 text-sm font-medium text-accent1-text transition-colors hover:bg-accent1/10 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent1 disabled:cursor-default disabled:opacity-60"
        @click="run"
      >{{ t('systemSettings.claudeButton') }}</button>
      <span role="status" class="text-xs text-text-dim">{{ note }}</span>
    </div>
  </div>
</template>
