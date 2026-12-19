<script setup lang="ts">
// The in-app assistant (STU-034 / STU-035): a chat over the bounded timeline / effect operations of
// audio/mixPro/assistantOps.ts. A request becomes a plan (a dry run on a copy of the project, shown line by line with
// its fingerprint); nothing changes until Confirm; Confirm needs the plan's exact hash and the project to be the one
// the plan was made on; the change is ONE undo step and has its own Undo.
import { nextTick, onBeforeUnmount, reactive, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import { useEditorStore } from '../../stores/editor'
import { assistantDeps } from '../../audio/mixPro/assistantDeps'
import { PlanError, PlanStore, buildPlan, canUndoPlan, cancelPlan, confirmPlan, projectRevision } from '../../audio/mixPro/assistantOps'
import type { Plan } from '../../audio/mixPro/assistantOps'
import { parseChat } from '../../audio/mixPro/chatParse'
import { buildContext, receiveEntry } from '../../audio/mixPro/assistantInbox'
import * as inboxApi from '../../api/assistantInbox'
import { useGenQueueStore } from '../../stores/genQueue'
import { buildGenerateEntry, clipForTake, generateOps, specOf, stateFromJob } from '../../audio/mixPro/generateClip'
import type { Generation } from '../../audio/mixPro/generateClip'

interface Msg {
  id: number
  role: 'user' | 'assistant'
  kind: 'text' | 'plan' | 'problem' | 'applied' | 'noChange' | 'undone' | 'refused' | 'cannotUndo' | 'undoMismatch' | 'cancelled' | 'claudeRefused' | 'rejected'
  text?: string
  params?: Record<string, string | number>
  plan?: Plan
}

const emit = defineEmits<{ close: [] }>()
const { t, te } = useI18n()
const store = useEditorStore()
const plans = new PlanStore()
const msgs = ref<Msg[]>([])
const draft = ref('')
const busy = ref(false)
const list = ref<HTMLElement | null>(null)
let nextId = 1

function push(m: Omit<Msg, 'id'>): Msg {
  const full = { ...m, id: nextId++ }
  msgs.value.push(full)
  void nextTick(() => { if (list.value) list.value.scrollTop = list.value.scrollHeight })
  return full
}

async function send(): Promise<void> {
  const text = draft.value.trim()
  if (!text || busy.value) return
  busy.value = true
  draft.value = ''
  push({ role: 'user', kind: 'text', text })
  try {
    const r = parseChat(text, {
      project: store.project, selectedLaneId: store.selectedLaneId, selectedClipId: store.selectedClipId, newId: () => crypto.randomUUID().replace(/-/g, '').slice(0, 12),
    })
    for (const p of r.problems) push({ role: 'assistant', kind: 'problem', text: p.key, params: p.params })
    if (r.ops.length) {
      try {
        const plan = await buildPlan(store.project, r.ops, assistantDeps)
        plans.add(plan)
        push({ role: 'assistant', kind: 'plan', plan })
      } catch (e) {
        push({ role: 'assistant', kind: 'refused', text: e instanceof PlanError ? e.message : String(e) })
      }
    }
  } finally {
    busy.value = false
  }
}

/** Confirms `planId` with `hash` (the card passes the plan's own hash; a wrong one is refused and nothing changes). */
async function confirm(planId: string, hash: string): Promise<boolean> {
  busy.value = true
  try {
    const { project, plan } = await confirmPlan(plans, planId, hash, store.project, assistantDeps)
    store.project = project
    store.commitSnapshot()
    if (plan.inboxId) void inboxApi.resolvePlan(plan.inboxId, 'applied').catch(() => undefined)
    const gen = generateOps(plan.ops)
    if (gen.length) await startGeneration(plan, gen.map(specOf))
    if (gen.length && plan.afterRevision === plan.revision) push({ role: 'assistant', kind: 'applied', plan, text: 'generating' })
    else if (plan.afterRevision === plan.revision) push({ role: 'assistant', kind: 'noChange' })
    else push({ role: 'assistant', kind: 'applied', plan })
    return true
  } catch (e) {
    push({ role: 'assistant', kind: 'refused', text: e instanceof PlanError ? e.code : 'ERROR', params: { detail: e instanceof Error ? e.message : String(e) } })
    const failed = plans.get(planId)
    if (failed?.inboxId && e instanceof PlanError && failed.state === 'pending' && ['STALE_REVISION', 'EXPIRED', 'INVALID_OP', 'NOT_FOUND', 'CONFLICT', 'LIMIT', 'UNSUPPORTED'].includes(e.code)) {
      failed.state = 'cancelled'
      void inboxApi.resolvePlan(failed.inboxId, e.code === 'STALE_REVISION' ? 'stale' : e.code === 'EXPIRED' ? 'expired' : 'invalid', e.code).catch(() => undefined)
    }
    return false
  } finally {
    busy.value = false
  }
}

// ---- generate_clip (DAW-027 / STU-035): Confirm queues the job on the GPU queue; the finished take is placed as its own undo step ----
const genq = useGenQueueStore()
const gens = reactive<Generation[]>([])
const genNote = (g: Generation): string => {
  const key = `assistantChat.gen.${g.state}`
  return te(key) ? t(key, { prompt: g.spec.prompt, detail: g.detail ?? '' }) : `${g.state}${g.detail ? `: ${g.detail}` : ''}`
}
async function startGeneration(plan: Plan, specs: ReturnType<typeof specOf>[]): Promise<void> {
  for (const spec of specs) {
    try {
      const [job] = await genq.submit('ace_step', [buildGenerateEntry(spec, store.project.bpm)])
      gens.push({ planId: plan.id, spec, jobId: job.id, state: job.status === 'running' ? 'running' : 'queued' })
      genq.acquire()
    } catch (e) {
      // refused by the backend (rights, engine missing, queue full): nothing was queued, nothing is placed
      gens.push({ planId: plan.id, spec, jobId: -1, state: 'refused', detail: e instanceof Error ? e.message : String(e) })
    }
  }
}
async function settleGenerations(): Promise<void> {
  for (const g of gens) {
    if (g.state !== 'queued' && g.state !== 'running') continue
    const job = genq.jobs.find((j) => j.id === g.jobId)
    if (!job) continue
    const r = stateFromJob(job)
    if (r.state !== 'placed' || !r.track) {
      g.state = r.state
      g.detail = r.detail
      if (r.state !== 'queued' && r.state !== 'running') genq.release()
      continue
    }
    const placed = clipForTake(store.project, g.spec, r.track)
    genq.release()
    if ('refused' in placed) {
      g.state = 'refused'
      g.detail = placed.refused
      continue
    }
    store.addClip(g.spec.laneId, placed.clip)
    g.state = 'placed'
    g.placedRevision = await projectRevision(store.project)
  }
}
watch(() => genq.jobs, () => { void settleGenerations() }, { deep: true })
async function cancelGeneration(g: Generation): Promise<void> {
  if (g.state !== 'queued' && g.state !== 'running') return
  await genq.cancel(g.jobId)
}
async function undoGeneration(g: Generation): Promise<void> {
  if (g.state !== 'placed' || g.placedRevision !== (await projectRevision(store.project))) {
    push({ role: 'assistant', kind: 'cannotUndo' })
    return
  }
  store.undo()
  g.state = 'cancelled'
  g.detail = undefined
  push({ role: 'assistant', kind: 'undone' })
}
onBeforeUnmount(() => { for (const g of gens) if (g.state === 'queued' || g.state === 'running') genq.release() })

function cancel(plan: Plan): void {
  cancelPlan(plans, plan.id)
  if (plan.inboxId) void inboxApi.resolvePlan(plan.inboxId, 'rejected', 'the user rejected it').catch(() => undefined)
  push({ role: 'assistant', kind: plan.inboxId ? 'rejected' : 'cancelled' })
}

// ---- plans from the user's own Claude client (off by default; the editor polls only while it is switched on) ----
const acceptClaude = ref(false)
const shareOutline = ref(false)
const seenInbox = new Set<string>()
let timer: ReturnType<typeof setInterval> | null = null
let lastRevision = ''
let pollBusy = false

async function pushContext(force = false): Promise<void> {
  const ctx = await buildContext(store.project, shareOutline.value)
  const key = ctx.revision + (shareOutline.value ? 's' : 'n')
  if (!force && key === lastRevision) return
  await inboxApi.putContext(ctx)
  lastRevision = key
}
async function pollInbox(): Promise<void> {
  if (pollBusy || !acceptClaude.value) return
  pollBusy = true
  try {
    await pushContext()
    const { plans: waiting } = await inboxApi.getInbox()
    for (const entry of waiting) {
      if (seenInbox.has(entry.id)) continue
      seenInbox.add(entry.id)
      const r = await receiveEntry(entry, store.project, assistantDeps)
      if (r.kind === 'plan') {
        plans.add(r.plan)
        push({ role: 'assistant', kind: 'plan', plan: r.plan })
      } else {
        push({ role: 'assistant', kind: 'claudeRefused', text: r.resolution, params: { detail: r.detail } })
        void inboxApi.resolvePlan(entry.id, r.resolution, r.code).catch(() => undefined)
      }
    }
  } catch {
    // the backend is unreachable or the inbox is closed: try again on the next tick
  } finally {
    pollBusy = false
  }
}
watch([acceptClaude, shareOutline], async ([on], [was]) => {
  if (timer) { clearInterval(timer); timer = null }
  if (on) {
    lastRevision = ''
    try { await pushContext(true) } catch { /* retried by the poll */ }
    timer = setInterval(() => { void pollInbox() }, 2000)
    void pollInbox()
  } else if (was) {
    lastRevision = ''
    void inboxApi.putListening(false).catch(() => undefined)
  }
})
onBeforeUnmount(() => {
  if (timer) clearInterval(timer)
  if (acceptClaude.value) void inboxApi.putListening(false).catch(() => undefined)
})

async function undo(plan: Plan): Promise<void> {
  // a generate_clip of this plan: stop the job that has not finished, or take back the clip it placed (its own undo step)
  const mine = gens.filter((g) => g.planId === plan.id)
  for (const g of mine) {
    if (g.state === 'queued' || g.state === 'running') await cancelGeneration(g)
    else if (g.state === 'placed') await undoGeneration(g)
  }
  if (mine.length && plan.afterRevision === plan.revision) {
    // the plan changed nothing else: there is no project step of its own to take back
    plan.state = 'undone'
    return
  }
  if (!(await canUndoPlan(plan, store.project))) {
    push({ role: 'assistant', kind: 'cannotUndo' })
    return
  }
  store.undo()
  if ((await projectRevision(store.project)) === plan.revision) {
    plan.state = 'undone'
    push({ role: 'assistant', kind: 'undone' })
  } else push({ role: 'assistant', kind: 'undoMismatch' })
}

function lineText(op: string, params: Record<string, string | number | boolean>): string {
  // an operation with an on/off switch has one sentence for each state
  const flag = ['muted', 'enabled', 'bypassed'].find((k) => typeof params[k] === 'boolean')
  const key = `assistantChat.op.${op}${flag ? (params[flag] ? '.on' : '.off') : ''}`
  return te(key) ? t(key, params) : `${op} ${Object.entries(params).map(([k, v]) => `${k}=${v}`).join(' ')}`
}
const examples = ['assistantChat.examples.mute', 'assistantChat.examples.duck', 'assistantChat.examples.tempo', 'assistantChat.examples.limiter']
function onKey(e: KeyboardEvent): void {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void send() }
}
defineExpose({ confirm, send, undo, pollInbox, gens, settleGenerations })
</script>

<template>
  <section class="flex max-h-[70svh] w-[22rem] max-w-[92vw] flex-col rounded-xl border border-border/60 bg-panel/95 shadow-xl backdrop-blur-md" role="dialog" :aria-label="t('assistantChat.title')" data-testid="assistant-panel">
    <header class="flex items-center justify-between border-b border-border/50 px-3 py-2">
      <h3 class="text-xs font-semibold text-text">{{ t('assistantChat.title') }}</h3>
      <button type="button" class="rounded px-1.5 text-text-dim hover:bg-panel-2" :aria-label="t('assistantChat.close')" @click="emit('close')">&times;</button>
    </header>
    <div ref="list" class="flex min-h-[8rem] flex-1 flex-col gap-2 overflow-y-auto px-3 py-2 text-xs" aria-live="polite" data-testid="assistant-log">
      <p v-if="!msgs.length" class="text-text-dim">{{ t('assistantChat.intro') }}</p>
      <div v-for="m in msgs" :key="m.id" class="flex flex-col" :class="m.role === 'user' ? 'items-end' : 'items-start'">
        <p v-if="m.role === 'user'" class="max-w-[90%] rounded-lg bg-accent1/15 px-2 py-1 text-text">{{ m.text }}</p>
        <template v-else>
          <p v-if="m.kind === 'problem'" class="max-w-[95%] rounded-lg bg-panel-2 px-2 py-1 text-text-dim" data-testid="assistant-problem">{{ t(`assistantChat.problem.${m.text}`, m.params ?? {}) }}</p>
          <p v-else-if="m.kind === 'refused'" class="max-w-[95%] rounded-lg border border-status-failed/50 px-2 py-1 text-status-failed" role="alert" data-testid="assistant-refused">{{ te(`assistantChat.refused.${m.text}`) ? t(`assistantChat.refused.${m.text}`) : m.text }}</p>
          <p v-else-if="m.kind === 'claudeRefused'" class="max-w-[95%] rounded-lg border border-status-failed/50 px-2 py-1 text-status-failed" role="alert" data-testid="assistant-claude-refused">{{ m.text === 'stale' ? t('assistantChat.claude.refusedStale') : t('assistantChat.claude.refusedInvalid', m.params ?? {}) }}</p>
          <p v-else-if="m.kind === 'applied'" class="max-w-[95%] rounded-lg bg-status-done/10 px-2 py-1 text-status-done" data-testid="assistant-applied">{{ t('assistantChat.msg.applied') }}</p>
          <p v-else-if="m.kind !== 'plan'" class="max-w-[95%] rounded-lg bg-panel-2 px-2 py-1 text-text-dim">{{ t(`assistantChat.msg.${m.kind}`) }}</p>
          <div v-if="m.kind === 'plan' && m.plan" class="w-full rounded-lg border border-border/60 bg-panel-2/70 p-2" data-testid="assistant-plan">
            <p v-if="m.plan.source === 'claude'" class="mb-1 rounded bg-accent1/15 px-1.5 py-0.5 text-[11px] font-medium text-text" data-testid="assistant-from-claude">{{ t('assistantChat.claude.from') }}<template v-if="m.plan.summary"> &mdash; {{ t('assistantChat.claude.summary', { text: m.plan.summary }) }}</template></p>
            <p class="mb-1 font-medium text-text">{{ t('assistantChat.plan.title', { n: m.plan.lines.length }) }}</p>
            <ol class="list-decimal space-y-0.5 pl-4 text-text">
              <li v-for="(l, i) in m.plan.lines" :key="i" data-testid="assistant-plan-line">{{ lineText(l.op, l.params) }}</li>
            </ol>
            <p class="mt-1 font-mono text-[11px] text-text-dim" :title="m.plan.hash">{{ t('assistantChat.plan.fingerprint') }} {{ m.plan.hash.slice(0, 12) }}</p>
            <div class="mt-2 flex items-center gap-2">
              <template v-if="m.plan.state === 'pending'">
                <button type="button" class="accent-gradient rounded px-2 py-1 text-[11px] font-medium text-white disabled:opacity-50" :disabled="busy" data-testid="assistant-confirm" @click="confirm(m.plan.id, m.plan.hash)">{{ t('assistantChat.plan.confirm') }}</button>
                <button type="button" class="rounded border border-border px-2 py-1 text-[11px] text-text-dim hover:bg-panel" data-testid="assistant-cancel" @click="cancel(m.plan)">{{ t('assistantChat.plan.cancel') }}</button>
              </template>
              <template v-else-if="m.plan.state === 'applied'">
                <span class="text-status-done">{{ t('assistantChat.plan.appliedTag') }}</span>
                <button type="button" class="rounded border border-border px-2 py-1 text-[11px] text-text hover:bg-panel" data-testid="assistant-undo" @click="undo(m.plan)">{{ t('assistantChat.plan.undo') }}</button>
              </template>
              <span v-else class="text-text-dim">{{ t(`assistantChat.plan.state.${m.plan.state}`) }}</span>
            </div>
          </div>
        </template>
      </div>
    </div>
    <ul v-if="gens.length" class="space-y-1 border-t border-border/40 px-3 py-1.5 text-[11px]" data-testid="assistant-generations">
      <li v-for="(g, i) in gens" :key="i" class="flex items-center gap-2" :data-testid="`assistant-gen-${g.state}`">
        <span class="min-w-0 flex-1 truncate text-text" :title="g.spec.prompt">{{ genNote(g) }}</span>
        <button v-if="g.state === 'queued' || g.state === 'running'" type="button" class="rounded border border-border px-2 py-0.5 text-text-dim hover:bg-panel-2" data-testid="assistant-gen-cancel" @click="cancelGeneration(g)">{{ t('assistantChat.plan.cancel') }}</button>
        <button v-else-if="g.state === 'placed'" type="button" class="rounded border border-border px-2 py-0.5 text-text hover:bg-panel-2" data-testid="assistant-gen-undo" @click="undoGeneration(g)">{{ t('assistantChat.plan.undo') }}</button>
      </li>
    </ul>
    <details class="border-t border-border/40 px-3 py-1.5 text-[11px] text-text-dim" data-testid="assistant-claude-box">
      <summary class="cursor-pointer select-none text-text">{{ t('assistantChat.claude.title') }} <span class="ml-1" data-testid="assistant-claude-status">{{ acceptClaude ? t('assistantChat.claude.status') : t('assistantChat.claude.statusOff') }}</span></summary>
      <label class="mt-1 flex items-center gap-2 text-text"><input v-model="acceptClaude" type="checkbox" data-testid="assistant-claude-accept" />{{ t('assistantChat.claude.accept') }}</label>
      <p class="mt-0.5">{{ t('assistantChat.claude.acceptHint') }}</p>
      <label class="mt-1 flex items-center gap-2 text-text"><input v-model="shareOutline" type="checkbox" :disabled="!acceptClaude" data-testid="assistant-claude-share" />{{ t('assistantChat.claude.share') }}</label>
      <p class="mt-0.5">{{ t('assistantChat.claude.shareHint') }}</p>
      <p class="mt-1 font-medium text-status-failed" data-testid="assistant-claude-unverified">{{ t('assistantChat.claude.unverified') }}</p>
    </details>
    <div class="flex flex-wrap gap-1 px-3 pb-1">
      <button v-for="k in examples" :key="k" type="button" class="rounded-full border border-border/60 px-2 py-0.5 text-[11px] text-text-dim hover:bg-panel-2" @click="draft = t(k)">{{ t(k) }}</button>
    </div>
    <form class="flex items-end gap-2 border-t border-border/50 p-2" @submit.prevent="send">
      <textarea v-model="draft" rows="2" maxlength="2000" class="min-w-0 flex-1 resize-none rounded border border-border bg-panel-2 px-2 py-1 text-xs text-text" :placeholder="t('assistantChat.placeholder')" :aria-label="t('assistantChat.placeholder')" data-testid="assistant-input" @keydown="onKey"></textarea>
      <button type="submit" class="accent-gradient rounded px-3 py-1.5 text-xs font-medium text-white disabled:opacity-50" :disabled="busy || !draft.trim()" data-testid="assistant-send">{{ t('assistantChat.send') }}</button>
    </form>
    <p class="px-3 pb-2 text-[11px] text-text-dim">{{ t('assistantChat.note') }}</p>
  </section>
</template>
