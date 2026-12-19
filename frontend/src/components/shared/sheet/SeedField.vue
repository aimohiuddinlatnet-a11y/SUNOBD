<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { useI18n } from 'vue-i18n'
import DiceIcon from '../icons/DiceIcon.vue'
import { formatNum } from './num'
import { SEED_MAX, checkSeed, clearSeedKey, markSeed, type SeedReason } from './seedCheck'

/**
 * The seed as a field with its dice: empty is a random seed (the dice pressed), a number is that seed. Two of these
 * show one value (the inspector's "Parameters" row and the sheet's bottom line): the form owns the state and its own
 * rules (clamping, what an emptied field means) in the `update` handler both call.
 * The dice is a toggle: pressed while the seed is random; pressing it with a number set makes the seed random again,
 * pressing it while random brings back the seed the form keeps (`kept`), or the last number this field showed, or a
 * new random one.
 */
const props = defineProps<{ value: number | null; kept?: number | null; id?: string; label: string }>()
const emit = defineEmits<{ update: [v: number | null] }>()
const { t, locale } = useI18n()

const MAX = SEED_MAX
const key = `seed-${Math.random().toString(36).slice(2, 9)}`
const errId = computed(() => `${props.id ?? key}-err`)
/** D-R8-1: an unusable entry stays in the field, flagged; the form's value is not touched and Create is blocked. */
const problem = ref<SeedReason | null>(null)
const message = computed(() => problem.value === null ? '' : t(problem.value === 'whole' ? 'sheet.seedErrWhole' : problem.value === 'number' ? 'sheet.seedErrNumber' : 'sheet.seedErrRange', { max: MAX }))
function flag(reason: SeedReason | null): void {
  problem.value = reason
  markSeed(key, reason, props.id ?? key)
}
onBeforeUnmount(() => clearSeedKey(key))
const shown = computed(() => (props.value == null ? '' : formatNum(props.value, locale.value)))
const random = computed(() => props.value == null)
// what the field shows: the typed entry while it is being typed (Vue sets the DOM value again on every render, so
// the entry is kept here, not only in the DOM), the form's value otherwise
const text = ref(shown.value)
watch(shown, (s) => { text.value = s })
// the last number set, for the dice to bring back
const last = ref<number | null>(props.value)
watch(() => props.value, (v) => { if (v != null) last.value = v })
// the value was set elsewhere (the other seed field, the dice, a reused take): this field shows it, the flag goes
watch(() => props.value, () => { if (problem.value) { flag(null); text.value = shown.value } })

function onInput(e: Event): void {
  // live: the flag follows what is typed, and goes as soon as the entry is usable
  text.value = (e.target as HTMLInputElement).value
  const r = checkSeed(text.value)
  flag(r.ok ? null : r.reason)
}
function onChange(e: Event): void {
  const input = e.target as HTMLInputElement
  const r = checkSeed(input.value)
  if (!r.ok) { flag(r.reason); return }  // nothing is sent and nothing is rewritten: the entry stays to be corrected
  flag(null)
  emit('update', r.value)
  // the form may read it as random: the field shows what it holds
  text.value = shown.value
  input.value = shown.value
}
const field = ref<HTMLInputElement | null>(null)
function dice(): void {
  if (problem.value) { text.value = shown.value; if (field.value) field.value.value = shown.value }  // the unusable entry makes way for the dice's value
  flag(null)
  if (!random.value) { emit('update', null); return }
  const k = props.kept
  emit('update', typeof k === 'number' && Number.isInteger(k) ? k : last.value ?? Math.floor(Math.random() * (MAX + 1)))
}
</script>

<template>
  <span class="flex min-w-0 flex-wrap gap-1.5">
    <input
      :id="id" ref="field" type="text" inputmode="numeric" autocomplete="off" :value="text" :placeholder="t('formMode.params.random')" :aria-label="label"
      :aria-invalid="problem ? 'true' : undefined" :aria-describedby="problem ? errId : undefined"
      class="h-8 w-full min-w-0 flex-1 rounded-lg border bg-panel-2 px-2.5 text-end text-[13.5px] tabular-nums text-text placeholder:text-text-dim/60 focus:border-accent1 focus:outline-1 focus:outline-accent1"
      :class="problem ? 'border-status-failed' : random ? 'border-border' : 'border-accent2/60'" @input="onInput" @change="onChange"
    />
    <button
      type="button" class="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border focus-visible:outline-2 focus-visible:outline-accent1"
      :class="random ? 'border-accent1/60 bg-accent1/15 text-text' : 'border-border text-text-dim hover:text-text'"
      :aria-pressed="random" :title="t('yueGen.randomSeed')" :aria-label="t('yueGen.randomSeed')" @click="dice"
    ><DiceIcon class="h-[18px] w-[18px]" /></button>
    <span v-if="problem" :id="errId" role="alert" class="basis-full text-start text-xs leading-snug text-status-failed">{{ message }}</span>
  </span>
</template>
