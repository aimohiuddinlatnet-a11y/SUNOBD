<script setup lang="ts">
// One labelled slider of the pro mixer: `update:modelValue` while it moves, `commit` once on release (one undo step).
const props = defineProps<{
  modelValue: number
  label: string
  min: number
  max: number
  step?: number
  unit?: string
  digits?: number
  disabled?: boolean
}>()
const emit = defineEmits<{ 'update:modelValue': [value: number]; commit: [] }>()
const shown = (): string => `${props.modelValue.toFixed(props.digits ?? 1)}${props.unit ? ' ' + props.unit : ''}`
function onInput(e: Event): void {
  const v = Number((e.target as HTMLInputElement).value)
  if (Number.isFinite(v)) emit('update:modelValue', v)
}
</script>

<template>
  <label class="flex flex-col gap-0.5 text-[11px] text-text-dim">
    <span class="flex items-center justify-between gap-2">
      <span class="truncate">{{ label }}</span>
      <span class="tabular-nums text-text">{{ shown() }}</span>
    </span>
    <input
      type="range"
      class="w-full accent-[var(--color-accent1)]"
      :min="min"
      :max="max"
      :step="step ?? 0.1"
      :value="modelValue"
      :disabled="disabled"
      :aria-label="label"
      @input="onInput"
      @change="emit('commit')"
    />
  </label>
</template>
