import { defineStore } from 'pinia'
import type { StyleConditioning } from '../utils/styleConditioning'

/** The style conditioning the person applied in the Create page's style panel; the queue adds it to the next jobs. */
export const useStyleConditioningStore = defineStore('styleConditioning', {
  state: () => ({ applied: null as StyleConditioning | null }),
  actions: {
    set(c: StyleConditioning | null): void { this.applied = c },
    clear(): void { this.applied = null },
  },
})
