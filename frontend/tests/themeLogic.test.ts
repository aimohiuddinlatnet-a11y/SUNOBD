// The theme's pure logic: the stored mode read safely, Auto following the system, the header button's cycle.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { DEFAULT_MODE, THEME_CHROME, THEME_MODES, nextMode, normalizeMode, resolveTheme } from '../src/theme/themeLogic.ts'

test('normalizeMode keeps the three modes and falls back to auto for anything else', () => {
  for (const m of THEME_MODES) assert.equal(normalizeMode(m), m)
  for (const bad of [null, undefined, '', 'Dark', 'blue', 1, {}]) assert.equal(normalizeMode(bad), DEFAULT_MODE)
})

test('resolveTheme: an explicit mode ignores the system; auto follows it; unknown system means dark', () => {
  assert.equal(resolveTheme('dark', true), 'dark')
  assert.equal(resolveTheme('light', false), 'light')
  assert.equal(resolveTheme('auto', true), 'light')
  assert.equal(resolveTheme('auto', false), 'dark')
  assert.equal(resolveTheme('auto', null), 'dark')
  assert.equal(resolveTheme('auto', undefined), 'dark')
})

test('nextMode cycles auto, dark, light and back', () => {
  assert.equal(nextMode('auto'), 'dark')
  assert.equal(nextMode('dark'), 'light')
  assert.equal(nextMode('light'), 'auto')
})

test('the browser chrome has a colour for each theme', () => {
  assert.match(THEME_CHROME.dark, /^#[0-9a-f]{6}$/)
  assert.match(THEME_CHROME.light, /^#[0-9a-f]{6}$/)
})
