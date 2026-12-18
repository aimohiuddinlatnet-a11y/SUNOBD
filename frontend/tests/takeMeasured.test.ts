import { test } from 'node:test'
import assert from 'node:assert/strict'
import { takeMeasured } from '../src/utils/takeMeasured.ts'

test('is null without a finished analysis', () => {
    assert.equal(takeMeasured({}), null)
    assert.equal(takeMeasured({ analysis: { status: 'unavailable' } }), null)
})
test('shows tempo with variance, key and meter, marks uncertain figures', () => {
    const m = takeMeasured({ analysis: { status: 'ok',
      tempo: { estimated_bpm: 61, requested_bpm: 120, octave_folded_bpm: 122, variance_bpm: 2, within_tolerance: true },
      key: { estimated: 'C major', requested: 'C major', relation: 'exact', uncertain: true },
      meter: { estimated: '4/4', requested: '4/4' } } })
    assert.equal(m?.text, '~122 BPM (+2) · C major? · 4/4')
    assert.ok(m?.tip.includes('requested 120'))
    assert.ok(m?.tip.includes('uncertain'))
})
test('flags a tempo outside tolerance in the tooltip', () => {
    const m = takeMeasured({ analysis: { status: 'ok', tempo: { estimated_bpm: 90, requested_bpm: 120, octave_folded_bpm: 90, variance_bpm: -30, within_tolerance: false } } })
    assert.equal(m?.text, '~90 BPM (-30)')
    assert.ok(m?.tip.includes('outside tolerance'))
})

test('meter uncertainty shows confidence, reasons and a requested mismatch', () => {
    const m = takeMeasured({ analysis: { status: 'ok', meter: { estimated: '2/4', requested: '3/4', agrees: false, uncertain: true, confidence: 0.61, uncertain_reasons: ['2/4 is commonly a mis-read of 4/4'] } } })
    assert.equal(m?.text, '2/4?')
    assert.ok(m?.tip.includes('confidence 0.61') && m?.tip.includes('mis-read') && m?.tip.includes('does not match'))
})
