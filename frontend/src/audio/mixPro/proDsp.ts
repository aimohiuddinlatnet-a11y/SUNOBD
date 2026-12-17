/**
 * Pro mixer DSP kernels (gate/expander, sidechain compressor, look-ahead true-peak limiter, BS.1770 loudness).
 *
 * One source of truth: the kernels are plain ES2019 JavaScript kept in PRO_DSP_SOURCE. The AudioWorklet module is that
 * source plus the processors (proWorkletSource), and the unit tests and the offline loudness analysis evaluate the very
 * same text with `new Function` (loadKernels), so a live render, an offline export render and a test measure one
 * implementation. Nothing here touches the network; the worklet is loaded from a Blob URL (as captureWorklet.ts does).
 */

/** Parameter table of the per-lane dynamics node 'l23-dyn' (k-rate, set from the project's pro-mix state). */
export const DYN_PARAM_DEFS = [
  { name: 'gateOn', def: 0, min: 0, max: 1 },
  { name: 'gateThr', def: -50, min: -90, max: 0 },
  { name: 'gateRatio', def: 4, min: 1, max: 50 },
  { name: 'gateRange', def: 60, min: 0, max: 90 },
  { name: 'gateAtk', def: 1, min: 0.05, max: 200 },
  { name: 'gateHold', def: 20, min: 0, max: 1000 },
  { name: 'gateRel', def: 120, min: 1, max: 4000 },
  { name: 'compOn', def: 0, min: 0, max: 1 },
  { name: 'compThr', def: -24, min: -90, max: 0 },
  { name: 'compRatio', def: 4, min: 1, max: 40 },
  { name: 'compKnee', def: 0, min: 0, max: 30 },
  { name: 'compAtk', def: 10, min: 0.05, max: 300 },
  { name: 'compRel', def: 150, min: 1, max: 4000 },
  { name: 'compMakeup', def: 0, min: -24, max: 36 },
  { name: 'keyExt', def: 0, min: 0, max: 1 },
] as const
export type DynParamName = (typeof DYN_PARAM_DEFS)[number]['name']

/** Parameter table of the master node 'l23-master' (limiter with a ceiling, then the loudness / true-peak meter). */
export const MASTER_PARAM_DEFS = [
  { name: 'limiterOn', def: 0, min: 0, max: 1 },
  { name: 'ceilingDb', def: -1, min: -24, max: 0 },
  { name: 'releaseMs', def: 100, min: 5, max: 2000 },
  { name: 'tpDetect', def: 1, min: 0, max: 1 },
] as const
export type MasterParamName = (typeof MASTER_PARAM_DEFS)[number]['name']

/** Fixed look-ahead of the master limiter, milliseconds (the signal is delayed by this plus 6 samples while it is on). */
export const LIMITER_LOOKAHEAD_MS = 5
/** Samples the true-peak detector looks ahead (half of its 12-tap interpolation filter). */
export const TRUE_PEAK_LOOKAHEAD = 6

/** Frames by which the limiter delays the signal at `sampleRate` while it is enabled. */
export function limiterLatencyFrames(sampleRate: number): number {
  return Math.max(1, Math.round((LIMITER_LOOKAHEAD_MS * sampleRate) / 1000)) + TRUE_PEAK_LOOKAHEAD
}

export const PRO_DSP_SOURCE = String.raw`
'use strict';
var DBF = function (x) { return 20 * Math.log10(Math.max(x, 1e-12)); };
var LIN = function (d) { return Math.pow(10, d / 20); };
var COEF = function (sec, fs) { return sec <= 0 ? 0 : Math.exp(-1 / (sec * fs)); };
var DET_TC = 0.01;
var SINE_PEAK_DB = 3.010299956639812;

/* ---- gate / expander + sidechain compressor ---- */
function DynKernel(fs) {
  this.fs = fs;
  this.p = null;
  this.msG = 0; this.msC = 0;
  this.g = 0;
  this.hold = 0;
  this.gc = 0;
  this.gateMin = 0; this.compMin = 0;
  this.det = COEF(DET_TC, fs);
}
DynKernel.prototype.configure = function (p) { this.p = p; };
DynKernel.prototype.resetMeters = function () { this.gateMin = 0; this.compMin = 0; };
DynKernel.prototype.process = function (iL, iR, kL, kR, oL, oR, n) {
  var p = this.p, fs = this.fs, det = this.det;
  var gateOn = p.gateOn >= 0.5, compOn = p.compOn >= 0.5, keyExt = p.keyExt >= 0.5 && kL !== null;
  var gAtk = COEF(p.gateAtk / 1000, fs), gRel = COEF(p.gateRel / 1000, fs), holdN = Math.round(p.gateHold / 1000 * fs);
  var cAtk = COEF(p.compAtk / 1000, fs), cRel = COEF(p.compRel / 1000, fs);
  var ratioG = Math.max(1, p.gateRatio), ratioC = Math.max(1, p.compRatio), knee = Math.max(0, p.compKnee);
  var makeup = p.compMakeup;
  for (var i = 0; i < n; i++) {
    var l = iL ? iL[i] : 0, r = iR ? iR[i] : l;
    var gDb = 0;
    if (gateOn) {
      var e = Math.max(l * l, r * r);
      this.msG = det * this.msG + (1 - det) * e;
      var lv = DBF(Math.sqrt(this.msG)) + SINE_PEAK_DB;
      var tg = 0;
      if (lv >= p.gateThr) this.hold = holdN;
      else if (this.hold > 0) this.hold--;
      else tg = -Math.min(p.gateRange, (p.gateThr - lv) * (ratioG - 1));
      this.g = tg + (this.g - tg) * (tg > this.g ? gAtk : gRel);
      gDb = this.g;
      if (gDb < this.gateMin) this.gateMin = gDb;
    } else { this.g = 0; this.msG = 0; this.hold = 0; }
    var cDb = 0;
    if (compOn) {
      var sl, sr;
      if (keyExt) { sl = kL[i]; sr = kR ? kR[i] : sl; }
      else { var gl = LIN(gDb); sl = l * gl; sr = r * gl; }
      var ec = Math.max(sl * sl, sr * sr);
      this.msC = det * this.msC + (1 - det) * ec;
      var lc = DBF(Math.sqrt(this.msC)) + SINE_PEAK_DB;
      var over = lc - p.compThr, grt = 0, sl2 = 1 / ratioC - 1;
      if (knee > 0 && 2 * over > -knee && 2 * over < knee) { var q = over + knee / 2; grt = sl2 * q * q / (2 * knee); }
      else if (over > 0 && (knee === 0 || 2 * over >= knee)) grt = sl2 * over;
      this.gc = grt + (this.gc - grt) * (grt < this.gc ? cAtk : cRel);
      cDb = this.gc + makeup;
      if (this.gc < this.compMin) this.compMin = this.gc;
    } else { this.gc = 0; this.msC = 0; }
    var gain = (gDb !== 0 || cDb !== 0) ? LIN(gDb + cDb) : 1;
    oL[i] = l * gain; oR[i] = r * gain;
  }
};

/* ---- 4x true-peak estimate: 12-tap windowed-sinc polyphase interpolator ---- */
var TP_COEF = (function () {
  var out = [];
  for (var ph = 1; ph < 4; ph++) {
    var c = new Float64Array(12), s = 0, j;
    for (j = 0; j < 12; j++) {
      var t = ph / 4 - (j - 5);
      var sinc = t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t);
      var w = 0.42 + 0.5 * Math.cos(Math.PI * t / 6) + 0.08 * Math.cos(2 * Math.PI * t / 6);
      c[j] = sinc * w; s += c[j];
    }
    for (j = 0; j < 12; j++) c[j] /= s;
    out.push(c);
  }
  return out;
})();
function TruePeak() {
  this.h = [new Float64Array(12), new Float64Array(12)];
  this.pos = 0;
  this.max = 0; this.sampleMax = 0;
}
/** Pushes one stereo sample; returns the true-peak estimate of the sample 6 places back (max over its 4 sub-sample positions). */
TruePeak.prototype.push = function (l, r, withTp) {
  var h0 = this.h[0], h1 = this.h[1], pos = this.pos;
  h0[pos] = l; h1[pos] = r;
  this.pos = (pos + 1) % 12;
  var oldest = this.pos; // the slot written 11 pushes ago: x[m-5]
  var mid = (oldest + 5) % 12;
  var peak = Math.max(Math.abs(h0[mid]), Math.abs(h1[mid]));
  if (withTp) {
    for (var ph = 0; ph < 3; ph++) {
      var c = TP_COEF[ph], a = 0, b = 0;
      for (var j = 0; j < 12; j++) { var k = (oldest + j) % 12; a += h0[k] * c[j]; b += h1[k] * c[j]; }
      a = Math.abs(a); b = Math.abs(b);
      if (a > peak) peak = a;
      if (b > peak) peak = b;
    }
  }
  var s = Math.max(Math.abs(l), Math.abs(r));
  if (s > this.sampleMax) this.sampleMax = s;
  if (peak > this.max) this.max = peak;
  return peak;
};
TruePeak.prototype.reset = function () { this.h[0].fill(0); this.h[1].fill(0); this.max = 0; this.sampleMax = 0; };

/* ---- look-ahead limiter with a ceiling: sliding minimum of the required gain, then a box average (the gain at a
   sample never exceeds what that sample needs), then a one-pole release ---- */
function Limiter(fs, lookaheadMs) {
  this.fs = fs;
  this.D = Math.max(1, Math.round(lookaheadMs * fs / 1000));
  this.latency = this.D + 6;
  var N = this.latency + 1;
  this.N = N;
  this.dl = new Float64Array(N); this.dr = new Float64Array(N);
  this.mr = new Float64Array(this.D + 1).fill(1);
  this.qi = new Float64Array(this.D + 2); this.qv = new Float64Array(this.D + 2);
  this.qh = 0; this.qn = 0; this.cnt = 0;
  this.sum = this.D + 1;
  this.pos = 0; this.rpos = 0;
  this.rel = 1;
  this.tp = new TruePeak();
  this.grMin = 1;
}
Limiter.prototype.reset = function () {
  this.dl.fill(0); this.dr.fill(0); this.mr.fill(1); this.qh = 0; this.qn = 0; this.cnt = 0;
  this.sum = this.D + 1; this.rel = 1; this.tp.reset(); this.grMin = 1;
};
Limiter.prototype.process = function (iL, iR, oL, oR, n, ceilDb, releaseMs, withTp) {
  var ceil = LIN(ceilDb), relC = COEF(releaseMs / 1000, this.fs), D1 = this.D + 1, N = this.N;
  for (var i = 0; i < n; i++) {
    var l = iL ? iL[i] : 0, r = iR ? iR[i] : l;
    var pos = this.pos;
    this.dl[pos] = l; this.dr[pos] = r;
    var pk = this.tp.push(l, r, withTp);
    var greq = pk > ceil ? ceil / pk : 1;
    var rp = this.rpos, Q = D1 + 1;
    // sliding minimum over the last D+1 required gains (monotonic queue)
    while (this.qn > 0 && this.qv[(this.qh + this.qn - 1) % Q] >= greq) this.qn--;
    var qt = (this.qh + this.qn) % Q;
    this.qi[qt] = this.cnt; this.qv[qt] = greq; this.qn++;
    while (this.qi[this.qh] <= this.cnt - D1) { this.qh = (this.qh + 1) % Q; this.qn--; }
    this.cnt++;
    var m = this.qv[this.qh];
    if (m > 1) m = 1;
    this.sum += m - this.mr[rp];
    this.mr[rp] = m;
    this.rpos = (rp + 1) % D1;
    var avg = this.sum / D1;
    this.rel = avg < this.rel ? avg : this.rel + (avg - this.rel) * (1 - relC);
    var g = this.rel < avg ? this.rel : avg;
    if (g < this.grMin) this.grMin = g;
    var rd = (pos - this.latency + N) % N;
    oL[i] = this.dl[rd] * g; oR[i] = this.dr[rd] * g;
    this.pos = (pos + 1) % N;
  }
};

/* ---- ITU-R BS.1770-4 / EBU R128 loudness (K-weighting, gated blocks) ---- */
function KWeight(fs) {
  var f0 = 1681.974450955533, G = 3.999843853973347, Q = 0.7071752369554196;
  var K = Math.tan(Math.PI * f0 / fs), Vh = Math.pow(10, G / 20), Vb = Math.pow(Vh, 0.4996667741545416);
  var a0 = 1 + K / Q + K * K;
  this.b = [(Vh + Vb * K / Q + K * K) / a0, 2 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0];
  this.a = [2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0];
  var f1 = 38.13547087602444, Q1 = 0.5003270373238773;
  var K1 = Math.tan(Math.PI * f1 / fs), a01 = 1 + K1 / Q1 + K1 * K1;
  this.b2 = [1, -2, 1];
  this.a2 = [2 * (K1 * K1 - 1) / a01, (1 - K1 / Q1 + K1 * K1) / a01];
  this.s = [0, 0, 0, 0, 0, 0, 0, 0];
}
KWeight.prototype.run = function (x) {
  var s = this.s, y = this.b[0] * x + s[0];
  s[0] = this.b[1] * x - this.a[0] * y + s[1];
  s[1] = this.b[2] * x - this.a[1] * y;
  var z = this.b2[0] * y + s[2];
  s[2] = this.b2[1] * y - this.a2[0] * z + s[3];
  s[3] = this.b2[2] * y - this.a2[1] * z;
  return z;
};
KWeight.prototype.reset = function () { this.s.fill(0); };
var LUFS = function (e) { return e > 0 ? -0.691 + 10 * Math.log10(e) : -Infinity; };
function LoudnessMeter(fs) {
  this.fs = fs;
  this.kl = new KWeight(fs); this.kr = new KWeight(fs);
  this.sub = Math.round(fs * 0.1);
  this.reset();
  this.tp = new TruePeak();
}
LoudnessMeter.prototype.reset = function () {
  this.kl.reset(); this.kr.reset();
  this.acc = 0; this.cnt = 0; this.subs = []; this.blocks = [];
  if (this.tp) this.tp.reset();
  this.momentary = -Infinity; this.shortTerm = -Infinity;
  this.momentaryMax = -Infinity; this.shortTermMax = -Infinity;
};
LoudnessMeter.prototype.process = function (l, r, n) {
  for (var i = 0; i < n; i++) {
    var a = l[i], b = r ? r[i] : a;
    this.tp.push(a, b, true);
    var zl = this.kl.run(a), zr = this.kr.run(b);
    this.acc += zl * zl + zr * zr;
    if (++this.cnt === this.sub) {
      this.subs.push(this.acc / this.sub);
      if (this.subs.length > 30) this.subs.shift();
      this.acc = 0; this.cnt = 0;
      var m = this.subs.length, e4 = 0, j;
      if (m >= 4) {
        for (j = m - 4; j < m; j++) e4 += this.subs[j];
        e4 /= 4;
        this.blocks.push(e4);
        if (this.blocks.length > 200000) this.blocks.shift();
        this.momentary = LUFS(e4);
        if (this.momentary > this.momentaryMax) this.momentaryMax = this.momentary;
      }
      if (m >= 30) {
        var e30 = 0;
        for (j = 0; j < m; j++) e30 += this.subs[j];
        this.shortTerm = LUFS(e30 / 30);
        if (this.shortTerm > this.shortTermMax) this.shortTermMax = this.shortTerm;
      }
    }
  }
};
LoudnessMeter.prototype.integrated = function () {
  var abs = [], i, s = 0;
  for (i = 0; i < this.blocks.length; i++) if (LUFS(this.blocks[i]) > -70) abs.push(this.blocks[i]);
  if (!abs.length) return -Infinity;
  for (i = 0; i < abs.length; i++) s += abs[i];
  var gate = LUFS(s / abs.length) - 10, s2 = 0, c2 = 0;
  for (i = 0; i < abs.length; i++) if (LUFS(abs[i]) > gate) { s2 += abs[i]; c2++; }
  return c2 ? LUFS(s2 / c2) : -Infinity;
};
LoudnessMeter.prototype.truePeakDb = function () { return DBF(this.tp.max); };
LoudnessMeter.prototype.samplePeakDb = function () { return DBF(this.tp.sampleMax); };
/** Measures whole channels: integrated, max momentary / short-term (LUFS), true and sample peak (dB). */
function measureLoudness(chans, fs) {
  var m = new LoudnessMeter(fs), n = chans[0].length, B = 4096;
  for (var o = 0; o < n; o += B) {
    var e = Math.min(n, o + B);
    m.process(chans[0].subarray(o, e), chans.length > 1 ? chans[1].subarray(o, e) : null, e - o);
  }
  return { integrated: m.integrated(), momentaryMax: m.momentaryMax, shortTermMax: m.shortTermMax, truePeak: m.truePeakDb(), samplePeak: m.samplePeakDb() };
}
`

/** The kernels as live objects (tests, offline loudness analysis, anything outside an AudioWorklet). */
export interface DynParams {
  gateOn: number; gateThr: number; gateRatio: number; gateRange: number; gateAtk: number; gateHold: number; gateRel: number
  compOn: number; compThr: number; compRatio: number; compKnee: number; compAtk: number; compRel: number; compMakeup: number; keyExt: number
}
export interface DynKernelApi {
  configure(p: DynParams): void
  resetMeters(): void
  gateMin: number
  compMin: number
  process(iL: Float32Array | null, iR: Float32Array | null, kL: Float32Array | null, kR: Float32Array | null, oL: Float32Array, oR: Float32Array, n: number): void
}
export interface LimiterApi {
  latency: number
  grMin: number
  reset(): void
  process(iL: Float32Array | null, iR: Float32Array | null, oL: Float32Array, oR: Float32Array, n: number, ceilDb: number, releaseMs: number, withTp: boolean): void
}
export interface TruePeakApi {
  max: number
  sampleMax: number
  push(l: number, r: number, withTp: boolean): number
  reset(): void
}
export interface LoudnessMeterApi {
  momentary: number
  shortTerm: number
  momentaryMax: number
  shortTermMax: number
  process(l: Float32Array, r: Float32Array | null, n: number): void
  integrated(): number
  truePeakDb(): number
  samplePeakDb(): number
  reset(): void
}
export interface LoudnessResult { integrated: number; momentaryMax: number; shortTermMax: number; truePeak: number; samplePeak: number }
export interface Kernels {
  DynKernel: new (fs: number) => DynKernelApi
  Limiter: new (fs: number, lookaheadMs: number) => LimiterApi
  TruePeak: new () => TruePeakApi
  LoudnessMeter: new (fs: number) => LoudnessMeterApi
  KWeight: new (fs: number) => { b: number[]; a: number[]; b2: number[]; a2: number[]; run(x: number): number }
  measureLoudness(chans: Float32Array[], fs: number): LoudnessResult
}

let kernelCache: Kernels | null = null
export function loadKernels(): Kernels {
  if (!kernelCache) {
    kernelCache = new Function(`${PRO_DSP_SOURCE}\nreturn { DynKernel: DynKernel, Limiter: Limiter, TruePeak: TruePeak, LoudnessMeter: LoudnessMeter, KWeight: KWeight, measureLoudness: measureLoudness };`)() as Kernels
  }
  return kernelCache
}

/** Offline loudness of rendered channels (the export's integrated LUFS and true peak). */
export function analyzeLoudness(chans: Float32Array[], sampleRate: number): LoudnessResult {
  return loadKernels().measureLoudness(chans, sampleRate)
}

/** The AudioWorklet module: the kernels and the two processors. */
export function proWorkletSource(): string {
  const dyn = JSON.stringify(DYN_PARAM_DEFS)
  const master = JSON.stringify(MASTER_PARAM_DEFS)
  return `${PRO_DSP_SOURCE}
var DYN_DEFS = ${dyn};
var MASTER_DEFS = ${master};
var LA_MS = ${LIMITER_LOOKAHEAD_MS};
var descriptors = function (defs) { return defs.map(function (d) { return { name: d.name, defaultValue: d.def, minValue: d.min, maxValue: d.max, automationRate: 'k-rate' }; }); };
var readParams = function (defs, params) { var p = {}; for (var i = 0; i < defs.length; i++) p[defs[i].name] = params[defs[i].name][0]; return p; };
registerProcessor('l23-dyn', class extends AudioWorkletProcessor {
  static get parameterDescriptors() { return descriptors(DYN_DEFS); }
  constructor() { super(); this.k = new DynKernel(sampleRate); this.t = 0; }
  process(inputs, outputs, params) {
    var out = outputs[0], inp = inputs[0], key = inputs[1], n = out[0].length;
    this.k.configure(readParams(DYN_DEFS, params));
    var iL = inp && inp.length ? inp[0] : null, iR = inp && inp.length > 1 ? inp[1] : iL;
    var kL = key && key.length ? key[0] : null, kR = key && key.length > 1 ? key[1] : kL;
    this.k.process(iL, iR, kL, kR, out[0], out.length > 1 ? out[1] : out[0], n);
    this.t += n;
    if (this.t >= 4800) { this.t = 0; this.port.postMessage({ gate: this.k.gateMin, comp: this.k.compMin }); this.k.resetMeters(); }
    return true;
  }
});
registerProcessor('l23-master', class extends AudioWorkletProcessor {
  static get parameterDescriptors() { return descriptors(MASTER_DEFS); }
  constructor() {
    super();
    this.lim = new Limiter(sampleRate, LA_MS); this.meter = new LoudnessMeter(sampleRate); this.t = 0; this.was = false;
    this.port.onmessage = (e) => { if (e.data && e.data.reset) this.meter.reset(); };
  }
  process(inputs, outputs, params) {
    var out = outputs[0], inp = inputs[0], n = out[0].length, p = readParams(MASTER_DEFS, params);
    var iL = inp && inp.length ? inp[0] : null, iR = inp && inp.length > 1 ? inp[1] : iL;
    var oL = out[0], oR = out.length > 1 ? out[1] : out[0], i;
    if (p.limiterOn >= 0.5) {
      this.lim.process(iL, iR, oL, oR, n, p.ceilingDb, p.releaseMs, p.tpDetect >= 0.5);
      this.was = true;
    } else {
      if (this.was) { this.lim.reset(); this.was = false; }
      for (i = 0; i < n; i++) { oL[i] = iL ? iL[i] : 0; oR[i] = iR ? iR[i] : oL[i]; }
    }
    this.meter.process(oL, oR, n);
    this.t += n;
    if (this.t >= 4800) {
      this.t = 0;
      this.port.postMessage({ m: this.meter.momentary, s: this.meter.shortTerm, i: this.meter.integrated(), tp: this.meter.truePeakDb(), sp: this.meter.samplePeakDb(), gr: DBF(this.lim.grMin) });
      this.lim.grMin = 1;
    }
    return true;
  }
});
`
}
