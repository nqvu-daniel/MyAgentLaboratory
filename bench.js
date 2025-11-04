#!/usr/bin/env node
"use strict";
const { performance } = require("perf_hooks");
const crypto = require("crypto");
const fs = require("fs");

const cfg = JSON.parse(fs.readFileSync("microbench_config.json", "utf8"));
const seed32 = (cfg.seed >>> 0);
const baseMask = 7;

function lcg(seed) {
  let s = seed >>> 0;
  const a = 1664525 >>> 0, c = 1013904223 >>> 0, m = 0x100000000;
  return () => { s = (Math.imul(a, s) + c) >>> 0; return s / m; };
}

const N = 100000;
const rnd = lcg(seed32);
const data = new Float64Array(N);
for (let i = 0; i < N; i++) data[i] = rnd() * 2 - 1;

function work(MASK) {
  let s = 0, t = 0, u = 0;
  for (let i = 0; i < N; i++) {
    let v = data[i];
    if (MASK & 1) { v = (v + 3.123456789) - 3.123456789; t += (v * v - v * v); }
    if (MASK & 2) { if (v > 0) { u += v; u -= v; } }
    if (MASK & 4) { let w = v * 2; w = w / 2; s += (w - v); }
    s += Math.tanh(v);
  }
  return s + t + u;
}

const baseRes = work(baseMask);
const baseHash = crypto.createHash("sha256").update(baseRes.toPrecision(17)).digest("hex");

function validFor(M) {
  const r = work(M);
  const h = crypto.createHash("sha256").update(r.toPrecision(17)).digest("hex");
  return { valid: h === baseHash, hash: h };
}

function runTrial(M, seconds = 1.0) {
  const tEnd = performance.now() + seconds * 1000;
  let iters = 0, acc = 0;
  while (performance.now() < tEnd) { acc += work(M); iters++; }
  return iters / seconds;
}

function median(a) {
  const b = a.slice().sort((x, y) => x - y), n = b.length, m = n >> 1;
  return n % 2 ? b[m] : 0.5 * (b[m - 1] + b[m]);
}
function percentile(a, p) {
  const b = a.slice().sort((x, y) => x - y);
  const idx = (b.length - 1) * p, lo = Math.floor(idx), hi = Math.ceil(idx);
  return lo === hi ? b[lo] : b[lo] + (b[hi] - b[lo]) * (idx - lo);
}
function bootCI(a, B = 2000) {
  const n = a.length, meds = new Array(B);
  for (let b = 0; b < B; b++) {
    const samp = new Array(n);
    for (let i = 0; i < n; i++) samp[i] = a[(Math.random() * n) | 0];
    meds[b] = median(samp);
  }
  return [percentile(meds, 0.025), percentile(meds, 0.975)];
}

function duetMeasure(varMask) {
  const startVar = (seed32 & 1) === 1;
  const seq = [];
  for (let i = 0; i < 9; i++) {
    const m = (i % 2 === 0) ? (startVar ? varMask : baseMask) : (startVar ? baseMask : varMask);
    seq.push(m);
  }
  const opsSeq = seq.map(m => ({ m, ops: runTrial(m, 1.0) }));
  const kept = opsSeq.slice(1, -1);
  const opsBase = kept.filter(x => x.m === baseMask).map(x => x.ops);
  const opsVar = kept.filter(x => x.m === varMask).map(x => x.ops);
  const medBase = median(opsBase), medVar = median(opsVar);
  const ciBase = bootCI(opsBase, 2000), ciVar = bootCI(opsVar, 2000);
  const overlap = !(ciBase[1] < ciVar[0] || ciVar[1] < ciBase[0]);
  const deltaPct = ((medVar - medBase) / medBase) * 100;
  const baseWidthPct = ((ciBase[1] - ciBase[0]) / medBase) * 100;
  const thresh = Math.max(0.75 * baseWidthPct, 1.0);
  let decision = "no change";
  if (!overlap) decision = "definite";
  else if (Math.abs(deltaPct) >= thresh) decision = "potential";
  const pass = (deltaPct < 0) && (decision === "definite" || decision === "potential");
  return { ops_base: opsBase, ops_var: opsVar, median_base: medBase, ci_base: ciBase, median_var: medVar, ci_var: ciVar, delta_pct: deltaPct, decision, pass };
}

const args = process.argv.slice(2);
const mode = args.includes("--search") ? "search" : "mask";
const mi = args.indexOf("--mask");
const maskArg = (mi !== -1 && args[mi + 1]) ? Number(args[mi + 1]) : 3;

if (mode === "search") {
  const order = Array.isArray(cfg.mask_order) ? cfg.mask_order : [0,1,2,3,4,5,6,7];
  let validCount = 0;
  for (const m of order) { if (validFor(m).valid) validCount++; }
  let chosenMask = baseMask, chosenRes = duetMeasure(baseMask);
  for (const m of order) {
    if (m === baseMask) continue;
    const ok = validFor(m).valid;
    if (!ok) continue;
    const R = duetMeasure(m);
    if (R.delta_pct < 0) { chosenMask = m; chosenRes = R; break; }
  }
  const robust_rate = validCount / 8;
  const out = { mask: chosenMask, robust_rate, median_base: chosenRes.median_base, ci_base: chosenRes.ci_base, median_var: chosenRes.median_var, ci_var: chosenRes.ci_var, delta_pct: chosenRes.delta_pct, decision: chosenRes.decision, pass: chosenRes.pass, ops_base: chosenRes.ops_base, ops_var: chosenRes.ops_var };
  console.log(JSON.stringify(out));
} else {
  const m = maskArg;
  const valid = validFor(m).valid;
  const R = duetMeasure(m);
  const out = { mask: m, valid, median_base: R.median_base, ci_base: R.ci_base, median_var: R.median_var, ci_var: R.ci_var, delta_pct: R.delta_pct, decision: R.decision, pass: R.pass, ops_base: R.ops_base, ops_var: R.ops_var };
  console.log(JSON.stringify(out));
}
