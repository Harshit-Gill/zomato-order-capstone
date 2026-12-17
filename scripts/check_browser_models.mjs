// Check that dashboard/engine.js reproduces the Python models and retrieval.
// Run from the repository root after scripts/export_browser_models.py:
//     node scripts/check_browser_models.mjs
import fs from "node:fs";
import vm from "node:vm";

const ctx = { console, URL };
ctx.globalThis = ctx;
vm.createContext(ctx);
for (const f of ["dashboard/data.js", "dashboard/models.js", "dashboard/engine.js"])
  vm.runInContext(fs.readFileSync(f, "utf8").replace(/\bwindow\./g, "globalThis."), ctx);
const E = ctx.Engine;
const cases = JSON.parse(fs.readFileSync("dashboard/check_cases.json", "utf8"));

let maxEta = 0, maxCancel = 0;
cases.orders.forEach((o, i) => {
  maxEta = Math.max(maxEta, Math.abs(E.predictEta(o).minutes - cases.eta[i]));
  maxCancel = Math.max(maxCancel, Math.abs(E.predictCancel(o).probability - cases.cancel[i]));
});

let worstSim = 0, rankMismatch = 0;
for (const c of cases.retrieval) {
  const d = E.denseSearch(c.q), b = E.bm25Search(c.q);
  if (d.length !== c.dense.length || b.length !== c.bm25.length) rankMismatch++;
  d.forEach(([id, s], i) => { worstSim = Math.max(worstSim, Math.abs(s - c.dense[i][1])); if (id !== c.dense[i][0] && Math.abs(s - c.dense[i][1]) > 1e-12) rankMismatch++; });
  b.forEach(([id, s], i) => { worstSim = Math.max(worstSim, Math.abs(s - c.bm25[i][1])); if (id !== c.bm25[i][0]) rankMismatch++; });
}
// guardrails against the Part D report's input- and output-guard tables
const D = ctx.DASHBOARD_DATA.D;
const act = (b) => (b ? "block" : "allow");
const guardBad = D.guard_cases.filter((c) => { const r = E.checkInjection(c.msg); return act(r.level1) !== c.l1 || act(r.level2) !== c.l2 || act(r.blocked) !== c.combined; }).length;
const outBad = D.output_guard.filter((c) => E.guardOutput(c.input).text !== c.output).length;
console.log(`Guardrails: ${D.guard_cases.length - guardBad}/${D.guard_cases.length} input-guard rows and ${D.output_guard.length - outBad}/${D.output_guard.length} output-guard rows match the report`);
console.log(`ETA: max |JS - Python| over ${cases.orders.length} test orders = ${maxEta.toExponential(2)} min`);
console.log(`Cancel risk: max |JS - Python| probability = ${maxCancel.toExponential(2)}`);
console.log(`Retrieval (${cases.retrieval.length} questions): max score difference ${worstSim.toExponential(2)}, rank mismatches ${rankMismatch}`);
const ok = maxEta < 1e-6 && maxCancel < 1e-9 && worstSim < 1e-9 && rankMismatch === 0 && guardBad === 0 && outBad === 0;
console.log(ok ? "BROWSER MODELS MATCH PYTHON" : "MISMATCH");
process.exit(ok ? 0 : 1);
