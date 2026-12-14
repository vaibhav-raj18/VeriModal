// Static guard: sample/illustrative data must never leak into real analysis results.
//   npm run audit
// It cannot prove the absence of every possible fake, but it fails on the patterns
// that would produce one: random numbers, seeded pseudo-random traces or sample
// data reaching the components that render a real backend result.
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';

const root = new URL('../src/', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1');
const files = [];
(function walk(dir) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path);
    else if (/\.(jsx?|mjs)$/.test(name) && !/\.test\.js$/.test(name)) files.push(path);
  }
})(root);

const rel = (f) => relative(root, f).replace(/\\/g, '/');
const problems = [];

// 1. Only the illustrative timeline may use seeded pseudo-random jitter.
const SEEDED_ALLOWED = new Set(['utils/format.js', 'utils/analysis.js', 'components/analysis/ForensicTimeline.jsx']);
for (const file of files) {
  const source = readFileSync(file, 'utf8');
  const name = rel(file);
  if (/Math\.random|crypto\.getRandomValues/.test(source)) problems.push(`${name}: uses a random number source`);
  if (/\b(mulberry32|hashString)\b/.test(source) && !SEEDED_ALLOWED.has(name)) problems.push(`${name}: uses the seeded pseudo-random helpers`);
}

// 2. Components that render REAL results must not import sample data or the simulated-trace builder.
const REAL_ONLY = ['components/analysis/BackendReport.jsx', 'hooks/useAnalysisJob.js', 'services/api.js', 'context/BackendContext.jsx', 'utils/modelStatus.js'];
for (const name of REAL_ONLY) {
  const source = readFileSync(join(root, name), 'utf8');
  if (/data\/samples|buildTraces|mulberry32|hashString/.test(source)) problems.push(`${name}: imports sample data or simulated traces`);
}

// 3. Pages that show samples must label them.
for (const name of ['pages/VideoAnalysis.jsx', 'pages/Overview.jsx']) {
  const source = readFileSync(join(root, name), 'utf8');
  if (!/[Ii]llustrative/.test(source)) problems.push(`${name}: shows sample data without an "Illustrative" label`);
}

if (problems.length) {
  console.error('audit-no-mock: FAILED');
  for (const p of problems) console.error('  - ' + p);
  process.exit(1);
}
console.log(`audit-no-mock: OK (${files.length} source files checked)`);
