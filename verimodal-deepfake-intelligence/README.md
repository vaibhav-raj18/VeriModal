# VeriModal Deepfake Intelligence (interface)

The React interface for the VeriModal backend. It uploads a video, shows real analysis progress,
and renders the backend's report: assessment, evidence strength, flagged frames with annotated
images and face crops, audio quality, preliminary audio-visual consistency, and technical details.

It contains **no simulated predictions**. If the backend is offline or the visual model or its
checkpoint is missing or not loadable, the interface says so and does not invent a result. When the
backend has run the real checkpoint, the report says which engine produced the score; when the model
is not validated it says so and that the verdict is capped. A few *illustrative sample
reports* remain for design review; they are labelled "Illustrative sample report, not a model result"
wherever they appear.

Built with React 18, Vite 5, React Router 6 and Lucide React; plain CSS.

## Run it

Requires Node.js 18 or newer and the [backend](../VeriModal-Backend/README.md) running on
<http://127.0.0.1:5000>.

```bat
npm install
npm run dev
```

Open <http://localhost:5173>. Other scripts: `npm run build` (output in `dist/`), `npm run preview`
(port 4173), `npm test` (11 unit tests of the model-status wording, no extra packages) and
`npm run audit` (static check that no mock prediction code exists in `src/`).

To point at a different backend, copy `.env.example` to `.env` and set `VITE_API_BASE_URL`
(including the `/api` suffix), then restart `npm run dev`. The backend must list the interface's
origin in `VERIMODAL_CORS_ORIGINS`.

## Pages

| Route | Content |
| --- | --- |
| `/` Overview | Live backend/model status, measured figures (or "Not measured"), sample library |
| `/video-analysis` | Upload, progress with cancel, report tabs (Overview, Frames, Audio and sync, Technical), export JSON, delete uploaded data |
| `/benchmarks` ("Model Evaluation") | Measured results from the backend's evaluation report, or an empty state explaining how to produce one |
| `/methodology` | How the analysis works and what it cannot do |

## Source map

| Path | Role |
| --- | --- |
| `src/services/api.js` | The only module that calls the backend (XHR upload with progress, polling, evidence URLs) |
| `src/hooks/useAnalysisJob.js` | Upload and polling state machine (idle, uploading, analyzing, done, failed, cancelled) |
| `src/context/BackendContext.jsx` | Backend health and evaluation status for every page |
| `src/components/analysis/BackendReport.jsx` | Renders result schema 2.0 |
| `src/components/analysis/AnalysisProgress.jsx` | Real stages, percent, message, cancel |
| `src/utils/modelStatus.js` | Pure functions that turn the backend's model state (missing, incompatible, loading, loaded but unvalidated, test stub, ready) into the wording and tone shown to the user; tested by `modelStatus.test.js` |
| `src/components/ui/ModelStatusBanner.jsx` | Banner on the analysis page showing that wording |
| `scripts/audit-no-mock.mjs` | The static no-mock guard behind `npm run audit` |
| `src/pages/*`, `src/components/ui/*`, `src/styles/*` | Pages and the original visual design (`report-v2.css` adds the report styles) |
| `src/data/*` | Static copy only: navigation, pipeline stage names, sample library, metric definitions (no numbers) |

## Verification status

Be precise about what was and was not run. Full record: [../docs/TESTING.md](../docs/TESTING.md).

| Check | Result |
| --- | --- |
| `npm test` (11 tests) | **PASSED** (11 pass, 0 fail) |
| `npm run audit` | **PASSED** (43 source files checked) |
| React 18 API compatibility scan of `src/` (no React 19-only APIs) | **PASSED** (a text scan, not a build) |
| esbuild syntax and import bundle of `src/main.jsx` | **PASSED** (this is **not** a Vite build) |
| Chromium run against the real Flask backend with the real checkpoint (ONNX engine), using **React 19** and stubbed icon/router packages | **PASSED** for upload, progress, report tabs, deletion, error and offline states and a phone-width layout |
| `npm install` with the pinned React 18 / Vite 5 / Lucide dependencies | **BLOCKED** in the build environment (no network and no npm cache) |
| `npm run build` (real Vite production build with React 18) | **NOT RUN** (blocked by the above). Do not read the esbuild or React 19 checks as a successful production build. |

Run `npm install` then `npm run build` on the laptop and report any error.
