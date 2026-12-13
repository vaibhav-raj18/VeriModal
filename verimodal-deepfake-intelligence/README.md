# VeriModal Deepfake Intelligence (interface)

The React interface for the VeriModal backend. It uploads a video, shows real analysis progress,
and renders the backend's report: assessment, evidence strength, flagged frames with annotated
images and face crops, audio quality, preliminary audio-visual consistency, and technical details.

It contains **no simulated predictions**. If the backend is offline or the visual model or its
checkpoint is missing, the interface says so and does not invent a result. A few *illustrative sample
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

Open <http://localhost:5173>. Other scripts: `npm run build` (output in `dist/`) and `npm run preview` (port 4173).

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
| `src/pages/*`, `src/components/ui/*`, `src/styles/*` | Pages and the original visual design (`report-v2.css` adds the report styles) |
| `src/data/*` | Static copy only: navigation, pipeline stage names, sample library, metric definitions (no numbers) |

## Verification status

The bundle was syntax- and import-checked with esbuild, and the UI was exercised in Chromium against
the real Flask backend using React 19 with stubbed icon/router packages (`npm install` was not
available in the build environment). A real `vite build` and a run with the pinned React 18
dependencies have **not** been done; run `npm run build` once after `npm install` and report any
error. Details: [../docs/TESTING.md](../docs/TESTING.md).
