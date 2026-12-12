# VeriModal Deepfake Intelligence (frontend prototype)

A dark, responsive dashboard for a multimodal deepfake-detection research project. It is **frontend only**:
every score, segment and benchmark is predefined demo data, and sign-in is simulated in React state.
No ML backend is needed or included.

Built with React 18, Vite 5, React Router 6 and Lucide React. Plain CSS, no UI framework.

## Run it in VS Code

Requires Node.js 18 or newer.

1. Unzip the folder and open it in VS Code (File > Open Folder).
2. Open the integrated terminal (Ctrl+`) and run:

   ```bash
   npm install
   npm run dev
   ```

3. Open the address it prints, normally <http://localhost:5173>.

Other scripts: `npm run build` (production build into `dist/`) and `npm run preview` (serve that build on port 4173).

## What is where

| Area | Spec item | Files |
| --- | --- | --- |
| Overview | Intro, status, demo badge, CTA, 4 KPI cards, model composition, searchable sample library | `src/pages/Overview.jsx` |
| Video Analysis | Upload (`video/*`), 3 samples, Run Demo Analysis, loading + notifications, metadata, score, report, segments | `src/pages/VideoAnalysis.jsx`, `src/components/analysis/*` |
| Research Benchmarks | Dataset table (AUC, accuracy, pAUC, EER, AP@50), metric definitions, modality ablation | `src/pages/Benchmarks.jsx` |
| Methodology | 4-stage pipeline, prototype disclaimer | `src/pages/Methodology.jsx` |
| Account | Sign in / Sign up toggle, simulated auth, avatar, sign out | `src/pages/Account.jsx`, `src/context/AuthContext.jsx` |
| Global UI | Sidebar with active highlight, mobile drawer, breadcrumbs, footer notice, toasts, dismissible alerts | `src/components/layout/*`, `src/components/ui/*`, `src/context/ToastContext.jsx` |

## Editing the demo data

- **Sample videos and their reports:** `src/data/samples.js` (scores, breakdowns, segments, metadata).
- **Benchmark numbers:** `src/data/benchmarks.js`.
- **Pipeline stages and the labels shown while "analyzing":** `src/data/pipeline.js`.
- **Colours and fonts:** the tokens at the top of `src/styles/tokens.css`.

## Things worth knowing

- **Uploads are not analyzed.** A local file is previewed in the browser and its name, size and (when readable) duration
  are shown. The demo analysis then maps it, deterministically by name and size, to one of the three predefined reports,
  and the report says so. Segment times are scaled to the clip's real length.
- **Placeholder metrics.** AUC and accuracy come from the specification. The pAUC, EER and AP@50 columns are illustrative
  values so the table is complete, and the page says so. Replace them in `src/data/benchmarks.js` when you have real results.
- **AP@50** is defined in the app as average precision of segment localization at 50% overlap. Change the wording in
  `benchmarks.js` if your project defines it differently.
- **Simulated auth.** Accounts exist only in memory. Reloading the page signs you out and forgets new accounts.
  A demo account is pre-registered: `demo@verimodal.dev` / `verimodal123`. Sign-in asks for email and password;
  sign-up collects full name, USN, email and password.
- **Timeline traces are illustrative.** The bars in the forensic timeline are generated from the modality scores and the
  flagged segments (with seeded variation). They show where each signal dips, not measured values.
- **Connecting a real model later:** replace `createReport` in `src/utils/analysis.js` with a call to your API and keep
  the returned object shape.

## Project layout

```
src/
  components/
    analysis/   timeline, report, segments, input panel, progress
    layout/     app shell, sidebar, mobile drawer, top bar, breadcrumbs, footer
    ui/         badges, meters, score ring, alerts, KPI card, avatar
  context/      toast notifications, simulated auth
  data/         samples, benchmarks, pipeline, navigation
  pages/        Overview, VideoAnalysis, Benchmarks, Methodology, Account, NotFound
  styles/       tokens, base, layout, components, analysis, pages
  utils/        formatting helpers, report building
```
