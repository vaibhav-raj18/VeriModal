import { useCallback, useEffect, useRef, useState } from 'react';
import {
  cancelAnalysis,
  getAnalysisResult,
  getAnalysisStatus,
  submitAnalysis,
} from '../services/api.js';

const POLL_MIN_MS = 800;
const POLL_MAX_MS = 2000;
const MAX_POLL_FAILURES = 6;

const IDLE = {
  phase: 'idle', // idle | uploading | analyzing | done | failed | cancelled
  uploadPercent: 0,
  status: null, // latest status object from the backend
  result: null, // full analysis result (schema 2.x)
  videoId: null,
  error: null, // { message, code }
  cancelling: false,
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/**
 * Drives one real backend analysis: upload -> poll status -> fetch result.
 * It never invents progress or results; everything shown comes from the API.
 */
export function useAnalysisJob() {
  const [state, setState] = useState(IDLE);
  const run = useRef(0); // incremented to invalidate any in-flight run
  const abort = useRef(null);
  const videoId = useRef(null);
  const active = useRef(false);

  const patch = useCallback((token, changes) => {
    if (run.current === token) setState((current) => ({ ...current, ...changes }));
  }, []);

  const poll = useCallback(
    async (token, id) => {
      let failures = 0;
      let delay = POLL_MIN_MS;
      while (run.current === token) {
        let status;
        try {
          status = await getAnalysisStatus(id);
          failures = 0;
        } catch (error) {
          failures += 1;
          if (failures >= MAX_POLL_FAILURES) {
            patch(token, {
              phase: 'failed',
              error: { message: error.message, code: error.code },
            });
            return;
          }
          await sleep(delay);
          continue;
        }
        if (run.current !== token) return;
        patch(token, { status });

        if (status.state === 'completed') {
          try {
            const result = await getAnalysisResult(id);
            patch(token, { phase: 'done', result });
          } catch (error) {
            patch(token, { phase: 'failed', error: { message: error.message, code: error.code } });
          }
          return;
        }
        if (status.state === 'failed') {
          patch(token, {
            phase: 'failed',
            error: {
              message: (typeof status.error === 'string' ? status.error : status.error?.message) || status.message || 'The analysis failed.',
              code: 'analysis_failed',
            },
          });
          return;
        }
        if (status.state === 'cancelled') {
          patch(token, { phase: 'cancelled' });
          return;
        }
        await sleep(delay);
        delay = Math.min(POLL_MAX_MS, Math.round(delay * 1.25));
      }
    },
    [patch],
  );

  const start = useCallback(
    async (file) => {
      if (active.current) return;
      active.current = true;
      run.current += 1;
      const token = run.current;
      const controller = new AbortController();
      abort.current = controller;
      videoId.current = null;
      setState({ ...IDLE, phase: 'uploading' });

      try {
        const accepted = await submitAnalysis(file, {
          signal: controller.signal,
          onUploadProgress: (percent) => patch(token, { uploadPercent: percent }),
        });
        videoId.current = accepted.video_id;
        patch(token, {
          phase: 'analyzing',
          uploadPercent: 100,
          videoId: accepted.video_id,
          status: accepted.analysis,
        });
        await poll(token, accepted.video_id);
      } catch (error) {
        if (error.code === 'aborted') {
          patch(token, { phase: 'cancelled' });
        } else {
          patch(token, { phase: 'failed', error: { message: error.message, code: error.code } });
        }
      } finally {
        if (run.current === token) active.current = false;
      }
    },
    [patch, poll],
  );

  /** Stop the upload, or ask the backend to stop an analysis that is running. */
  const cancel = useCallback(async () => {
    if (!active.current) return;
    if (!videoId.current) {
      abort.current?.abort(); // still uploading
      return;
    }
    setState((current) => ({ ...current, cancelling: true }));
    try {
      await cancelAnalysis(videoId.current);
    } catch {
      // The poll loop reports the real outcome, including "completed anyway".
    }
  }, []);

  /** Forget the current run (does not delete anything on the server). */
  const reset = useCallback(() => {
    run.current += 1;
    abort.current?.abort();
    active.current = false;
    videoId.current = null;
    setState(IDLE);
  }, []);

  // Leaving the page abandons the run; ask the backend to stop spending CPU on it.
  useEffect(
    () => () => {
      run.current += 1;
      abort.current?.abort();
      if (active.current && videoId.current) cancelAnalysis(videoId.current).catch(() => {});
      active.current = false;
    },
    [],
  );

  return { ...state, start, cancel, reset };
}
