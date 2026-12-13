import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { API_BASE, getEvaluation, getHealth } from '../services/api.js';

const BackendContext = createContext(null);

/**
 * Tracks whether the backend is reachable and what it reports about itself
 * (model availability, held-out evaluation). Checked on load, on window focus
 * and on demand: nothing here is assumed or hard-coded.
 */
export function BackendProvider({ children }) {
  const [state, setState] = useState({
    status: 'checking', // checking | online | offline
    health: null,
    evaluation: null,
    error: null,
  });

  const refresh = useCallback(async () => {
    try {
      const health = await getHealth();
      let evaluation = null;
      try {
        evaluation = await getEvaluation();
      } catch {
        // Health is enough to call the backend online; evaluation is optional.
      }
      setState({ status: 'online', health, evaluation, error: null });
    } catch (error) {
      setState({ status: 'offline', health: null, evaluation: null, error: error.message });
    }
  }, []);

  useEffect(() => {
    refresh();
    const onFocus = () => refresh();
    window.addEventListener('focus', onFocus);
    return () => window.removeEventListener('focus', onFocus);
  }, [refresh]);

  const value = useMemo(() => ({ ...state, apiBase: API_BASE, refresh }), [state, refresh]);
  return <BackendContext.Provider value={value}>{children}</BackendContext.Provider>;
}

export function useBackend() {
  const value = useContext(BackendContext);
  if (!value) throw new Error('useBackend must be used inside <BackendProvider>.');
  return value;
}

/** One line + tone describing the visual model, derived only from /api/health. */
export function describeVisualModel(health) {
  const model = health?.visual_model;
  if (!model) return { tone: 'neutral', text: 'Unknown' };
  if (!model.available) return { tone: 'warning', text: 'Visual model unavailable' };
  if (model.mode === 'test-stub') return { tone: 'danger', text: 'Test stub active (not a real model)' };
  if (model.validation === 'validated') return { tone: 'ok', text: 'Visual model loaded, validated' };
  return { tone: 'warning', text: 'Visual model loaded, not validated' };
}
