/**
 * Client for the VeriModal Flask backend.
 *
 * The base URL comes from VITE_API_BASE_URL (see .env.example) and falls back
 * to the backend's default local address. Nothing in this file produces or
 * alters analysis results: it only transports what the backend returns.
 */

const DEFAULT_API_BASE = 'http://127.0.0.1:5000/api';

export const API_BASE = String(import.meta.env?.VITE_API_BASE_URL || DEFAULT_API_BASE).replace(/\/+$/, '');

export class ApiError extends Error {
  constructor(message, { status = 0, code = 'error' } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
  }
}

const networkError = () =>
  new ApiError(
    `Cannot reach the VeriModal backend at ${API_BASE}. Start it with run_backend.bat (Windows) or python app.py, then try again.`,
    { code: 'network' },
  );

async function parseBody(response) {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

async function request(path, { method = 'GET', body, signal } = {}) {
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method,
      signal,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch (error) {
    if (error?.name === 'AbortError') throw new ApiError('The request was cancelled.', { code: 'aborted' });
    throw networkError();
  }

  const payload = await parseBody(response);
  if (!response.ok || (payload && payload.status === 'error')) {
    throw new ApiError(payload?.message || `The backend returned HTTP ${response.status}.`, {
      status: response.status,
      code: payload?.code || 'http_error',
    });
  }
  return payload;
}

/** URL of an annotated frame image produced by the analysis. */
export const evidenceFrameUrl = (videoId, filename) =>
  `${API_BASE}/evidence/${encodeURIComponent(videoId)}/frame/${encodeURIComponent(filename)}`;

/** URL of a face crop image produced by the analysis. */
export const evidenceCropUrl = (videoId, filename) =>
  `${API_BASE}/evidence/${encodeURIComponent(videoId)}/crop/${encodeURIComponent(filename)}`;

export const getHealth = (options) => request('/health', options);

export async function getEvaluation(options) {
  const payload = await request('/evaluation', options);
  return payload.data;
}

/**
 * Upload a video and start its analysis in one request.
 * Uses XMLHttpRequest because fetch cannot report upload progress.
 * Resolves with the backend's "accepted" payload (includes video_id).
 */
export function submitAnalysis(file, { onUploadProgress = () => {}, signal } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/analyze`);
    xhr.responseType = 'json';

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        onUploadProgress(Math.min(100, Math.round((event.loaded / event.total) * 100)));
      }
    };
    xhr.onload = () => {
      const payload = xhr.response;
      if (xhr.status >= 200 && xhr.status < 300 && payload?.video_id) {
        onUploadProgress(100);
        resolve(payload);
      } else {
        reject(
          new ApiError(payload?.message || `Upload failed (HTTP ${xhr.status}).`, {
            status: xhr.status,
            code: payload?.code || 'http_error',
          }),
        );
      }
    };
    xhr.onerror = () => reject(networkError());
    xhr.ontimeout = () => reject(new ApiError('The upload timed out.', { code: 'timeout' }));
    xhr.onabort = () => reject(new ApiError('The upload was cancelled.', { code: 'aborted' }));

    if (signal) {
      if (signal.aborted) {
        reject(new ApiError('The upload was cancelled.', { code: 'aborted' }));
        return;
      }
      signal.addEventListener('abort', () => xhr.abort(), { once: true });
    }

    const form = new FormData();
    form.append('video', file);
    xhr.send(form);
  });
}

export async function getAnalysisStatus(videoId, options) {
  const payload = await request(`/analysis/${encodeURIComponent(videoId)}/status`, options);
  return payload.data;
}

export async function getAnalysisResult(videoId, options) {
  const payload = await request(`/analysis/${encodeURIComponent(videoId)}/result`, options);
  return payload.data;
}

export const cancelAnalysis = (videoId) =>
  request(`/analysis/${encodeURIComponent(videoId)}/cancel`, { method: 'POST' });

/** Delete the uploaded video and everything generated from it. */
export const deleteAnalysis = (videoId) =>
  request(`/analysis/${encodeURIComponent(videoId)}`, { method: 'DELETE' });
