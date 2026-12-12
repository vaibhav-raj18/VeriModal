
const API_BASE = 'http://127.0.0.1:5000/api';
// Get the URL of an annotated frame from the backend.
export function getAnnotatedFrameUrl(videoId, filename) {
  return `${API_BASE}/video-frame/${videoId}/${filename}`;
}

// Upload the selected video to the Flask backend.
export async function uploadVideo(file) {
  const formData = new FormData();
  formData.append('video', file);

  const response = await fetch(`${API_BASE}/upload-video`, {
    method: 'POST',
    body: formData,
  });

  const result = await response.json();

  if (!response.ok || result.status !== 'success') {
    throw new Error(result.message || 'Video upload failed.');
  }

  return result;
}

// Run an individual processing step using the video ID.
export async function processVideoStep(endpoint, videoId) {
  const response = await fetch(`${API_BASE}/${endpoint}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ video_id: videoId }),
  });

  const result = await response.json();

  if (!response.ok || result.status !== 'success') {
    throw new Error(result.message || `${endpoint} failed.`);
  }

  return result.data;
}


export async function analyzeUploadedVideo(file, onProgress = () => {}) {
  // 1. Upload video
  onProgress('Uploading video...');
  const upload = await uploadVideo(file);
  const videoId = upload.video_id;

  // 2. Inspect video and extract frames
  onProgress('Inspecting video...');
  const inspection = await processVideoStep('inspect-video', videoId);

  // 3. Detect faces
  onProgress('Detecting faces...');
  const faces = await processVideoStep('detect-faces', videoId);

  // 4. Run Xception deepfake classification
  onProgress('Running Xception deepfake classification...');
  const classification = await processVideoStep(
    'classify-video',
    videoId
  );

  // 5. Extract and analyze visual features
  onProgress('Analyzing visual features...');
  const visual = await processVideoStep('analyze-visual', videoId);

  // 6. Extract audio and analyze it
  let audio = null;
  let audioFeatures = null;
  let audioQuality = null;
  let audioError = null;

  try {
    onProgress('Extracting audio...');
    audio = await processVideoStep('extract-audio', videoId);

    onProgress('Analyzing audio features...');
    audioFeatures = await processVideoStep(
      'extract-audio-features',
      videoId
    );

    onProgress('Analyzing audio quality...');
    audioQuality = await processVideoStep(
      'analyze-audio-quality',
      videoId
    );
  } catch (error) {
    audioError = error.message;
  }

  return {
    upload,
    videoId,
    inspection,
    faces,
    classification,
    visual,
    audio,
    audioFeatures,
    audioQuality,
    audioError,
  };
}
