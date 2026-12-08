import { useState } from 'react'
import { Link } from 'react-router-dom'
import { detectVideo } from '../services/api'
import {
  VideoIcon,
  SearchIcon,
  AlertTriangleIcon,
  ShieldIcon,
  CheckCircleIcon,
  InfoIcon,
  FileTextIcon,
} from '../components/Icons'
import './ImageDetection.css'
import './VideoDetection.css'

function ProbBar({ label, value, colorVar }) {
  const pct = (value * 100).toFixed(1)
  return (
    <div className="prob-row">
      <div className="prob-label">
        <span className="prob-name">{label}</span>
        <span className="prob-pct">{pct}%</span>
      </div>
      <div className="progress-bar">
        <div
          className="progress-fill"
          style={{ width: `${pct}%`, background: `var(${colorVar})` }}
        />
      </div>
    </div>
  )
}

export default function VideoDetection() {
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [zoomImage, setZoomImage] = useState(null)

  const handleFile = (e) => {
    const f = e.target.files[0]
    if (!f) return
    setFile(f)
    setResult(null)
    setError(null)
    const url = URL.createObjectURL(f)
    setPreviewUrl(url)
  }

  const analyze = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const fd = new FormData()
      fd.append('file', file)
      const { data } = await detectVideo(fd)
      setResult(data)
    } catch (err) {
      const respData = err.response?.data
      let errText = 'Video analysis failed.'
      if (typeof respData?.detail === 'string') {
        errText = respData.detail
      } else if (err.message) {
        errText = err.message
      }
      setError(errText)
    } finally {
      setLoading(false)
    }
  }

  const reset = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl)
    }
    setFile(null)
    setPreviewUrl(null)
    setResult(null)
    setError(null)
    setZoomImage(null)
  }

  const verdict = result?.prediction
  const isReal = verdict === 'REAL'
  const isFake = verdict === 'DEEPFAKE'
  const meta = result?.video_metadata
  const timeline = result?.frame_timeline || []
  const spatial = result?.spatial_analysis
  const freq = result?.frequency_analysis
  const dwt = result?.dwt_analysis
  const subbands = dwt?.features?.subbands

  return (
    <div className="page-container video-detection-page">
      <div className="section-header">
        <span className="badge badge-teal">Temporal &amp; Spatial Inspection</span>
        <h1>Video Deepfake Detection</h1>
        <p>
          Analyze video sequences across uniformly sampled keyframes using ResNet18 spatial inference,
          facial cropping, Grad-CAM saliency, 2D FFT spectral decomposition, and 2D Haar DWT wavelets.
        </p>
      </div>

      <div className="video-layout">
        {/* Upload & Pipeline Overview Column */}
        <div className="video-left-col">
          <div className="card video-upload-card">
            <div className="card-header">
              <h3>Upload Video for Analysis</h3>
              <p className="text-muted">Supported formats: MP4, AVI, MOV, WebM, MKV (Max 100 MB)</p>
            </div>

            <div className="video-dropzone">
              {previewUrl ? (
                <div className="video-player-container">
                  <video src={previewUrl} controls className="video-preview-player" />
                  <div className="video-meta-bar">
                    <span className="video-name">{file?.name}</span>
                    <span className="video-size">{(file?.size / (1024 * 1024)).toFixed(2)} MB</span>
                  </div>
                </div>
              ) : (
                <div className="video-placeholder">
                  <div className="video-icon"><VideoIcon size={36} /></div>
                  <h4>Select or drop a video file</h4>
                  <p className="text-muted">Portrait or interview videos with clear facial visibility work best</p>
                  <div className="upload-chips">
                    <span>MP4</span>
                    <span>AVI</span>
                    <span>MOV</span>
                    <span>WebM</span>
                  </div>
                </div>
              )}
              <input
                type="file"
                accept=".mp4,.avi,.mov,.webm,.mkv"
                className="video-file-input"
                onChange={handleFile}
              />
            </div>

            <div className="video-actions">
              {file && !loading && (
                <button className="btn btn-primary" onClick={analyze} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
                  <SearchIcon size={16} /> Run Video Verification
                </button>
              )}
              {loading && (
                <button className="btn btn-primary" disabled>
                  <span className="spinner" style={{ width: 18, height: 18, borderWidth: 2 }} />
                  Analyzing Video Keyframes…
                </button>
              )}
              {file && (
                <button className="btn btn-outline" onClick={reset}>
                  Clear
                </button>
              )}
            </div>

            {error && (
              <div className="alert alert-danger" style={{ marginTop: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <AlertTriangleIcon size={16} /> <span>{error}</span>
              </div>
            )}
          </div>

          <div className="card video-status-card" style={{ marginTop: '1.5rem' }}>
            <div className="card-header">
              <h3>Temporal Detection Pipeline</h3>
              <p className="text-muted">Multi-stage video verification architecture</p>
            </div>

            <div className="pipeline-steps">
              <div className="pipeline-step">
                <div className="step-num">1</div>
                <div className="step-info">
                  <h4>Uniform Keyframe Extraction</h4>
                  <p>Samples up to 12 evenly spaced keyframes across the video stream.</p>
                </div>
              </div>
              <div className="pipeline-step">
                <div className="step-num">2</div>
                <div className="step-info">
                  <h4>Face Detection &amp; Alignment</h4>
                  <p>Detects and extracts padded facial regions from each sampled frame.</p>
                </div>
              </div>
              <div className="pipeline-step">
                <div className="step-num">3</div>
                <div className="step-info">
                  <h4>Frame-Level Spatial &amp; Spectral Scoring</h4>
                  <p>Evaluates every face frame with ResNet18 and inspects Grad-CAM, FFT, and DWT.</p>
                </div>
              </div>
              <div className="pipeline-step">
                <div className="step-num">4</div>
                <div className="step-info">
                  <h4>Temporal Sequence Aggregation</h4>
                  <p>Aggregates frame-level probabilities against the calibrated threshold to classify the video.</p>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Results Column */}
        <div className="video-results-col">
          {!result && !loading && (
            <div className="card result-placeholder">
              <div className="placeholder-icon"><ShieldIcon size={40} /></div>
              <h3>Awaiting Video Analysis</h3>
              <p>
                Upload a video file on the left and click &ldquo;Run Video Verification&rdquo; to inspect
                keyframe predictions, temporal probability distribution, Grad-CAM heatmaps, and frequency spectra.
              </p>
              <div className="placeholder-tips">
                <span className="tip-item">Multi-frame ResNet18 facial verification</span>
                <span className="tip-item">Keyframe-by-keyframe probability timeline</span>
                <span className="tip-item">Representative frame Grad-CAM, 2D FFT &amp; 2D Haar DWT</span>
                <span className="tip-item">Automatic detection history logging</span>
              </div>
            </div>
          )}

          {loading && (
            <div className="card result-placeholder">
              <div className="spinner" style={{ width: 36, height: 36, marginBottom: '1.25rem' }} />
              <h3>Running Multi-Frame Video Pipeline…</h3>
              <p>Extracting keyframes, detecting faces, scoring temporal frames, and generating Grad-CAM &amp; spectral diagnostics.</p>
            </div>
          )}

          {result && (
            <div className="results-content">
              {/* Primary Determination */}
              <div className={`card verdict-card ${isReal ? 'verdict-real' : isFake ? 'verdict-fake' : ''}`}>
                <div className="verdict-header">
                  <div className="verdict-emoji-badge" style={{ color: isReal ? 'var(--success)' : isFake ? 'var(--danger)' : 'var(--text-muted)' }}>
                    {isReal ? <CheckCircleIcon size={28} /> : isFake ? <AlertTriangleIcon size={28} /> : <InfoIcon size={28} />}
                  </div>
                  <div className="verdict-details">
                    <span className="verdict-title-label">Video Determination ({result.filename})</span>
                    <div className="verdict-badge-row">
                      <span className={`badge ${isReal ? 'badge-real' : isFake ? 'badge-fake' : 'badge-neutral'}`}>
                        {verdict || 'INCONCLUSIVE'}
                      </span>
                      <span className="confidence-text">
                        Confidence: <strong>{result.confidence != null ? `${(result.confidence * 100).toFixed(1)}%` : '—'}</strong>
                      </span>
                    </div>
                  </div>
                </div>

                {result.real_prob != null && (
                  <div className="verdict-probs-wrap">
                    <ProbBar label="Authentic (REAL)" value={result.real_prob} colorVar="--success" />
                    <ProbBar label="Manipulated (DEEPFAKE)" value={result.deepfake_prob} colorVar="--danger" />
                  </div>
                )}

                {meta && (
                  <div className="video-stats-grid">
                    <div className="video-stat-chip">
                      <span className="v-stat-label">Duration / FPS</span>
                      <span className="v-stat-val">{meta.duration_sec}s · {meta.fps} fps</span>
                    </div>
                    <div className="video-stat-chip">
                      <span className="v-stat-label">Resolution</span>
                      <span className="v-stat-val">{meta.width}×{meta.height}</span>
                    </div>
                    <div className="video-stat-chip">
                      <span className="v-stat-label">Faces / Keyframes</span>
                      <span className="v-stat-val">{meta.faces_detected} / {meta.frames_sampled}</span>
                    </div>
                    <div className="video-stat-chip">
                      <span className="v-stat-label">Flagged Frames</span>
                      <span className="v-stat-val">{meta.fake_frames} / {meta.faces_detected || meta.frames_sampled}</span>
                    </div>
                    <div className="video-stat-chip">
                      <span className="v-stat-label">Temporal σ</span>
                      <span className="v-stat-val">{meta.temporal_std}</span>
                    </div>
                    <div className="video-stat-chip">
                      <span className="v-stat-label">Threshold</span>
                      <span className="v-stat-val">{meta.threshold_used}</span>
                    </div>
                  </div>
                )}
              </div>

              {/* Temporal Keyframe Timeline */}
              {timeline.length > 0 && (
                <div className="card forensic-section-card">
                  <div className="section-card-header">
                    <div>
                      <span className="badge badge-teal">Temporal Sequence Analysis</span>
                      <h3>Keyframe-by-Keyframe Timeline ({timeline.length} Frames)</h3>
                    </div>
                    <span className="badge badge-neutral">
                      Rep. Frame #{meta?.representative_frame_idx} ({meta?.representative_timestamp_sec}s)
                    </span>
                  </div>

                  <div className="keyframe-timeline-grid">
                    {timeline.map((kf) => {
                      const kfFake = kf.prediction === 'DEEPFAKE'
                      const isRep = kf.frame_idx === meta?.representative_frame_idx
                      return (
                        <div
                          key={kf.frame_idx}
                          className={`kf-card ${kfFake ? 'kf-fake' : 'kf-real'} ${isRep ? 'kf-rep' : ''}`}
                          onClick={() => kf.thumbnail_b64 && setZoomImage({
                            src: `data:image/jpeg;base64,${kf.thumbnail_b64}`,
                            title: `Frame #${kf.frame_idx} (${kf.timestamp_sec}s) — ${kf.prediction} (${(kf.deepfake_prob * 100).toFixed(1)}% Fake)`,
                          })}
                        >
                          <img
                            src={`data:image/jpeg;base64,${kf.thumbnail_b64}`}
                            alt={`Frame ${kf.frame_idx}`}
                            className="kf-thumb"
                          />
                          <div className="kf-meta">
                            <span className="kf-time">{kf.timestamp_sec}s (#{kf.frame_idx})</span>
                            <span className={`kf-pill ${kfFake ? 'pill-fake' : 'pill-real'}`}>
                              {kfFake ? 'FAKE' : 'REAL'} {(kf.deepfake_prob * 100).toFixed(0)}%
                            </span>
                          </div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )}

              {/* Representative Frame Grad-CAM */}
              {spatial && spatial.status === 'active' && (
                <div className="card forensic-section-card">
                  <div className="section-card-header">
                    <div>
                      <span className="badge badge-teal">Representative Frame Spatial Grad-CAM</span>
                      <h3>CNN Activation Heatmap (Frame #{meta?.representative_frame_idx})</h3>
                    </div>
                    <span className="badge badge-neutral">{spatial.architecture || 'ResNet18'}</span>
                  </div>
                  <p className="section-desc">{spatial.explanation}</p>
                  <div className="visuals-trio-grid" style={{ gridTemplateColumns: '1fr 1fr' }}>
                    <div
                      className="visual-col"
                      onClick={() => spatial.heatmap_b64 && setZoomImage({ src: `data:image/jpeg;base64,${spatial.heatmap_b64}`, title: 'Representative Frame Grad-CAM Heatmap' })}
                    >
                      <span className="visual-caption">1. Grad-CAM Heatmap</span>
                      {spatial.heatmap_b64 && (
                        <img src={`data:image/jpeg;base64,${spatial.heatmap_b64}`} alt="Grad-CAM Heatmap" className="forensic-thumb" />
                      )}
                      <span className="click-to-zoom">Click to enlarge</span>
                    </div>
                    <div
                      className="visual-col"
                      onClick={() => spatial.overlay_b64 && setZoomImage({ src: `data:image/jpeg;base64,${spatial.overlay_b64}`, title: 'Representative Frame Saliency Overlay' })}
                    >
                      <span className="visual-caption">2. Spatial Overlay</span>
                      {spatial.overlay_b64 && (
                        <img src={`data:image/jpeg;base64,${spatial.overlay_b64}`} alt="Grad-CAM Overlay" className="forensic-thumb" />
                      )}
                      <span className="click-to-zoom">Click to enlarge</span>
                    </div>
                  </div>
                </div>
              )}

              {/* Representative Frame FFT & DWT */}
              {(freq?.status === 'active' || dwt?.status === 'active') && (
                <div className="card forensic-section-card">
                  <div className="section-card-header">
                    <div>
                      <span className="badge badge-teal">Frequency &amp; Wavelet Inspection</span>
                      <h3>2D FFT Spectrum &amp; 2D Haar DWT (Frame #{meta?.representative_frame_idx})</h3>
                    </div>
                  </div>
                  <div className="visuals-trio-grid">
                    <div
                      className="visual-col"
                      onClick={() => freq?.magnitude_b64 && setZoomImage({ src: `data:image/jpeg;base64,${freq.magnitude_b64}`, title: 'Log-Magnitude FFT Spectrum' })}
                    >
                      <span className="visual-caption">1. FFT Magnitude (Log)</span>
                      {freq?.magnitude_b64 && (
                        <img src={`data:image/jpeg;base64,${freq.magnitude_b64}`} alt="FFT Magnitude" className="forensic-thumb" />
                      )}
                    </div>
                    <div
                      className="visual-col"
                      onClick={() => freq?.log_spectrum_b64 && setZoomImage({ src: `data:image/jpeg;base64,${freq.log_spectrum_b64}`, title: 'FFT Power Spectrum (JET)' })}
                    >
                      <span className="visual-caption">2. FFT Power (JET)</span>
                      {freq?.log_spectrum_b64 && (
                        <img src={`data:image/jpeg;base64,${freq.log_spectrum_b64}`} alt="FFT Spectrum" className="forensic-thumb" />
                      )}
                    </div>
                    <div
                      className="visual-col"
                      onClick={() => dwt?.subbands_b64 && setZoomImage({ src: `data:image/jpeg;base64,${dwt.subbands_b64}`, title: '2D Haar DWT Subbands (LL, LH, HL, HH)' })}
                    >
                      <span className="visual-caption">3. DWT Subbands</span>
                      {dwt?.subbands_b64 && (
                        <img src={`data:image/jpeg;base64,${dwt.subbands_b64}`} alt="DWT Subbands" className="forensic-thumb" />
                      )}
                    </div>
                  </div>

                  {freq?.metrics && (
                    <div className="metrics-chip-row" style={{ marginTop: '1rem' }}>
                      <div className="metric-chip">
                        <span className="m-label">FFT Low Energy</span>
                        <span className="m-val text-success">{freq.metrics.low_energy_pct}%</span>
                      </div>
                      <div className="metric-chip">
                        <span className="m-label">FFT High Energy</span>
                        <span className="m-val text-danger">{freq.metrics.high_energy_pct}%</span>
                      </div>
                      {subbands && (
                        <div className="metric-chip">
                          <span className="m-label">DWT LL Approx</span>
                          <span className="m-val text-accent">{(subbands.LL.energy_ratio * 100).toFixed(2)}%</span>
                        </div>
                      )}
                      {subbands && (
                        <div className="metric-chip">
                          <span className="m-label">DWT HH Diagonal</span>
                          <span className="m-val text-danger">{(subbands.HH.energy_ratio * 100).toFixed(3)}%</span>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {/* Holistic Analysis Summary */}
              {result.analysis_summary && (
                <div className="card summary-card">
                  <div className="summary-card-header">
                    <span className="summary-icon"><FileTextIcon size={20} /></span>
                    <div>
                      <h4>Multi-Frame Forensic Summary</h4>
                      <p className="text-muted" style={{ fontSize: '0.8rem', margin: 0 }}>
                        Temporal aggregation + spatial + frequency findings
                      </p>
                    </div>
                  </div>
                  <div className="summary-body">
                    <p className="summary-text">{result.analysis_summary}</p>
                    <div style={{ marginTop: '0.75rem' }}>
                      <Link to="/history" style={{ color: 'var(--accent)', fontWeight: 600, fontSize: '0.85rem' }}>
                        View saved entry in Detection History →
                      </Link>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Image Zoom Modal */}
      {zoomImage && (
        <div className="modal-backdrop" onClick={() => setZoomImage(null)}>
          <div className="zoom-modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h4>{zoomImage.title}</h4>
              <button className="modal-close" onClick={() => setZoomImage(null)}>✕</button>
            </div>
            <div className="zoom-modal-body">
              <img src={zoomImage.src} alt={zoomImage.title} className="zoom-large-img" />
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
