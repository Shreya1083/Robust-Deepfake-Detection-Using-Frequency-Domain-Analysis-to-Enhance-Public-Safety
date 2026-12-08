import { useState, useCallback, useEffect } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { detectImage } from '../services/api'
import ForensicAnalysisSections from '../components/ForensicAnalysisSections'
import './ImageDetection.css'

const ACCEPT = '.jpg,.jpeg,.png'
const MAX_MB = 20

export default function ImageDetection() {
  const location = useLocation()
  const preloaded = location.state || {}

  const [file, setFile] = useState(null)
  const [preloadedFileName, setPreloadedFileName] = useState(preloaded.preloadedFileName || null)
  const [preview, setPreview] = useState(preloaded.preloadedPreview || null)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(preloaded.preloadedResult || null)
  const [error, setError] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [showReport, setShowReport] = useState(false)

  useEffect(() => {
    if (location.state?.preloadedResult) {
      setResult(location.state.preloadedResult)
      if (location.state.preloadedPreview) setPreview(location.state.preloadedPreview)
      if (location.state.preloadedFileName) setPreloadedFileName(location.state.preloadedFileName)
      setError(null)
    }
  }, [location.state])

  const handleFile = (f) => {
    if (!f) return
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png']
    if (f.type && !validTypes.includes(f.type.toLowerCase())) {
      setError(`Unsupported file type '${f.type}'. Please upload a JPG or PNG image.`)
      return
    }
    if (f.size === 0) {
      setError('Selected file is empty (0 bytes).')
      return
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setError(`File exceeds maximum size of ${MAX_MB} MB.`)
      return
    }
    setFile(f)
    setPreloadedFileName(null)
    setResult(null)
    setError(null)
    const reader = new FileReader()
    reader.onload = (e) => setPreview(e.target.result)
    reader.readAsDataURL(f)
  }

  const onInputChange = (e) => handleFile(e.target.files[0])

  const onDrop = useCallback((e) => {
    e.preventDefault()
    setDragging(false)
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0])
    }
  }, [])

  const onDragOver = (e) => {
    e.preventDefault()
    setDragging(true)
  }
  const onDragLeave = () => setDragging(false)

  const analyze = async () => {
    if (!file) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const fd = new FormData()
      fd.append('file', file)
      const { data } = await detectImage(fd)
      if (data?.error && !data?.prediction) {
        setError(data.error)
      } else {
        setResult(data)
      }
    } catch (err) {
      const respData = err.response?.data
      let errText = 'Image analysis failed.'
      if (!err.response) {
        errText = 'Cannot reach the VeriFrame backend server. Ensure the FastAPI server is running.'
      } else if (typeof respData?.detail === 'string') {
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
    setFile(null)
    setPreloadedFileName(null)
    setPreview(null)
    setResult(null)
    setError(null)
    setShowReport(false)
  }

  const verdict = result?.prediction
  const isReal = verdict === 'REAL'
  const spatial = result?.spatial_analysis
  const summary = result?.analysis_summary
  const displayName = result?.filename || file?.name || preloadedFileName || 'uploaded_image'

  return (
    <div className="page-container image-detection-page">
      <div className="section-header">
        <span className="badge badge-teal">Forensic Multimodal Inspection</span>
        <h1>Image Deepfake Detection</h1>
        <p>
          Upload an image to perform deep spatial feature analysis with convolutional Grad-CAM heatmaps,
          2D Fast Fourier Transform (FFT) frequency analysis, and Discrete Wavelet Transform (DWT) multi-scale inspection.
        </p>
      </div>

      <div className="detection-layout">
        {/* Upload Panel */}
        <div className="upload-panel">
          <div
            className={`drop-zone card ${dragging ? 'dragging' : ''} ${preview ? 'has-preview' : ''}`}
            onDrop={onDrop}
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
          >
            {preview ? (
              <div className="preview-wrapper">
                <img src={preview} alt="Inspection target" className="preview-img" />
                <div className="preview-meta">
                  <span className="file-name">{file?.name || preloadedFileName || result?.filename}</span>
                  <span className="file-size">{file?.size ? `${(file.size / 1024).toFixed(1)} KB` : 'Ready'}</span>
                </div>
              </div>
            ) : (
              <div className="drop-placeholder">
                <div className="drop-icon">🖼️</div>
                <h3>Drag &amp; drop your image here</h3>
                <p className="text-muted">or click anywhere to browse files</p>
                <div className="upload-chips">
                  <span>JPG</span>
                  <span>JPEG</span>
                  <span>PNG</span>
                  <span>Max {MAX_MB} MB</span>
                </div>
              </div>
            )}
            <input
              type="file"
              accept={ACCEPT}
              className="file-input"
              onChange={onInputChange}
            />
          </div>

          <div className="upload-actions">
            {file && !loading && (
              <button className="btn btn-primary btn-analyze" onClick={analyze}>
                🔍 Run Forensic Analysis
              </button>
            )}
            {loading && (
              <button className="btn btn-primary" disabled>
                <span className="spinner" style={{ width: 18, height: 18, borderWidth: 2 }} />
                Extracting Spatial &amp; Frequency Signals…
              </button>
            )}
            {(file || result) && (
              <button className="btn btn-outline" onClick={reset}>
                ✕ Reset
              </button>
            )}
          </div>

          {error && (
            <div className="alert alert-danger" style={{ marginTop: '1rem' }}>
              ⚠️ {error}
            </div>
          )}

          {/* Quick Guide Card */}
          <div className="card guide-card">
            <h4>💡 How VeriFrame Analyzes Media</h4>
            <ul className="guide-list">
              <li>
                <strong>CNN Spatial Feature Analysis (Grad-CAM):</strong> ResNet18 convolutional layer gradients highlight the facial regions most influential to the model's prediction.
              </li>
              <li>
                <strong>FFT Frequency Analysis:</strong> 2D Fast Fourier Transform uncovers high-frequency energy distribution and synthetic GAN upsampling patterns.
              </li>
              <li>
                <strong>DWT Wavelet Analysis:</strong> 2D Haar wavelets isolate approximation (LL) and directional detail subbands (LH, HL, HH) to inspect multi-scale discontinuities.
              </li>
            </ul>
          </div>
        </div>

        {/* Results Panel */}
        <div className="results-panel">
          {!result && !loading && (
            <div className="card result-placeholder">
              <div className="placeholder-icon">🛡️</div>
              <h3>Awaiting Image Analysis</h3>
              <p>Upload a target image on the left and click "Run Forensic Analysis" to view complete spatial and frequency results.</p>
              <div className="placeholder-tips">
                <span className="tip-item">✓ Spatial ResNet18 CNN inference with layer4 Grad-CAM</span>
                <span className="tip-item">✓ 2D FFT magnitude spectrum &amp; radial frequency profile</span>
                <span className="tip-item">✓ 2D Haar DWT LL, LH, HL, HH subband analysis</span>
                <span className="tip-item">✓ Results securely recorded to detection history</span>
              </div>
            </div>
          )}

          {loading && (
            <div className="card result-placeholder">
              <div className="spinner" style={{ width: 36, height: 36, marginBottom: '1.25rem' }} />
              <h3>Running Forensic Pipeline…</h3>
              <p>Detecting facial landmarks, computing ResNet18 layer4 Grad-CAM gradients, calculating 2D FFT spectrum, and evaluating 2D DWT subbands.</p>
            </div>
          )}

          {result && (
            <>
              <ForensicAnalysisSections
                result={result}
                preview={preview}
                fileName={displayName}
                includeVerdict={true}
              />

              <div className="card action-card" style={{ marginTop: '1.75rem' }}>
                <div className="history-status-line">
                  <span className="text-muted" style={{ fontSize: '0.825rem' }}>
                    History Record:{' '}
                    {result.history_id ? (
                      <strong className="text-success">✓ Saved ({result.history_id})</strong>
                    ) : (
                      <span>Session only (sign in to persist history)</span>
                    )}
<<<<<<< HEAD

                    {dwt.features && (
                      <div className="dwt-metrics-table-wrap">
                        <table className="dwt-table">
                          <thead>
                            <tr>
                              <th>Subband</th>
                              <th>Component Type</th>
                              <th>Energy Ratio</th>
                            </tr>
                          </thead>
                          <tbody>
                            <tr>
                              <td><strong>LL</strong></td>
                              <td>Low-Low (Approximation)</td>
                              <td><span className="text-success">{(((dwt.features.subbands?.LL?.energy_ratio ?? dwt.features.energy_distribution?.ll_ratio ?? dwt.features.ll?.energy_ratio ?? 0) * 100)).toFixed(2)}%</span></td>
                            </tr>
                            <tr>
                              <td><strong>LH</strong></td>
                              <td>Low-High (Horizontal Details)</td>
                              <td><span className="text-accent">{(((dwt.features.subbands?.LH?.energy_ratio ?? dwt.features.energy_distribution?.lh_ratio ?? dwt.features.lh?.energy_ratio ?? 0) * 100)).toFixed(2)}%</span></td>
                            </tr>
                            <tr>
                              <td><strong>HL</strong></td>
                              <td>High-Low (Vertical Details)</td>
                              <td><span className="text-accent">{(((dwt.features.subbands?.HL?.energy_ratio ?? dwt.features.energy_distribution?.hl_ratio ?? dwt.features.hl?.energy_ratio ?? 0) * 100)).toFixed(2)}%</span></td>
                            </tr>
                            <tr>
                              <td><strong>HH</strong></td>
                              <td>High-High (Diagonal Seams)</td>
                              <td><span className="text-danger">{(((dwt.features.subbands?.HH?.energy_ratio ?? dwt.features.energy_distribution?.hh_ratio ?? dwt.features.hh?.energy_ratio ?? 0) * 100)).toFixed(2)}%</span></td>
                            </tr>
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
=======
                  </span>
                  <Link to="/history" className="history-inline-link">
                    View Detection History →
                  </Link>
>>>>>>> 05b1d18ab9d3fea370f3e3147bb71780909cac8c
                </div>
                <div className="action-buttons-grid">
                  <button className="btn btn-primary" onClick={() => setShowReport(true)}>
                    📄 View Complete Forensic Report
                  </button>
                  <Link to="/frequency-analysis" className="btn btn-outline">
                    📡 Open Standalone Frequency Studio
                  </Link>
                </div>
              </div>
            </>
          )}
        </div>
      </div>

      {/* Forensic Report Modal */}
      {showReport && result && (
        <div className="modal-backdrop" onClick={() => setShowReport(false)}>
          <div className="modal-card print-report" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div className="modal-brand">
                <span className="modal-brand-icon">🛡️</span>
                <div>
                  <h3>VeriFrame Forensic Inspection Report</h3>
                  <p className="text-muted" style={{ fontSize: '0.8rem' }}>AI-Powered Deepfake Detection System</p>
                </div>
              </div>
              <button className="modal-close" onClick={() => setShowReport(false)}>✕</button>
            </div>

            <div className="modal-body">
              <div className="report-verdict-banner" style={{
                background: isReal ? 'rgba(16, 185, 129, 0.08)' : 'rgba(239, 68, 68, 0.08)',
                border: `1px solid ${isReal ? 'var(--success)' : 'var(--danger)'}`,
                padding: '1.25rem',
                borderRadius: '8px',
                marginBottom: '1.5rem',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between'
              }}>
                <div>
                  <span style={{ fontSize: '0.85rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-muted)' }}>
                    Primary Determination
                  </span>
                  <div style={{ fontSize: '1.6rem', fontWeight: 800, color: isReal ? 'var(--success)' : 'var(--danger)' }}>
                    {verdict}
                  </div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>Confidence Rating</span>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                    {result.confidence != null ? `${(result.confidence * 100).toFixed(1)}%` : '—'}
                  </div>
                </div>
              </div>

              <div className="report-section">
                <h4>Inspection Metadata</h4>
                <table className="report-table">
                  <tbody>
                    <tr>
                      <td>File Inspected</td>
                      <td><strong>{displayName}</strong></td>
                    </tr>
                    <tr>
                      <td>Spatial Model</td>
                      <td>ResNet18 (PyTorch)</td>
                    </tr>
                    <tr>
                      <td>Inspection Date &amp; Time</td>
                      <td>{new Date().toLocaleString()}</td>
                    </tr>
                    <tr>
                      <td>Record ID</td>
                      <td><code>{result.history_id || 'SESSION-RECORD'}</code></td>
                    </tr>
                    <tr>
                      <td>Salient Region</td>
                      <td>{spatial?.salient_regions || 'Facial contours'}</td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <div className="report-section">
                <h4>Quantitative Classification Probabilities</h4>
                <table className="report-table">
                  <thead>
                    <tr>
                      <th>Class Target</th>
                      <th>Calculated Likelihood</th>
                      <th>Risk Evaluation</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Authentic Content (REAL)</td>
                      <td>{(result.real_prob != null ? (result.real_prob * 100).toFixed(2) : '—')}%</td>
                      <td>
                        <span className={`badge ${result.real_prob > 0.5 ? 'badge-real' : 'badge-neutral'}`}>
                          {result.real_prob > 0.5 ? 'Primary Match' : 'Unmatched'}
                        </span>
                      </td>
                    </tr>
                    <tr>
                      <td>Synthetic / Manipulated (DEEPFAKE)</td>
                      <td>{(result.deepfake_prob != null ? (result.deepfake_prob * 100).toFixed(2) : '—')}%</td>
                      <td>
                        <span className={`badge ${result.deepfake_prob > 0.5 ? 'badge-fake' : 'badge-neutral'}`}>
                          {result.deepfake_prob > 0.5 ? 'Elevated Risk' : 'Low Risk'}
                        </span>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              {summary && (
                <div className="report-section">
                  <h4>Holistic Analytical Summary</h4>
                  <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                    {summary}
                  </p>
                </div>
              )}
            </div>

            <div className="modal-footer">
              <button className="btn btn-primary" onClick={() => window.print()}>
                🖨️ Print / Save PDF
              </button>
              <button className="btn btn-outline" onClick={() => setShowReport(false)}>
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
