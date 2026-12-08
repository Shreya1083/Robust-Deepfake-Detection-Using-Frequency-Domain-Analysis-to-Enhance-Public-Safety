import { useState } from 'react'
import { CheckCircleIcon, AlertTriangleIcon, InfoIcon, FileTextIcon } from './Icons'
import '../pages/ImageDetection.css'

export function ProbBar({ label, value, colorVar }) {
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

export function RadialChart({ spectrum }) {
  if (!spectrum || spectrum.length === 0) return null
  const W = 360
  const H = 130
  const N = spectrum.length
  const pts = spectrum
    .map((v, i) => {
      const x = (i / Math.max(N - 1, 1)) * W
      const y = H - v * (H - 15) - 8
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')

  return (
    <div className="radial-chart-container">
      <div className="chart-header">
        <span className="chart-title">Azimuthally Averaged Radial Power Spectrum (64 Frequency Bins)</span>
        <span className="chart-subtitle">Energy decay from DC Center (0) to Nyquist Frequency (64)</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height="130" className="chart-svg">
        <defs>
          <linearGradient id="radialSpecGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#10b981" />
            <stop offset="35%" stopColor="#0d9488" />
            <stop offset="100%" stopColor="#ef4444" />
          </linearGradient>
        </defs>
        {[0.25, 0.5, 0.75].map((v) => (
          <line
            key={v}
            x1="0"
            y1={H - v * (H - 15) - 8}
            x2={W}
            y2={H - v * (H - 15) - 8}
            stroke="var(--border)"
            strokeWidth="1"
            strokeDasharray="4,4"
          />
        ))}
        <polyline points={pts} fill="none" stroke="url(#radialSpecGrad)" strokeWidth="2.5" />
        <line x1={W * 0.10} y1="0" x2={W * 0.10} y2={H} stroke="var(--border)" strokeWidth="1" strokeDasharray="2,3" />
        <line x1={W * 0.40} y1="0" x2={W * 0.40} y2={H} stroke="var(--border)" strokeWidth="1" strokeDasharray="2,3" />
        <text x="6" y={H - 4} fontSize="9" fill="var(--success)" fontWeight="700">LOW (0-10%)</text>
        <text x={W * 0.15} y={H - 4} fontSize="9" fill="var(--accent)" fontWeight="700">MID (10-40%)</text>
        <text x={W * 0.55} y={H - 4} fontSize="9" fill="var(--danger)" fontWeight="700">HIGH (40-100%)</text>
      </svg>
      <div className="chart-legend-row">
        <span className="text-success">← Low Freq (Global Illumination)</span>
        <span className="text-accent">Mid Freq (Facial Texture)</span>
        <span className="text-danger">High Freq (Edges &amp; GAN Grids) →</span>
      </div>
    </div>
  )
}

export default function ForensicAnalysisSections({
  result,
  preview,
  fileName,
  includeVerdict = true,
}) {
  const [zoomImage, setZoomImage] = useState(null)

  if (!result) return null

  const verdict = result?.prediction
  const isReal = verdict === 'REAL'
  const isFake = verdict === 'DEEPFAKE'

  const spatial = result?.spatial_analysis
  const freq = result?.frequency_analysis
  const dwt = result?.dwt_analysis
  const summary = result?.analysis_summary

  const analyzedSrc = result?.analyzed_image_b64
    ? `data:image/jpeg;base64,${result.analyzed_image_b64}`
    : result?.cropped_face_b64
    ? `data:image/jpeg;base64,${result.cropped_face_b64}`
    : preview

  const fftInputSrc = freq?.original_b64
    ? `data:image/jpeg;base64,${freq.original_b64}`
    : analyzedSrc

  const dwtSubbands = dwt?.features?.subbands || {}
  const dwtDist = dwt?.features?.energy_distribution || {}
  const getSubbandRatioPct = (key, distKey) => {
    const ratio = dwtSubbands[key]?.energy_ratio ?? dwtDist[distKey]
    return typeof ratio === 'number' ? `${(ratio * 100).toFixed(2)}%` : '—'
  }

  const dwtCards = [
    {
      key: 'LL',
      distKey: 'll_ratio',
      title: 'LL – Approximation',
      desc: 'Low-frequency structural approximation capturing global facial lighting and contours.',
      b64: dwt?.ll_b64,
      colorClass: 'text-success',
    },
    {
      key: 'LH',
      distKey: 'lh_ratio',
      title: 'LH – Horizontal Detail',
      desc: 'Horizontal high-frequency edges capturing row-wise interpolation and seam transitions.',
      b64: dwt?.lh_b64,
      colorClass: 'text-accent',
    },
    {
      key: 'HL',
      distKey: 'hl_ratio',
      title: 'HL – Vertical Detail',
      desc: 'Vertical high-frequency edges highlighting column-wise blending boundaries.',
      b64: dwt?.hl_b64,
      colorClass: 'text-accent',
    },
    {
      key: 'HH',
      distKey: 'hh_ratio',
      title: 'HH – Diagonal Detail',
      desc: 'Diagonal fine-detail coefficients sensitive to GAN upsampling grids and compression noise.',
      b64: dwt?.hh_b64,
      colorClass: 'text-danger',
    },
  ]

  const targetName = result.filename || fileName || 'image'

  return (
    <>
      <div className="results-content">
        {/* 1 & 2. DETECTION RESULT + REAL/FAKE PROBABILITIES */}
        {includeVerdict && (
          <div className={`card verdict-card ${isReal ? 'verdict-real' : isFake ? 'verdict-fake' : ''}`}>
            <div className="verdict-header">
              <div className="verdict-emoji-badge" style={{ color: isReal ? 'var(--success)' : isFake ? 'var(--danger)' : 'var(--text-muted)' }}>
                {isReal ? <CheckCircleIcon size={28} /> : isFake ? <AlertTriangleIcon size={28} /> : <InfoIcon size={28} />}
              </div>
              <div className="verdict-details">
                <span className="verdict-title-label">Detection Result</span>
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

            {result.real_prob != null && result.deepfake_prob != null && (
              <div className="verdict-probs-wrap">
                <ProbBar label="Authentic (REAL)" value={result.real_prob} colorVar="--success" />
                <ProbBar label="Manipulated (DEEPFAKE)" value={result.deepfake_prob} colorVar="--danger" />
              </div>
            )}
          </div>
        )}

        {/* 3. UPLOADED IMAGE PREVIEW */}
        <div className="card forensic-section-card">
          <div className="section-card-header">
            <div>
              <span className="badge badge-teal">Input Inspection Target</span>
              <h3>Uploaded Image Preview</h3>
            </div>
            <span className={`badge ${result.face_detected ? 'badge-real' : 'badge-neutral'}`}>
              {result.face_detected ? 'Face Detected' : 'Full Frame Fallback'}
            </span>
          </div>

          <div className="uploaded-preview-grid">
            <div
              className="visual-col"
              onClick={() => (preview || analyzedSrc) && setZoomImage({ src: preview || analyzedSrc, title: `Uploaded Image (${targetName})` })}
            >
              <span className="visual-caption">Uploaded Original Image</span>
              {preview || analyzedSrc ? (
                <img src={preview || analyzedSrc} alt="Uploaded target" className="forensic-thumb" />
              ) : (
                <div className="thumb-placeholder">Preview Unavailable</div>
              )}
              <span className="click-to-zoom">Click to enlarge</span>
            </div>

            <div
              className="visual-col"
              onClick={() => analyzedSrc && setZoomImage({ src: analyzedSrc, title: result.face_detected ? 'Extracted Face Crop (224×224)' : 'Analyzed Full Frame' })}
            >
              <span className="visual-caption">
                {result.face_detected ? 'Extracted Face Region' : 'Analyzed Frame (No Face Crop)'}
              </span>
              {analyzedSrc ? (
                <img src={analyzedSrc} alt="Analyzed region" className="forensic-thumb" />
              ) : (
                <div className="thumb-placeholder">Image Unavailable</div>
              )}
              <span className="click-to-zoom">Click to enlarge</span>
            </div>
          </div>

          <p className="section-desc" style={{ marginBottom: 0 }}>
            {result.face_detected
              ? `Face bounding region detected and cropped from "${targetName}" for CNN, FFT, and DWT inspection.`
              : `No distinct frontal face bounding box was detected in "${targetName}"; the full image frame was analyzed across CNN, FFT, and DWT branches.`}
          </p>
        </div>

        {/* 4. CNN SPATIAL FEATURE ANALYSIS */}
        <div className="card forensic-section-card">
          <div className="section-card-header">
            <div>
              <span className="badge badge-teal">ResNet18 + Grad-CAM</span>
              <h3>CNN Spatial Feature Analysis</h3>
            </div>
            <span className="badge badge-neutral">{spatial?.architecture || 'ResNet18'}</span>
          </div>

          {spatial && spatial.status === 'active' ? (
            <>
              <p className="section-desc">
                {spatial.explanation || 'Grad-CAM highlights facial regions that contributed most strongly to the CNN prediction.'}
              </p>

              <div className="visuals-trio-grid">
                <div className="visual-col" onClick={() => analyzedSrc && setZoomImage({ src: analyzedSrc, title: 'CNN Analyzed Input' })}>
                  <span className="visual-caption">1. Analyzed Input</span>
                  {analyzedSrc ? (
                    <img src={analyzedSrc} alt="Analyzed Input" className="forensic-thumb" />
                  ) : (
                    <div className="thumb-placeholder">Input Unavailable</div>
                  )}
                  <span className="click-to-zoom">Click to enlarge</span>
                </div>

                <div className="visual-col" onClick={() => spatial.heatmap_b64 && setZoomImage({ src: `data:image/jpeg;base64,${spatial.heatmap_b64}`, title: 'Grad-CAM Activation Heatmap' })}>
                  <span className="visual-caption">2. Grad-CAM Heatmap</span>
                  {spatial.heatmap_b64 ? (
                    <img
                      src={`data:image/jpeg;base64,${spatial.heatmap_b64}`}
                      alt="Grad-CAM Heatmap"
                      className="forensic-thumb"
                    />
                  ) : (
                    <div className="thumb-placeholder">Heatmap Unavailable</div>
                  )}
                  <span className="click-to-zoom">Click to enlarge</span>
                </div>

                <div className="visual-col" onClick={() => spatial.overlay_b64 && setZoomImage({ src: `data:image/jpeg;base64,${spatial.overlay_b64}`, title: 'Grad-CAM Saliency Overlay' })}>
                  <span className="visual-caption">3. Heatmap Overlay</span>
                  {spatial.overlay_b64 ? (
                    <img
                      src={`data:image/jpeg;base64,${spatial.overlay_b64}`}
                      alt="Heatmap Overlay"
                      className="forensic-thumb"
                    />
                  ) : (
                    <div className="thumb-placeholder">Overlay Unavailable</div>
                  )}
                  <span className="click-to-zoom">Click to enlarge</span>
                </div>
              </div>

              <div className="spatial-specs-grid">
                <div className="spec-item">
                  <span className="spec-label">Target Layer</span>
                  <span className="spec-val">{spatial.target_layer || 'layer4 (Conv2d, 512 channels, 7×7)'}</span>
                </div>
                <div className="spec-item">
                  <span className="spec-label">Status</span>
                  <span className="spec-val text-success">● Active (Gradient Attribution)</span>
                </div>
                <div className="spec-item">
                  <span className="spec-label">Influential Regions</span>
                  <span className="spec-val text-accent">{spatial.salient_regions || 'Facial contours'}</span>
                </div>
              </div>

              <p className="analysis-disclaimer">
                Note: The Grad-CAM heatmap visualizes the spatial regions that influenced the CNN model's prediction; it is an interpretability cue rather than standalone proof of authenticity or manipulation.
              </p>
            </>
          ) : (
            <div className="alert alert-danger" style={{ marginTop: '0.5rem' }}>
              {spatial?.error || 'CNN spatial Grad-CAM analysis could not be generated for this image.'}
            </div>
          )}
        </div>

        {/* 5. FFT FREQUENCY ANALYSIS */}
        <div className="card forensic-section-card">
          <div className="section-card-header">
            <div>
              <span className="badge badge-teal">2D Fast Fourier Transform</span>
              <h3>FFT Frequency Analysis</h3>
            </div>
            <span className="badge badge-neutral">2D FFT Spectrum</span>
          </div>

          {freq && freq.status === 'active' ? (
            <>
              <p className="section-desc">
                {freq.explanation || '2D FFT decomposes the uploaded image into spatial frequencies to inspect low, mid, and high-frequency energy distributions.'}
              </p>

              <div className="visuals-trio-grid">
                <div className="visual-col" onClick={() => fftInputSrc && setZoomImage({ src: fftInputSrc, title: 'FFT Input Image (Grayscale)' })}>
                  <span className="visual-caption">1. Original / Grayscale Input</span>
                  {fftInputSrc ? (
                    <img src={fftInputSrc} alt="FFT Input" className="forensic-thumb" />
                  ) : (
                    <div className="thumb-placeholder">Input Unavailable</div>
                  )}
                  <span className="click-to-zoom">Click to enlarge</span>
                </div>

                <div className="visual-col" onClick={() => freq.magnitude_b64 && setZoomImage({ src: `data:image/jpeg;base64,${freq.magnitude_b64}`, title: 'FFT Magnitude Spectrum (Log BONE)' })}>
                  <span className="visual-caption">2. FFT Magnitude Spectrum</span>
                  {freq.magnitude_b64 ? (
                    <img src={`data:image/jpeg;base64,${freq.magnitude_b64}`} alt="Magnitude Spectrum" className="forensic-thumb" />
                  ) : (
                    <div className="thumb-placeholder">Spectrum Unavailable</div>
                  )}
                  <span className="click-to-zoom">Click to enlarge</span>
                </div>

                <div className="visual-col" onClick={() => freq.log_spectrum_b64 && setZoomImage({ src: `data:image/jpeg;base64,${freq.log_spectrum_b64}`, title: 'Colorized Power Spectrum (JET)' })}>
                  <span className="visual-caption">3. Power Spectrum (JET)</span>
                  {freq.log_spectrum_b64 ? (
                    <img src={`data:image/jpeg;base64,${freq.log_spectrum_b64}`} alt="Colorized Spectrum" className="forensic-thumb" />
                  ) : (
                    <div className="thumb-placeholder">Spectrum Unavailable</div>
                  )}
                  <span className="click-to-zoom">Click to enlarge</span>
                </div>
              </div>

              {freq.metrics && (
                <div className="fft-metrics-container">
                  <div className="metrics-chip-row">
                    <div className="metric-chip">
                      <span className="m-label">Low-Freq Energy (0–10%)</span>
                      <span className="m-val text-success">{freq.metrics.low_energy_pct}%</span>
                      <span className="m-sub">Frac: {freq.metrics.low_energy} • Global illumination</span>
                    </div>
                    <div className="metric-chip">
                      <span className="m-label">Mid-Freq Energy (10–40%)</span>
                      <span className="m-val text-accent">{freq.metrics.mid_energy_pct}%</span>
                      <span className="m-sub">Frac: {freq.metrics.mid_energy} • Facial texture</span>
                    </div>
                    <div className="metric-chip">
                      <span className="m-label">High-Freq Energy (40–100%)</span>
                      <span className="m-val text-danger">{freq.metrics.high_energy_pct}%</span>
                      <span className="m-sub">Frac: {freq.metrics.high_energy} • Edges &amp; GAN grids</span>
                    </div>
                    <div className="metric-chip">
                      <span className="m-label">High-Freq Energy Ratio</span>
                      <span className="m-val">{freq.metrics.high_energy_ratio}</span>
                      <span className="m-sub">High / total band energy</span>
                    </div>
                  </div>

                  <div className="metrics-chip-row metrics-chip-row-secondary">
                    <div className="metric-chip">
                      <span className="m-label">Mean Log-Magnitude</span>
                      <span className="m-val">{freq.metrics.mean_magnitude}</span>
                    </div>
                    <div className="metric-chip">
                      <span className="m-label">Std Log-Magnitude</span>
                      <span className="m-val">{freq.metrics.std_magnitude}</span>
                    </div>
                    <div className="metric-chip">
                      <span className="m-label">Spectral Entropy</span>
                      <span className="m-val">{freq.metrics.spectral_entropy}</span>
                    </div>
                    <div className="metric-chip">
                      <span className="m-label">Feature Vector Dim</span>
                      <span className="m-val">{freq.metrics.feature_dim || 70}</span>
                    </div>
                  </div>

                  {(freq.metrics.radial_spectrum || freq.radial_profile) && (
                    <RadialChart spectrum={freq.metrics.radial_spectrum || freq.radial_profile} />
                  )}
                </div>
              )}
            </>
          ) : (
            <div className="alert alert-danger" style={{ marginTop: '0.5rem' }}>
              {freq?.error || 'FFT frequency analysis could not be generated for this image.'}
            </div>
          )}
        </div>

        {/* 6. DWT WAVELET ANALYSIS */}
        <div className="card forensic-section-card">
          <div className="section-card-header">
            <div>
              <span className="badge badge-teal">Discrete Wavelet Transform</span>
              <h3>DWT Wavelet Analysis</h3>
            </div>
            <span className="badge badge-neutral">2D {dwt?.wavelet_type ? dwt.wavelet_type.toUpperCase() : 'HAAR'} Wavelet</span>
          </div>

          {dwt && dwt.status === 'active' ? (
            <>
              <p className="section-desc">
                {dwt.explanation || '2D Haar DWT decomposes the uploaded image into multi-scale approximation (LL) and directional detail (LH, HL, HH) subbands.'}
              </p>

              <div className="dwt-subbands-quad">
                {dwtCards.map((band) => (
                  <div
                    key={band.key}
                    className="visual-col dwt-band-card"
                    onClick={() => band.b64 && setZoomImage({ src: `data:image/jpeg;base64,${band.b64}`, title: band.title })}
                  >
                    <div className="dwt-band-head">
                      <span className="visual-caption" style={{ marginBottom: 0 }}>{band.title}</span>
                      <span className={`dwt-band-ratio ${band.colorClass}`}>
                        {getSubbandRatioPct(band.key, band.distKey)}
                      </span>
                    </div>
                    {band.b64 ? (
                      <img
                        src={`data:image/jpeg;base64,${band.b64}`}
                        alt={band.title}
                        className="forensic-thumb"
                      />
                    ) : (
                      <div className="thumb-placeholder">{band.key} Unavailable</div>
                    )}
                    <span className="dwt-band-desc">{band.desc}</span>
                    {band.b64 && <span className="click-to-zoom">Click to enlarge</span>}
                  </div>
                ))}
              </div>

              <div className="dwt-layout-row">
                {(dwt.combined_b64 || dwt.subbands_b64) && (
                  <div
                    className="dwt-visual-wrap"
                    onClick={() => setZoomImage({ src: `data:image/jpeg;base64,${dwt.combined_b64 || dwt.subbands_b64}`, title: '2D Haar DWT Combined Grid (LL | HL / LH | HH)' })}
                  >
                    <span className="visual-caption">Combined 2×2 Grid</span>
                    <img
                      src={`data:image/jpeg;base64,${dwt.combined_b64 || dwt.subbands_b64}`}
                      alt="DWT Subbands 2x2"
                      className="dwt-subbands-thumb"
                    />
                    <span className="click-to-zoom">Click to enlarge</span>
                  </div>
                )}

                {dwt.features && (
                  <div className="dwt-metrics-table-wrap">
                    <table className="dwt-table">
                      <thead>
                        <tr>
                          <th>Subband</th>
                          <th>Energy Ratio</th>
                          <th>Std Dev</th>
                          <th>Mean Abs</th>
                          <th>Max Abs</th>
                        </tr>
                      </thead>
                      <tbody>
                        {['LL', 'LH', 'HL', 'HH'].map((bandKey) => {
                          const stats = dwtSubbands[bandKey] || {}
                          const distKey = `${bandKey.toLowerCase()}_ratio`
                          return (
                            <tr key={bandKey}>
                              <td><strong>{bandKey}</strong></td>
                              <td>{getSubbandRatioPct(bandKey, distKey)}</td>
                              <td>{stats.std != null ? Number(stats.std).toFixed(3) : '—'}</td>
                              <td>{stats.mean_abs != null ? Number(stats.mean_abs).toFixed(3) : '—'}</td>
                              <td>{stats.max_abs != null ? Number(stats.max_abs).toFixed(2) : '—'}</td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>

                    <div className="dwt-summary-pills">
                      <span>
                        Detail / Approx Ratio: <strong>{dwt.features.detail_to_approx_ratio ?? '—'}</strong>
                      </span>
                      <span>
                        High-Freq Ratio: <strong>{dwt.features.high_freq_energy_ratio ?? '—'}</strong>
                      </span>
                      <span>
                        Wavelet Entropy: <strong>{dwt.features.wavelet_entropy ?? '—'}</strong>
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="alert alert-danger" style={{ marginTop: '0.5rem' }}>
              {dwt?.error || 'DWT wavelet analysis could not be generated for this image.'}
            </div>
          )}
        </div>

        {/* 7. HOLISTIC SUMMARY */}
        {summary && (
          <div className="card forensic-summary-card">
            <div className="forensic-summary-header">
              <span className="forensic-summary-icon"><FileTextIcon size={20} /></span>
              <div>
                <h4>Holistic Forensic Analysis Summary</h4>
                <p className="text-muted" style={{ fontSize: '0.8rem', margin: 0 }}>
                  Cross-domain synthesis of spatial activations, frequency spectra, and wavelet decompositions
                </p>
              </div>
            </div>
            <div className="summary-body">
              <p className="summary-text">{summary}</p>
            </div>
          </div>
        )}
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
    </>
  )
}
