import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AnalyzeResponse,
  DetectorRowModel,
  TokenEvidence,
  buildResultPresentation,
} from "./resultPresentation";

interface HealthResponse {
  status: string;
  model_ready: boolean;
  device: string;
  cuda_device_name: string | null;
  models: Record<string, string>;
  error: string | null;
}

type DemoCategory = "All" | "Genuine" | "Manipulated" | "AI-generated" | "Mismatch" | "Challenging";

interface DemoExample {
  id: string;
  title: string;
  category: Exclude<DemoCategory, "All">;
  caption: string;
  source_dataset: string;
  ground_truth: Record<string, string>;
  attribution: string;
  image_url: string;
  thumbnail_url: string;
  original_filename: string;
}

const DEMO_CATEGORIES: DemoCategory[] = [
  "All",
  "Genuine",
  "Manipulated",
  "AI-generated",
  "Mismatch",
  "Challenging",
];

const API_BASE = "/api";

function BrandShieldIcon() {
  return (
    <svg className="brand-svg" viewBox="0 0 28 28" fill="none" aria-hidden="true">
      <path
        d="M14 2.5L4.5 6.5V13.2C4.5 19.1 8.55 24.45 14 26C19.45 24.45 23.5 19.1 23.5 13.2V6.5L14 2.5Z"
        fill="#172B49"
      />
      <path
        d="M14 4.3L6.2 7.6V13.2C6.2 18.1 9.5 22.6 14 24.1C18.5 22.6 21.8 18.1 21.8 13.2V7.6L14 4.3Z"
        stroke="#5274A7"
        strokeWidth="1.2"
      />
      <path
        d="M9.8 14.1L12.6 16.9L18.4 11.1"
        stroke="#FFFFFF"
        strokeWidth="2.1"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function VerdictIcon({ verdict }: { verdict: AnalyzeResponse["verdict"] }) {
  if (verdict === "REAL") {
    return (
      <svg className="icon-md" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
        <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
        <polyline points="22 4 12 14.01 9 11.01" />
      </svg>
    );
  }
  if (verdict === "FAKE") {
    return (
      <svg className="icon-md" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
        <circle cx="12" cy="12" r="10" />
        <line x1="15" y1="9" x2="9" y2="15" />
        <line x1="9" y1="9" x2="15" y2="15" />
      </svg>
    );
  }
  return (
    <svg className="icon-md" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
      <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
      <line x1="12" y1="9" x2="12" y2="13" />
      <line x1="12" y1="17" x2="12.01" y2="17" />
    </svg>
  );
}

function DetectorIcon({ id }: { id: DetectorRowModel["id"] }) {
  if (id === "manipulation") {
    return (
      <svg className="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9">
        <rect x="3" y="3" width="18" height="18" rx="2" />
        <circle cx="8.5" cy="8.5" r="1.5" />
        <polyline points="21 15 16 10 5 21" />
      </svg>
    );
  }
  if (id === "synthetic") {
    return (
      <svg className="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9">
        <path d="M12 3L14.3 9.7L21 12L14.3 14.3L12 21L9.7 14.3L3 12L9.7 9.7L12 3Z" />
      </svg>
    );
  }
  return (
    <svg className="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9">
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
    </svg>
  );
}

function renderHighlightedCaption(
  caption: string,
  tokenEvidence: TokenEvidence[] | null
): React.ReactNode {
  if (!tokenEvidence || tokenEvidence.length === 0) {
    return <span>{caption}</span>;
  }

  const words = caption.split(/\s+/);
  const flaggedByIndex = new Map<number, TokenEvidence>();
  const flaggedByWord = new Map<string, TokenEvidence>();

  for (const item of tokenEvidence) {
    if (typeof item.word_index === "number") {
      flaggedByIndex.set(item.word_index, item);
    }
    if (item.token) {
      flaggedByWord.set(item.token.toLowerCase().replace(/[.,!?"']/g, ""), item);
    }
  }

  return (
    <span>
      {words.map((word, idx) => {
        const norm = word.toLowerCase().replace(/[.,!?"']/g, "");
        const match = flaggedByIndex.get(idx) ?? flaggedByWord.get(norm);
        return (
          <React.Fragment key={`${idx}-${word}`}>
            {idx > 0 ? " " : ""}
            {match ? (
              <mark
                className="flagged-word"
                title={`Potentially altered word (model score: ${match.prob.toFixed(2)})`}
              >
                {word}
              </mark>
            ) : (
              word
            )}
          </React.Fragment>
        );
      })}
    </span>
  );
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [imageFile, setImageFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [caption, setCaption] = useState<string>("");
  const [showOverlay, setShowOverlay] = useState<boolean>(true);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);

  const [demoExamples, setDemoExamples] = useState<DemoExample[]>([]);
  const [demoCategory, setDemoCategory] = useState<DemoCategory>("All");
  const [showAllDemos, setShowAllDemos] = useState<boolean>(false);
  const [selectedDemo, setSelectedDemo] = useState<DemoExample | null>(null);
  const [loadingDemoId, setLoadingDemoId] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    let active = true;
    fetch(`${API_BASE}/health`)
      .then(async (res) => {
        if (!res.ok) throw new Error(`Health check failed (HTTP ${res.status})`);
        return res.json();
      })
      .then((data: HealthResponse) => {
        if (active) {
          setHealth(data);
          setHealthError(null);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setHealthError(err instanceof Error ? err.message : "Backend unreachable");
        }
      });

    fetch(`${API_BASE}/demo/examples`)
      .then(async (res) => (res.ok ? res.json() : { examples: [] }))
      .then((data: { examples?: DemoExample[] }) => {
        if (active && Array.isArray(data.examples)) {
          setDemoExamples(data.examples);
        }
      })
      .catch(() => {
        // Demo gallery stays hidden if backend is offline
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function handleFileChange(file: File | null) {
    setError(null);
    setResult(null);
    setSelectedDemo(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if (!file) {
      setImageFile(null);
      setPreviewUrl(null);
      return;
    }
    setImageFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setShowOverlay(true);
  }

  function handleReset() {
    setError(null);
    setResult(null);
    setSelectedDemo(null);
    setCaption("");
    setShowOverlay(true);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setImageFile(null);
    setPreviewUrl(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  }

  async function handleSelectDemo(example: DemoExample) {
    setError(null);
    setResult(null);
    setShowOverlay(true);
    setLoadingDemoId(example.id);
    try {
      const res = await fetch(example.image_url);
      if (!res.ok) throw new Error(`Failed to load demo image (HTTP ${res.status})`);
      const blob = await res.blob();
      const file = new File([blob], example.original_filename, {
        type: blob.type || "image/jpeg",
      });
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setImageFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setCaption(example.caption);
      setSelectedDemo(example);
      if (fileInputRef.current) fileInputRef.current.value = "";
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Could not load selected example.");
    } finally {
      setLoadingDemoId(null);
    }
  }

  async function handleAnalyze(e: React.FormEvent) {
    e.preventDefault();
    setError(null);

    if (!imageFile) {
      setError("Please upload an image before verifying.");
      return;
    }
    if (!caption.trim()) {
      setError("Please enter a caption or claim to verify.");
      return;
    }

    setLoading(true);
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("image", imageFile);
      formData.append("caption", caption.trim());

      const res = await fetch(`${API_BASE}/analyze`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json().catch(() => null);
      if (!res.ok) {
        const msg =
          data && typeof data.detail === "string"
            ? data.detail
            : `Analysis failed (HTTP ${res.status})`;
        throw new Error(msg);
      }
      setResult(data as AnalyzeResponse);
      setShowOverlay(true);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Unexpected network or server error.");
    } finally {
      setLoading(false);
    }
  }

  const bboxStyle = useMemo(() => {
    if (
      !result?.bbox_evidence ||
      !result?.image_dimensions ||
      result.localization_applicable === false
    ) {
      return null;
    }
    const [x1, y1, x2, y2] = result.bbox_evidence;
    const { width, height } = result.image_dimensions;
    if (!width || !height) return null;
    const left = Math.max(0, Math.min(100, (x1 / width) * 100));
    const top = Math.max(0, Math.min(100, (y1 / height) * 100));
    const boxW = Math.max(0, Math.min(100 - left, ((x2 - x1) / width) * 100));
    const boxH = Math.max(0, Math.min(100 - top, ((y2 - y1) / height) * 100));
    if (boxW <= 0 || boxH <= 0) return null;
    return {
      left: `${left}%`,
      top: `${top}%`,
      width: `${boxW}%`,
      height: `${boxH}%`,
    };
  }, [result]);

  const presentation = useMemo(
    () => (result ? buildResultPresentation(result) : null),
    [result]
  );

  const verdictClass = result ? `verdict-${result.verdict.toLowerCase()}` : "";
  const hasTokenEvidence = Boolean(
    result?.localization_applicable !== false &&
      result?.token_evidence &&
      result.token_evidence.length > 0
  );

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="container topbar-inner">
          <div className="brand">
            <BrandShieldIcon />
            <div>
              <span className="brand-name">Veritas AI</span>
              <span className="brand-sub">Multimodal Content Verification</span>
            </div>
          </div>

          <div className="status-indicator" data-ready={Boolean(health?.model_ready)}>
            <span className="status-dot" />
            <span>
              {healthError
                ? "Engine Offline"
                : health?.model_ready
                  ? `Engine Ready · ${health.device.toUpperCase()}`
                  : "Initializing Models..."}
            </span>
          </div>
        </div>
      </header>

      <main className="container workspace">
        <div className="workspace-intro">
          <h1>Media Forensics &amp; Authenticity Review</h1>
          <p>
            Evaluate an image and its accompanying caption for localized tampering, AI-generated
            origin, and out-of-context framing.
          </p>
        </div>

        {/* Full-Width Primary Overall Verdict (Post-Analysis Focal Point) */}
        {result && presentation && (
          <section className={`verdict-hero ${verdictClass}`} aria-live="polite">
            <div className="verdict-hero-left">
              <div className="verdict-status-row">
                <span className="verdict-status-pill">
                  <VerdictIcon verdict={result.verdict} />
                  <span>{result.verdict}</span>
                </span>
                <span className="verdict-meta-latency">
                  {Math.round(result.processing_time_ms)} ms
                </span>
              </div>
              <h2 className="verdict-hero-headline">{presentation.headline}</h2>
              <p className="verdict-hero-explanation">{result.explanation}</p>
            </div>
            <div className="verdict-hero-qual">
              <span className="eyebrow">Scope &amp; Qualification</span>
              <p>{presentation.qualification}</p>
            </div>
          </section>
        )}

        {/* Main 44:56 Two-Column Investigation Workspace */}
        <section className="investigation-grid">
          {/* Left Column (~44%): Submitted Content & Source-Related Evidence */}
          <div className="panel source-panel">
            <div className="panel-header">
              <h2>Source Material &amp; Evidence</h2>
              {bboxStyle && (
                <label className="overlay-toggle">
                  <input
                    type="checkbox"
                    checked={showOverlay}
                    onChange={(e) => setShowOverlay(e.target.checked)}
                  />
                  <span>Region Overlay</span>
                </label>
              )}
            </div>

            <form onSubmit={handleAnalyze} className="source-form">
              <div className="field">
                <label htmlFor="image-upload">Image Input</label>
                <div
                  className={`preview-frame ${previewUrl ? "has-image" : ""}`}
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    const f = e.dataTransfer.files?.[0] ?? null;
                    if (f) handleFileChange(f);
                  }}
                >
                  {previewUrl ? (
                    <div className="preview-wrapper">
                      <img src={previewUrl} alt="Source preview" className="preview-img" />
                      {bboxStyle && showOverlay && (
                        <div className="bbox-overlay" style={bboxStyle}>
                          <span className="bbox-label">Flagged Region</span>
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="upload-empty">
                      <svg
                        className="upload-icon"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="1.6"
                      >
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                        <polyline points="17 8 12 3 7 8" />
                        <line x1="12" y1="3" x2="12" y2="15" />
                      </svg>
                      <span className="upload-title">Upload or drop an image</span>
                      <span className="upload-meta">JPG, PNG, WEBP, or BMP (max 15 MB)</span>
                    </div>
                  )}
                </div>
                <input
                  ref={fileInputRef}
                  id="image-upload"
                  type="file"
                  accept=".jpg,.jpeg,.png,.webp,.bmp,image/*"
                  className="hidden-input"
                  onChange={(e) => handleFileChange(e.target.files?.[0] ?? null)}
                />
                {result && (
                  <div className={`source-inline-status ${bboxStyle ? "is-flagged" : ""}`}>
                    {bboxStyle
                      ? "Visual evidence: suspected edit region outlined on image."
                      : result.localization_applicable === false
                        ? "Visual localization: suppressed (out-of-scope on synthetic scene)."
                        : "Visual evidence: no localized tampering region flagged."}
                  </div>
                )}
              </div>

              <div className="field">
                <label htmlFor="caption-input">Accompanying Caption or Claim</label>
                <textarea
                  id="caption-input"
                  rows={3}
                  value={caption}
                  onChange={(e) => setCaption(e.target.value)}
                  placeholder="Enter the caption, headline, or social claim paired with this image..."
                />
                {result && result.caption && (
                  hasTokenEvidence ? (
                    <div className="caption-evidence">
                      <span className="eyebrow">Flagged Caption Words</span>
                      <p className="highlighted-caption">
                        {renderHighlightedCaption(result.caption, result.token_evidence)}
                      </p>
                    </div>
                  ) : (
                    <div className="source-inline-status">
                      Caption evidence: no altered words flagged.
                    </div>
                  )
                )}
              </div>

              {result && (
                <div className="source-summary-strip">
                  <span>
                    <strong>Resolution:</strong>{" "}
                    {result.image_dimensions
                      ? `${result.image_dimensions.width} × ${result.image_dimensions.height} px`
                      : "Unknown"}
                  </span>
                  <span>
                    <strong>Flagged Regions:</strong> {bboxStyle ? "1 region" : "0"}
                  </span>
                  <span>
                    <strong>Flagged Words:</strong>{" "}
                    {hasTokenEvidence && result.token_evidence ? result.token_evidence.length : 0}
                  </span>
                </div>
              )}

              {error && (
                <div className="error-banner" role="alert">
                  {error}
                </div>
              )}

              <div className="action-row">
                <button type="submit" className="btn btn-primary" disabled={loading}>
                  {loading ? "Verifying..." : "Verify Content"}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={handleReset}
                  disabled={loading}
                >
                  Reset
                </button>
              </div>
            </form>
          </div>

          {/* Right Column (~56%): Detection Signals & Interpretation */}
          <div className="panel assessment-panel">
            <div className="panel-header">
              <h2>Detection Signals &amp; Interpretation</h2>
            </div>

            {!result && !loading && (
              <div className="assessment-empty">
                <p>
                  Submit an image and caption on the left — or choose a sample case below — to run
                  real-time manipulation, synthetic-origin, and consistency analysis.
                </p>
              </div>
            )}

            {loading && (
              <div className="assessment-loading">
                <div className="spinner" />
                <p>Running multimodal forensic checks...</p>
              </div>
            )}

            {result && presentation && (
              <div className="assessment-body">
                {/* Unified Detection Signals Group */}
                <div className="signals-group">
                  {presentation.detectors.map((det) => (
                    <div
                      key={det.id}
                      className={`signal-row tone-${det.tone} ${
                        det.isPrimaryFinding ? "is-primary" : ""
                      }`}
                    >
                      <div className="signal-icon">
                        <DetectorIcon id={det.id} />
                      </div>
                      <div className="signal-content">
                        <div className="signal-top">
                          <span className="signal-name">{det.title}</span>
                          <div className="signal-meta">
                            <span className={`signal-badge badge-${det.tone}`}>
                              {det.statusLabel}
                            </span>
                            {det.scoreLabel && (
                              <span className="signal-prob">{det.scoreLabel}</span>
                            )}
                          </div>
                        </div>
                        {det.barPercent !== null && (
                          <div className="signal-bar-track" aria-hidden="true">
                            <div
                              className={`signal-bar-fill fill-${det.tone}`}
                              style={{ width: `${det.barPercent}%` }}
                            />
                          </div>
                        )}
                        <p className="signal-summary">{det.summary}</p>
                      </div>
                    </div>
                  ))}
                </div>

                {/* Coherent Interpretation Section */}
                <div className="interpretation-card">
                  <div className="interp-block">
                    <span className="eyebrow">Why It Matters</span>
                    <p>{presentation.whyItMatters}</p>
                  </div>
                  {presentation.whatRemainsUncertain && (
                    <div className="interp-block">
                      <span className="eyebrow">What Remains Uncertain</span>
                      <p>{presentation.whatRemainsUncertain}</p>
                    </div>
                  )}
                  <div className="interp-block interp-next">
                    <span className="eyebrow">Recommended Next Step</span>
                    <p>{presentation.nextStep}</p>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>

        {/* Full-Width Tertiary Disclosures Below Both Columns */}
        {result && (
          <section className="tertiary-stack">
            <details className="disclosure">
              <summary>Technical Details</summary>
              <div className="disclosure-body">
                <div>
                  <strong>Calibrated Scores:</strong> manipulation=
                  {result.manipulation_score_calibrated ?? "N/A"}, synthetic=
                  {result.synthetic_score_calibrated ?? "N/A"}, consistency=
                  {result.consistency_score_calibrated ?? "N/A"}
                  {result.consistency_applicable === false ? " (not applicable)" : ""}
                </div>
                <div>
                  <strong>Raw Scores:</strong> manipulation=
                  {result.manipulation_score_raw ?? "N/A"}, synthetic=
                  {result.synthetic_score_raw ?? "N/A"}, consistency=
                  {result.consistency_score_raw ?? "N/A"}
                </div>
                <div>
                  <strong>Bounding Box (xyxy):</strong>{" "}
                  {result.raw_bbox_evidence
                    ? `${result.raw_bbox_evidence.join(", ")}${
                        result.localization_applicable === false
                          ? " (suppressed: out-of-scope)"
                          : ""
                      }`
                    : result.bbox_evidence
                      ? result.bbox_evidence.join(", ")
                      : "None"}
                </div>
                {result.manipulation_types && (
                  <div>
                    <strong>HAMMER Manipulation Types:</strong>{" "}
                    {Object.entries(result.manipulation_types)
                      .map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`)
                      .join(" | ")}
                  </div>
                )}
                <div>
                  <strong>Models (HAMMER, A6_Syn, C0_cosine):</strong>{" "}
                  {Object.entries(result.model_availability)
                    .map(([k, v]) => `${k}=${v}`)
                    .join(", ")}
                </div>
              </div>
            </details>

            {selectedDemo && (
              <details className="disclosure">
                <summary>Demo Ground Truth (Reference Only)</summary>
                <div className="disclosure-body">
                  <div>
                    <strong>Example:</strong> {selectedDemo.title} ({selectedDemo.category})
                  </div>
                  <div>
                    <strong>Source:</strong> {selectedDemo.source_dataset}
                  </div>
                  {Object.entries(selectedDemo.ground_truth).map(([k, v]) => (
                    <div key={k}>
                      <strong>{k.replace(/_/g, " ")}:</strong> {v}
                    </div>
                  ))}
                  <div>
                    <strong>Attribution:</strong> {selectedDemo.attribution}
                  </div>
                </div>
              </details>
            )}
          </section>
        )}

        {/* Full-Width Demo Gallery */}
        {demoExamples.length > 0 && (
          <section className="panel demo-panel">
            <div className="demo-top">
              <div>
                <h2>Sample Investigation Cases</h2>
                <p className="demo-subtitle">
                  Load a documented dataset image and caption into the workspace, then click{" "}
                  <strong>Verify Content</strong>.
                </p>
              </div>
              <div className="filter-group" role="tablist" aria-label="Example categories">
                {DEMO_CATEGORIES.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    className={`filter-pill ${demoCategory === cat ? "active" : ""}`}
                    onClick={() => {
                      setDemoCategory(cat);
                      setShowAllDemos(false);
                    }}
                  >
                    {cat}
                  </button>
                ))}
              </div>
            </div>

            {(() => {
              const filtered =
                demoCategory === "All"
                  ? demoExamples
                  : demoExamples.filter((ex) => ex.category === demoCategory);
              const visible = showAllDemos ? filtered : filtered.slice(0, 4);
              return (
                <>
                  <div className="demo-grid">
                    {visible.map((ex) => (
                      <button
                        key={ex.id}
                        type="button"
                        className={`demo-card ${selectedDemo?.id === ex.id ? "selected" : ""}`}
                        onClick={() => handleSelectDemo(ex)}
                        disabled={loading || loadingDemoId === ex.id}
                      >
                        <div className="demo-thumb-wrap">
                          <img
                            src={ex.thumbnail_url}
                            alt={ex.title}
                            loading="lazy"
                            className="demo-thumb"
                          />
                        </div>
                        <div className="demo-card-body">
                          <span className="demo-cat">{ex.category}</span>
                          <span className="demo-title">{ex.title}</span>
                        </div>
                      </button>
                    ))}
                  </div>
                  {filtered.length > 4 && (
                    <div className="demo-actions">
                      <button
                        type="button"
                        className="btn btn-secondary"
                        onClick={() => setShowAllDemos((prev) => !prev)}
                      >
                        {showAllDemos
                          ? "Show Fewer Examples"
                          : demoCategory === "All"
                            ? `View All ${filtered.length} Examples`
                            : `View All ${filtered.length} ${demoCategory} Examples`}
                      </button>
                    </div>
                  )}
                </>
              );
            })()}
          </section>
        )}
      </main>
    </div>
  );
}
