import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Info, Loader2, ArrowRight } from "lucide-react";
import { getEvaluation, getStats, getModelStatus, getDocuments } from "../services/api";

export default function Evaluation() {
  const [evaluation, setEvaluation] = useState(null);
  const [stats, setStats] = useState(null);
  const [modelStatus, setModelStatus] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [lastRefreshed, setLastRefreshed] = useState(null);

  useEffect(() => {
    let isMounted = true;

    async function loadData() {
      try {
        const [evalRes, statsRes, modelsRes, docsRes] = await Promise.all([
          getEvaluation().catch(() => null),
          getStats().catch(() => null),
          getModelStatus().catch(() => null),
          getDocuments({ limit: 50 }).catch(() => ({ documents: [] })),
        ]);

        if (isMounted) {
          setEvaluation(evalRes);
          setStats(statsRes);
          setModelStatus(modelsRes);
          setDocuments(docsRes?.documents || []);
          setLastRefreshed(new Date());
        }
      } catch {
        if (isMounted) {
          setError("Failed to fetch evaluation and benchmark metrics from backend.");
        }
      } finally {
        if (isMounted) {
          setLoading(false);
        }
      }
    }

    loadData();
    return () => {
      isMounted = false;
    };
  }, []);

  if (loading) {
    return (
      <div style={{ textAlign: "center", padding: "72px 20px", color: "#6F6878" }}>
        <Loader2 size={28} color="#967BAF" style={{ animation: "spin 1s linear infinite", marginBottom: "10px" }} />
        <h2 style={{ fontSize: "16px", color: "#30283A", margin: 0 }}>Loading Model Performance Metrics...</h2>
        <p style={{ fontSize: "13px", color: "#6F6878", marginTop: "4px" }}>
          Querying ground-truth benchmarks and model availability
        </p>
      </div>
    );
  }

  const metricsAvailable = Boolean(evaluation?.metrics_available);
  const labeledDocsCount = evaluation?.labeled_documents ?? 0;
  const totalDocsCount = stats?.total_documents ?? documents.length;

  const annotatedDocs = documents.filter((d) => d.ground_truth && Object.keys(d.ground_truth).length > 0);
  const unannotatedDocs = documents.filter((d) => !d.ground_truth || Object.keys(d.ground_truth).length === 0);

  const accuracyStr =
    metricsAvailable && evaluation?.accuracy !== null && evaluation?.accuracy !== undefined
      ? `${(evaluation.accuracy * 100).toFixed(1)}%`
      : "—";
  const precisionStr =
    metricsAvailable && evaluation?.precision !== null && evaluation?.precision !== undefined
      ? `${(evaluation.precision * 100).toFixed(1)}%`
      : "—";
  const recallStr =
    metricsAvailable && evaluation?.recall !== null && evaluation?.recall !== undefined
      ? `${(evaluation.recall * 100).toFixed(1)}%`
      : "—";
  const f1Str =
    metricsAvailable && evaluation?.f1 !== null && evaluation?.f1 !== undefined
      ? `${(evaluation.f1 * 100).toFixed(1)}%`
      : "—";

  const avgCoverage = stats?.average_heuristic_coverage ?? 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "20px", paddingBottom: "32px" }}>
      {/* Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-end",
          flexWrap: "wrap",
          gap: "14px",
        }}
      >
        <div>
          <h2 style={{ fontSize: "20px", fontWeight: "600", color: "#30283A", margin: "0 0 4px" }}>
            Model Performance & Evaluation
          </h2>
          <p style={{ color: "#6F6878", fontSize: "13.5px", margin: 0, maxWidth: "720px" }}>
            Benchmarking Baseline OCR (O1) against LayoutLMv3 (O2) using verified ground-truth accuracy and confidence calibration.
          </p>
        </div>

        <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", alignItems: "center" }}>
          <div style={{ padding: "5px 11px", backgroundColor: "#FFFFFF", border: "1px solid #EAE5EF", borderRadius: "7px", fontSize: "12px" }}>
            <span style={{ color: "#6F6878" }}>Documents: </span>
            <strong style={{ color: "#30283A" }}>{totalDocsCount}</strong>
          </div>
          <div style={{ padding: "5px 11px", backgroundColor: "#FFFFFF", border: "1px solid #EAE5EF", borderRadius: "7px", fontSize: "12px" }}>
            <span style={{ color: "#6F6878" }}>Ground Truth: </span>
            <strong style={{ color: labeledDocsCount > 0 ? "#2E6F56" : "#9A5B13" }}>
              {labeledDocsCount} labeled
            </strong>
          </div>
          {lastRefreshed && (
            <span style={{ fontSize: "11.5px", color: "#6F6878" }}>
              Updated {lastRefreshed.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
            </span>
          )}
        </div>
      </div>

      {error && (
        <div
          style={{
            padding: "12px 16px",
            backgroundColor: "#FDF1F3",
            border: "1px solid #F4CCD2",
            color: "#B43C4E",
            borderRadius: "8px",
            fontSize: "13px",
          }}
        >
          {error}
        </div>
      )}

      {/* Core Benchmark KPI Cards */}
      <div className="dashboard-stats-grid">
        <MetricCard title="Exact Match Accuracy" value={accuracyStr} subtitle="Ground truth equivalence" isAvailable={metricsAvailable} />
        <MetricCard title="Precision" value={precisionStr} subtitle="TP / (TP + FP)" isAvailable={metricsAvailable} />
        <MetricCard title="Recall" value={recallStr} subtitle="TP / (TP + FN)" isAvailable={metricsAvailable} />
        <MetricCard title="F1 Score" value={f1Str} subtitle="Harmonic mean 2PR/(P+R)" isAvailable={metricsAvailable} />
        <MetricCard title="Evaluated Samples" value={labeledDocsCount} subtitle={`of ${totalDocsCount} total documents`} isAvailable={true} />
      </div>

      {/* Ground Truth Notice */}
      {!metricsAvailable && (
        <div
          style={{
            backgroundColor: "#FFFFFF",
            border: "1px solid #EAE5EF",
            borderRadius: "10px",
            padding: "16px 18px",
            display: "flex",
            alignItems: "flex-start",
            gap: "12px",
          }}
        >
          <div
            style={{
              width: "32px",
              height: "32px",
              borderRadius: "8px",
              backgroundColor: "#FDF7ED",
              color: "#9A5B13",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              flexShrink: 0,
            }}
          >
            <Info size={17} />
          </div>
          <div>
            <h3 style={{ fontSize: "14px", fontWeight: "600", color: "#30283A", margin: "0 0 3px" }}>
              Ground-Truth Benchmarks Awaiting Annotation
            </h3>
            <p style={{ fontSize: "12.5px", color: "#6F6878", margin: "0 0 6px" }}>
              Exact-match accuracy, precision, recall, and F1 are computed strictly against human-labeled ground truth.
            </p>
            <div style={{ fontSize: "12.5px", color: "#6F6878" }}>
              Open a document in{" "}
              <Link to="/review" style={{ color: "#967BAF", fontWeight: "600" }}>
                Verification
              </Link>{" "}
              and click <strong>Save as Benchmark Ground Truth</strong> to populate live metrics.
            </div>
          </div>
        </div>
      )}

      {/* Architecture Comparison */}
      <div
        style={{
          backgroundColor: "#FFFFFF",
          borderRadius: "10px",
          border: "1px solid #EAE5EF",
          padding: "20px 22px",
          boxShadow: "var(--shadow-xs)",
        }}
      >
        <div style={{ marginBottom: "16px" }}>
          <h3 style={{ fontSize: "15px", fontWeight: "600", color: "#30283A", margin: "0 0 2px" }}>
            Extraction Pipeline Comparison
          </h3>
          <p style={{ fontSize: "12.5px", color: "#6F6878", margin: 0 }}>
            Rule-based OCR baseline (O1) vs spatial multimodal LayoutLMv3 (O2)
          </p>
        </div>

        <div className="stat-grid-2" style={{ gap: "16px" }}>
          <div
            style={{
              padding: "16px 18px",
              backgroundColor: "#FCFBFE",
              borderRadius: "8px",
              border: "1px solid #EAE5EF",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
              <span style={{ fontSize: "11.5px", fontWeight: "600", color: "#6F6878", textTransform: "uppercase" }}>
                Objective 1 (Baseline)
              </span>
              <span style={{ fontSize: "11px", fontWeight: "600", padding: "2px 8px", borderRadius: "9999px", backgroundColor: "#FFFFFF", border: "1px solid #EAE5EF", color: "#30283A" }}>
                Heuristic Regex
              </span>
            </div>
            <h4 style={{ fontSize: "14.5px", fontWeight: "600", color: "#30283A", margin: "0 0 6px" }}>
              PyMuPDF + Tesseract OCR + Regex
            </h4>
            <p style={{ fontSize: "12.5px", color: "#6F6878", margin: "0 0 12px" }}>
              Sequential text extraction matching canonical fields via regular expressions and keyword rules.
            </p>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px", fontSize: "12px" }}>
              <SpecRow label="Input Modality" value="1D Extracted Text" />
              <SpecRow label="Spatial Awareness" value="None (ignores 2D coordinates)" />
              <SpecRow label="Avg Heuristic Score" value={`${avgCoverage}%`} />
              <SpecRow label="Latency" value="~0.3s / page" />
            </div>
          </div>

          <div
            style={{
              padding: "16px 18px",
              backgroundColor: "#F5F0FA",
              borderRadius: "8px",
              border: "1px solid #D8CBE6",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
              <span style={{ fontSize: "11.5px", fontWeight: "600", color: "#40334F", textTransform: "uppercase" }}>
                Objective 2 (Transformer)
              </span>
              <span
                style={{
                  fontSize: "11px",
                  fontWeight: "600",
                  padding: "2px 8px",
                  borderRadius: "9999px",
                  backgroundColor: "#FFFFFF",
                  border: "1px solid #D8CBE6",
                  color: modelStatus?.layoutlm_available ? "#2E6F56" : "#B43C4E",
                }}
              >
                {modelStatus?.layoutlm_loaded ? "Loaded in Memory" : modelStatus?.layoutlm_available ? "Ready" : "Standby"}
              </span>
            </div>
            <h4 style={{ fontSize: "14.5px", fontWeight: "600", color: "#40334F", margin: "0 0 6px" }}>
              LayoutLMv3 Spatial Token Classifier
            </h4>
            <p style={{ fontSize: "12.5px", color: "#30283A", margin: "0 0 12px" }}>
              Multimodal transformer combining text tokens, 2D bounding boxes, and document visual features.
            </p>
            <div style={{ display: "flex", flexDirection: "column", gap: "5px", fontSize: "12px" }}>
              <SpecRow label="Input Modalities" value="Text + 2D Boxes + Image" />
              <SpecRow label="Spatial Awareness" value="Full 2D Positional Embeddings" />
              <SpecRow label="Model Checkpoint" value={modelStatus?.layoutlm_model || "checkpoints/layoutlmv3-fatura2"} />
              <SpecRow label="Latency" value="~0.9s / page (CPU)" />
            </div>
          </div>
        </div>
      </div>

      {/* Dataset Records Table */}
      <div
        style={{
          backgroundColor: "#FFFFFF",
          borderRadius: "10px",
          border: "1px solid #EAE5EF",
          boxShadow: "var(--shadow-xs)",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            padding: "16px 20px",
            borderBottom: "1px solid #EAE5EF",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: "10px",
          }}
        >
          <div>
            <h3 style={{ fontSize: "15px", fontWeight: "600", color: "#30283A", margin: "0 0 2px" }}>
              Evaluation Dataset Records
            </h3>
            <p style={{ fontSize: "12.5px", color: "#6F6878", margin: 0 }}>
              {annotatedDocs.length} annotated, {unannotatedDocs.length} awaiting ground-truth labels
            </p>
          </div>
          <Link
            to="/upload"
            style={{
              padding: "7px 14px",
              fontSize: "12.5px",
              fontWeight: "600",
              backgroundColor: "#967BAF",
              color: "#FFFFFF",
              textDecoration: "none",
              borderRadius: "7px",
            }}
          >
            Upload Document
          </Link>
        </div>

        <div className="table-responsive">
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "13px", textAlign: "left" }}>
            <thead>
              <tr style={{ backgroundColor: "#FCFBFE", borderBottom: "1px solid #EAE5EF", color: "#6F6878", fontSize: "11px", textTransform: "uppercase" }}>
                <th style={{ padding: "10px 16px", fontWeight: "600" }}>Filename</th>
                <th style={{ padding: "10px 12px", fontWeight: "600" }}>Type & Pages</th>
                <th style={{ padding: "10px 12px", fontWeight: "600" }}>Extraction Method</th>
                <th style={{ padding: "10px 12px", fontWeight: "600" }}>Ground Truth</th>
                <th style={{ padding: "10px 12px", fontWeight: "600" }}>Verification</th>
                <th style={{ padding: "10px 16px", fontWeight: "600", textAlign: "right" }}>Action</th>
              </tr>
            </thead>
            <tbody>
              {documents.length === 0 ? (
                <tr>
                  <td colSpan={6} style={{ padding: "24px", textAlign: "center", color: "#6F6878" }}>
                    No documents available in database.
                  </td>
                </tr>
              ) : (
                documents.map((doc) => {
                  const hasGT = Boolean(doc.ground_truth && Object.keys(doc.ground_truth).length > 0);
                  const isLayoutLM = doc.extraction_method === "layoutlm";

                  return (
                    <tr key={doc.id} style={{ borderBottom: "1px solid #EAE5EF" }}>
                      <td style={{ padding: "11px 16px", fontWeight: "600", color: "#30283A" }}>{doc.filename}</td>
                      <td style={{ padding: "11px 12px", color: "#6F6878" }}>
                        {doc.document_type || "Invoice"} • {doc.page_count ?? 1}p
                      </td>
                      <td style={{ padding: "11px 12px" }}>
                        <span
                          style={{
                            fontSize: "11.5px",
                            fontWeight: "600",
                            padding: "2px 8px",
                            borderRadius: "9999px",
                            backgroundColor: isLayoutLM ? "#EEE7F5" : "#F8F7FB",
                            color: isLayoutLM ? "#40334F" : "#6F6878",
                            border: `1px solid ${isLayoutLM ? "#D8CBE6" : "#EAE5EF"}`,
                          }}
                        >
                          {isLayoutLM ? "LayoutLMv3" : "Baseline OCR"}
                        </span>
                      </td>
                      <td style={{ padding: "11px 12px" }}>
                        <span
                          style={{
                            fontSize: "11.5px",
                            fontWeight: "600",
                            padding: "2px 8px",
                            borderRadius: "9999px",
                            backgroundColor: hasGT ? "#EEF7F3" : "#FDF7ED",
                            color: hasGT ? "#2E6F56" : "#9A5B13",
                            border: `1px solid ${hasGT ? "#CBE3D7" : "#F2DCB8"}`,
                          }}
                        >
                          {hasGT ? "Labeled" : "Awaiting Label"}
                        </span>
                      </td>
                      <td style={{ padding: "11px 12px" }}>
                        <span
                          style={{
                            fontSize: "11.5px",
                            fontWeight: "600",
                            padding: "2px 8px",
                            borderRadius: "9999px",
                            backgroundColor: doc.verified ? "#EEF7F3" : "#FDF7ED",
                            color: doc.verified ? "#2E6F56" : "#9A5B13",
                            border: `1px solid ${doc.verified ? "#CBE3D7" : "#F2DCB8"}`,
                          }}
                        >
                          {doc.verified ? "Verified" : "Pending"}
                        </span>
                      </td>
                      <td style={{ padding: "11px 16px", textAlign: "right" }}>
                        <Link
                          to={`/review/${doc.id}`}
                          style={{
                            padding: "5px 10px",
                            fontSize: "12px",
                            fontWeight: "600",
                            backgroundColor: "#FFFFFF",
                            color: "#967BAF",
                            border: "1px solid #D8CBE6",
                            borderRadius: "6px",
                            textDecoration: "none",
                            display: "inline-flex",
                            alignItems: "center",
                            gap: "4px",
                          }}
                        >
                          {hasGT ? "Inspect" : "Annotate"}
                          <ArrowRight size={12} />
                        </Link>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confidence Calibration Note */}
      <div
        style={{
          backgroundColor: "#FFFFFF",
          borderRadius: "10px",
          border: "1px solid #EAE5EF",
          padding: "18px 20px",
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px", flexWrap: "wrap", gap: "8px" }}>
          <h3 style={{ fontSize: "14px", fontWeight: "600", color: "#30283A", margin: 0 }}>
            Confidence Calibration (Temperature Scaling)
          </h3>
          <span
            style={{
              fontSize: "11.5px",
              fontWeight: "600",
              padding: "2px 8px",
              borderRadius: "9999px",
              backgroundColor: "#EEE7F5",
              color: "#40334F",
              border: "1px solid #D8CBE6",
            }}
          >
            Calibrator T = 1.5001
          </span>
        </div>
        <p style={{ margin: 0, color: "#6F6878", fontSize: "12.5px", lineHeight: 1.5 }}>
          Raw token logits are scaled post-hoc via Temperature Scaling (`app.models.confidence`). Fields below 50% calibrated confidence are flagged for manual review during verification.
        </p>
      </div>
    </div>
  );
}

function MetricCard({ title, value, subtitle, isAvailable }) {
  return (
    <div
      style={{
        backgroundColor: "#FFFFFF",
        padding: "16px 18px",
        borderRadius: "10px",
        border: "1px solid #EAE5EF",
        boxShadow: "var(--shadow-xs)",
      }}
    >
      <div style={{ fontSize: "12.5px", fontWeight: "500", color: "#6F6878", marginBottom: "8px" }}>
        {title}
      </div>
      <div
        style={{
          fontSize: "24px",
          fontWeight: "700",
          color: isAvailable ? "#30283A" : "#9B93A4",
          lineHeight: 1.15,
          marginBottom: "4px",
        }}
      >
        {value}
      </div>
      <div style={{ fontSize: "12px", color: "#6F6878" }}>{subtitle}</div>
    </div>
  );
}

function SpecRow({ label, value }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", padding: "4px 0", borderBottom: "1px dashed #EAE5EF", gap: "8px" }}>
      <span style={{ color: "#6F6878" }}>{label}:</span>
      <span style={{ fontWeight: "600", color: "#30283A", textAlign: "right" }}>{value}</span>
    </div>
  );
}
