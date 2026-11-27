import { useEffect, useState, useCallback, useMemo } from "react";
import { Link } from "react-router-dom";
import {
  Files,
  CheckCircle2,
  Clock,
  AlertTriangle,
  Gauge,
  RefreshCw,
  Upload,
  Search,
  FileText,
  ArrowRight,
  AlertCircle,
  X,
} from "lucide-react";
import { getDocuments, getStats } from "../services/api";

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [methodFilter, setMethodFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");

  const loadDashboard = useCallback(async (isRefresh = false) => {
    if (isRefresh) setRefreshing(true);
    setError("");

    try {
      const [statsData, docsData] = await Promise.all([
        getStats(),
        getDocuments({ limit: 50 }),
      ]);
      setStats(statsData);
      setDocuments(docsData?.documents || []);
      setLastUpdated(new Date());
    } catch {
      setError("Unable to reach backend API at http://127.0.0.1:8000. Verify the FastAPI server is running.");
    } finally {
      setLoading(false);
      if (isRefresh) setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    let active = true;

    async function fetchInitial() {
      try {
        const [statsData, docsData] = await Promise.all([
          getStats(),
          getDocuments({ limit: 50 }),
        ]);
        if (active) {
          setStats(statsData);
          setDocuments(docsData?.documents || []);
          setLastUpdated(new Date());
          setError("");
        }
      } catch {
        if (active) {
          setError("Unable to reach backend API at http://127.0.0.1:8000. Verify the FastAPI server is running.");
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    }

    fetchInitial();
    return () => {
      active = false;
    };
  }, []);

  // Derived real backend metrics
  const totalDocuments = stats?.total_documents ?? documents.length;
  const processedDocuments =
    stats?.by_status?.processed ??
    documents.filter((d) => d.processing_status === "processed").length;
  const reviewDocuments =
    stats?.unverified ?? documents.filter((d) => !d.verified).length;
  const failedDocuments =
    stats?.by_status?.failed ??
    documents.filter((d) => d.processing_status === "failed").length;

  const processedPct =
    totalDocuments > 0 ? Math.round((processedDocuments / totalDocuments) * 100) : 0;
  const reviewPct =
    totalDocuments > 0 ? Math.round((reviewDocuments / totalDocuments) * 100) : 0;
  const failedPct =
    totalDocuments > 0 ? Math.round((failedDocuments / totalDocuments) * 100) : 0;

  // Dynamic metrics from SQLite backend
  const sourceStats = stats?.by_text_source || {};
  const pymupdfCount =
    (sourceStats.pymupdf || 0) + (sourceStats["pymupdf+easyocr"] || 0) ||
    documents.filter((d) => (d.text_source || "").includes("pymupdf")).length;
  const easyocrCount =
    sourceStats.easyocr ??
    documents.filter((d) => d.text_source === "easyocr").length;
  const totalWithSource = Math.max(1, pymupdfCount + easyocrCount);
  const pymupdfPct =
    pymupdfCount + easyocrCount > 0 ? Math.round((pymupdfCount / totalWithSource) * 100) : 0;
  const easyocrPct = pymupdfCount + easyocrCount > 0 ? 100 - pymupdfPct : 0;

  const typeStats = stats?.by_type || {};
  const invoiceCount =
    typeStats.Invoice ?? documents.filter((d) => d.document_type === "Invoice").length;
  const formCount =
    typeStats.Form ?? documents.filter((d) => d.document_type === "Form").length;
  const unknownCount =
    typeStats.Unknown ??
    documents.filter((d) => !d.document_type || d.document_type === "Unknown").length;

  const valStats = stats?.by_validation_status || {};
  const validDocsCount =
    valStats.Valid ??
    documents.filter((d) => d.validation_results?.status === "Valid").length;
  const warningDocsCount =
    valStats.Warning ??
    documents.filter((d) => d.validation_results?.status === "Warning").length;
  const errorDocsCount =
    valStats.Error ??
    documents.filter((d) => d.validation_results?.status === "Error").length;

  const avgCoverage =
    stats?.average_heuristic_coverage != null
      ? `${stats.average_heuristic_coverage}%`
      : "—";

  // Upload activity grouped by date from real SQLite backend records
  const activitySeries = useMemo(() => {
    if (Array.isArray(stats?.recent_activity) && stats.recent_activity.length > 0) {
      return stats.recent_activity.slice(-6).map((item) => {
        const parsed = item.date ? new Date(`${item.date}T00:00:00`) : null;
        const label =
          parsed && !isNaN(parsed.getTime())
            ? parsed.toLocaleDateString(undefined, { month: "short", day: "numeric" })
            : item.date || "Unknown";
        return { label, count: item.total || 0 };
      });
    }
    const countsByDate = new Map();
    const sorted = [...documents].sort(
      (a, b) => new Date(a.uploaded_at || 0) - new Date(b.uploaded_at || 0)
    );
    sorted.forEach((doc) => {
      const parsed = doc.uploaded_at ? new Date(doc.uploaded_at) : null;
      const label =
        parsed && !isNaN(parsed.getTime())
          ? parsed.toLocaleDateString(undefined, { month: "short", day: "numeric" })
          : "Unknown";
      countsByDate.set(label, (countsByDate.get(label) || 0) + 1);
    });
    const entries = Array.from(countsByDate.entries()).map(([label, count]) => ({
      label,
      count,
    }));
    return entries.slice(-6);
  }, [documents, stats]);

  // Client-side search and filter over recent documents
  const filteredDocuments = useMemo(() => {
    return documents.filter((doc) => {
      const activeFields = doc.invoice_fields || doc.extracted_fields || {};
      const src = (doc.text_source || "").toLowerCase();

      if (methodFilter === "pymupdf" && !src.includes("pymupdf")) return false;
      if (methodFilter === "easyocr" && !src.includes("easyocr")) return false;
      if (methodFilter === "Invoice" && doc.document_type !== "Invoice") return false;
      if (methodFilter === "Form" && doc.document_type !== "Form") return false;

      if (statusFilter === "verified" && !doc.verified) return false;
      if (statusFilter === "review" && (doc.verified || doc.processing_status === "failed")) return false;
      if (statusFilter === "failed" && doc.processing_status !== "failed") return false;

      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase().trim();
        const filename = (doc.filename || "").toLowerCase();
        const vendor = (activeFields.vendor_name || activeFields.company_name || "").toLowerCase();
        const invNum = (activeFields.invoice_number || "").toLowerCase();
        const formType = (doc.extracted_fields?.form_type || "").toLowerCase();
        return (
          filename.includes(q) ||
          vendor.includes(q) ||
          invNum.includes(q) ||
          formType.includes(q)
        );
      }

      return true;
    });
  }, [documents, searchQuery, methodFilter, statusFilter]);

  const hasActiveFilters =
    searchQuery.trim() !== "" || methodFilter !== "all" || statusFilter !== "all";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "20px", paddingBottom: "24px" }}>
      {/* Introduction & Action Bar */}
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
          <h2
            style={{
              fontSize: "20px",
              fontWeight: "600",
              color: "#30283A",
              margin: "0 0 4px",
              letterSpacing: "-0.01em",
            }}
          >
            Welcome to Intelligent Document Processing
          </h2>
          <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
            <p style={{ margin: 0, fontSize: "13.5px", color: "#6F6878" }}>
              Monitor PyMuPDF ingestion, OpenCV + EasyOCR extraction, rule-based validation, and review status.
            </p>
            {lastUpdated && (
              <span style={{ fontSize: "12px", color: "#6F6878" }}>
                • Last updated {lastUpdated.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}
              </span>
            )}
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
          <button
            type="button"
            onClick={() => loadDashboard(true)}
            disabled={refreshing || loading}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "7px",
              padding: "8px 14px",
              backgroundColor: "#FFFFFF",
              color: "#30283A",
              border: "1px solid #EAE5EF",
              borderRadius: "8px",
              fontSize: "13px",
              fontWeight: "500",
              boxShadow: "var(--shadow-xs)",
              cursor: refreshing || loading ? "not-allowed" : "pointer",
            }}
          >
            <RefreshCw
              size={14}
              color="#6F6878"
              style={{
                animation: refreshing || loading ? "spin 0.9s linear infinite" : "none",
              }}
            />
            {refreshing ? "Refreshing..." : "Refresh"}
          </button>

          <Link
            to="/upload"
            className="btn-primary-plum"
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "7px",
              padding: "8px 16px",
              backgroundColor: "#967BAF",
              color: "#FFFFFF",
              borderRadius: "8px",
              fontSize: "13px",
              fontWeight: "600",
              textDecoration: "none",
              boxShadow: "var(--shadow-xs)",
            }}
          >
            <Upload size={14} color="#FFFFFF" />
            Upload Document
          </Link>
        </div>
      </div>

      {/* Error Alert */}
      {error && (
        <div
          style={{
            backgroundColor: "#FDF1F3",
            border: "1px solid #F4CCD2",
            color: "#B43C4E",
            padding: "12px 16px",
            borderRadius: "8px",
            fontSize: "13px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "12px",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <AlertCircle size={16} />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={() => loadDashboard(true)}
            style={{
              background: "none",
              border: "none",
              color: "#B43C4E",
              fontWeight: "600",
              fontSize: "12.5px",
              textDecoration: "underline",
            }}
          >
            Retry
          </button>
        </div>
      )}

      {/* 5 Compact Statistics Cards */}
      <div className="dashboard-stats-grid">
        <StatCard
          loading={loading}
          icon={<Files size={16} color="#967BAF" />}
          iconBg="#EEE7F5"
          title="Total Documents"
          value={totalDocuments}
          description="Documents in repository"
        />
        <StatCard
          loading={loading}
          icon={<CheckCircle2 size={16} color="#2E6F56" />}
          iconBg="#EEF7F3"
          title="Processed Documents"
          value={processedDocuments}
          description={`${processedPct}% pipeline success`}
        />
        <StatCard
          loading={loading}
          icon={<Clock size={16} color="#9A5B13" />}
          iconBg="#FDF7ED"
          title="Pending Review"
          value={reviewDocuments}
          description={`${reviewPct}% awaiting verification`}
        />
        <StatCard
          loading={loading}
          icon={<AlertTriangle size={16} color="#B43C4E" />}
          iconBg="#FDF1F3"
          title="Failed Documents"
          value={failedDocuments}
          description={failedDocuments === 0 ? "No processing errors" : `${failedPct}% failed ingestion`}
        />
        <StatCard
          loading={loading}
          icon={<Gauge size={16} color="#967BAF" />}
          iconBg="#EEE7F5"
          title="Validation Passed"
          value={validDocsCount}
          description={`Avg coverage ${avgCoverage} • ${warningDocsCount} warn / ${errorDocsCount} err`}
        />
      </div>

      {/* Three Simple Analytics Sections */}
      <div className="dashboard-analytics-grid">
        {/* A. Processing Status */}
        <section
          style={{
            backgroundColor: "#FFFFFF",
            borderRadius: "10px",
            border: "1px solid #EAE5EF",
            padding: "18px 20px",
            boxShadow: "var(--shadow-xs)",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "14px" }}>
            <div>
              <h3 style={{ fontSize: "14.5px", fontWeight: "600", color: "#30283A", margin: "0 0 2px" }}>
                Processing Status
              </h3>
              <p style={{ fontSize: "12px", color: "#6F6878", margin: 0 }}>
                Pipeline completion and review queue
              </p>
            </div>
            <span
              style={{
                fontSize: "11.5px",
                fontWeight: "600",
                color: "#40334F",
                backgroundColor: "#EEE7F5",
                border: "1px solid #D8CBE6",
                padding: "2px 8px",
                borderRadius: "9999px",
              }}
            >
              {processedPct}% Done
            </span>
          </div>

          {loading ? (
            <Skeleton height={108} />
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
              <StatusProgressRow
                label="Successfully Processed"
                count={processedDocuments}
                percentage={processedPct}
                color="#967BAF"
              />
              <StatusProgressRow
                label="Pending Review"
                count={reviewDocuments}
                percentage={reviewPct}
                color="#C6B2D9"
              />
              <StatusProgressRow
                label="Failed Processing"
                count={failedDocuments}
                percentage={failedPct}
                color="#B43C4E"
              />
            </div>
          )}
        </section>

        {/* B. Document Category & Extraction Source */}
        <section
          style={{
            backgroundColor: "#FFFFFF",
            borderRadius: "10px",
            border: "1px solid #EAE5EF",
            padding: "18px 20px",
            boxShadow: "var(--shadow-xs)",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "14px" }}>
            <div>
              <h3 style={{ fontSize: "14.5px", fontWeight: "600", color: "#30283A", margin: "0 0 2px" }}>
                Document Categories
              </h3>
              <p style={{ fontSize: "12px", color: "#6F6878", margin: 0 }}>
                Classification & PyMuPDF vs EasyOCR share
              </p>
            </div>
            <span
              style={{
                fontSize: "11.5px",
                fontWeight: "600",
                color: "#30283A",
                backgroundColor: "#F8F7FB",
                border: "1px solid #EAE5EF",
                padding: "2px 8px",
                borderRadius: "9999px",
              }}
            >
              Avg Score: {avgCoverage}
            </span>
          </div>

          {loading ? (
            <Skeleton height={108} />
          ) : (
            <div>
              <div
                style={{
                  height: "10px",
                  borderRadius: "9999px",
                  backgroundColor: "#EFEAF5",
                  display: "flex",
                  overflow: "hidden",
                  marginBottom: "12px",
                }}
              >
                {pymupdfCount > 0 && (
                  <div
                    title={`PyMuPDF: ${pymupdfCount} (${pymupdfPct}%)`}
                    style={{ width: `${pymupdfPct}%`, backgroundColor: "#967BAF" }}
                  />
                )}
                {easyocrCount > 0 && (
                  <div
                    title={`EasyOCR: ${easyocrCount} (${easyocrPct}%)`}
                    style={{ width: `${easyocrPct}%`, backgroundColor: "#C6B2D9" }}
                  />
                )}
              </div>

              <div className="stat-grid-2" style={{ marginBottom: "10px" }}>
                <div
                  style={{
                    padding: "8px 10px",
                    borderRadius: "8px",
                    backgroundColor: "#FCFBFE",
                    border: "1px solid #EAE5EF",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "2px" }}>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "11.5px", color: "#30283A", fontWeight: "600" }}>
                      <span style={{ width: "8px", height: "8px", borderRadius: "50%", backgroundColor: "#967BAF" }} />
                      PyMuPDF
                    </span>
                    <span style={{ fontSize: "11px", color: "#967BAF", fontWeight: "600" }}>{pymupdfPct}%</span>
                  </div>
                  <div style={{ fontSize: "16px", fontWeight: "700", color: "#30283A" }}>
                    {pymupdfCount} <span style={{ fontSize: "11.5px", fontWeight: "400", color: "#6F6878" }}>docs</span>
                  </div>
                </div>

                <div
                  style={{
                    padding: "8px 10px",
                    borderRadius: "8px",
                    backgroundColor: "#FCFBFE",
                    border: "1px solid #EAE5EF",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "2px" }}>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "11.5px", color: "#30283A", fontWeight: "600" }}>
                      <span style={{ width: "8px", height: "8px", borderRadius: "50%", backgroundColor: "#C6B2D9" }} />
                      EasyOCR
                    </span>
                    <span style={{ fontSize: "11px", color: "#6F6878", fontWeight: "600" }}>{easyocrPct}%</span>
                  </div>
                  <div style={{ fontSize: "16px", fontWeight: "700", color: "#30283A" }}>
                    {easyocrCount} <span style={{ fontSize: "11.5px", fontWeight: "400", color: "#6F6878" }}>docs</span>
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", fontSize: "11.5px" }}>
                <span style={{ padding: "3px 8px", borderRadius: "6px", backgroundColor: "#EEE7F5", color: "#40334F", fontWeight: "600" }}>
                  Invoices: {invoiceCount}
                </span>
                <span style={{ padding: "3px 8px", borderRadius: "6px", backgroundColor: "#F8F7FB", border: "1px solid #EAE5EF", color: "#30283A", fontWeight: "600" }}>
                  Forms: {formCount}
                </span>
                <span style={{ padding: "3px 8px", borderRadius: "6px", backgroundColor: "#F8F7FB", border: "1px solid #EAE5EF", color: "#6F6878", fontWeight: "600" }}>
                  Unknown: {unknownCount}
                </span>
              </div>
            </div>
          )}
        </section>

        {/* C. Recent Activity */}
        <section
          style={{
            backgroundColor: "#FFFFFF",
            borderRadius: "10px",
            border: "1px solid #EAE5EF",
            padding: "18px 20px",
            boxShadow: "var(--shadow-xs)",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "12px" }}>
            <div>
              <h3 style={{ fontSize: "14.5px", fontWeight: "600", color: "#30283A", margin: "0 0 2px" }}>
                Recent Activity
              </h3>
              <p style={{ fontSize: "12px", color: "#6F6878", margin: 0 }}>
                Document upload volume by date
              </p>
            </div>
            <span
              style={{
                fontSize: "11.5px",
                fontWeight: "600",
                color: "#30283A",
                backgroundColor: "#F8F7FB",
                border: "1px solid #EAE5EF",
                padding: "2px 8px",
                borderRadius: "9999px",
              }}
            >
              {totalDocuments} Total
            </span>
          </div>

          {loading ? (
            <Skeleton height={108} />
          ) : activitySeries.length === 0 ? (
            <div style={{ padding: "24px 0", textAlign: "center", fontSize: "12.5px", color: "#6F6878" }}>
              No uploads recorded yet.
            </div>
          ) : (
            <div
              style={{
                height: "108px",
                display: "flex",
                alignItems: "flex-end",
                gap: "10px",
                paddingTop: "12px",
                borderBottom: "1px solid #EAE5EF",
              }}
            >
              {activitySeries.map((entry, idx) => {
                const maxVal = Math.max(...activitySeries.map((i) => i.count), 1);
                const barH = Math.max(Math.round((entry.count / maxVal) * 58), 8);
                return (
                  <div
                    key={idx}
                    style={{
                      flex: 1,
                      display: "flex",
                      flexDirection: "column",
                      alignItems: "center",
                      gap: "5px",
                      paddingBottom: "6px",
                    }}
                  >
                    <span style={{ fontSize: "11px", fontWeight: "600", color: "#30283A" }}>
                      {entry.count}
                    </span>
                    <div
                      title={`${entry.label}: ${entry.count} document${entry.count === 1 ? "" : "s"}`}
                      style={{
                        width: "100%",
                        maxWidth: "32px",
                        height: `${barH}px`,
                        backgroundColor: idx === activitySeries.length - 1 ? "#967BAF" : "#C6B2D9",
                        borderRadius: "4px 4px 0 0",
                      }}
                    />
                    <span style={{ fontSize: "11px", color: "#6F6878", whiteSpace: "nowrap" }}>
                      {entry.label}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>

      {/* Recent Documents Table */}
      <section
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
            gap: "12px",
          }}
        >
          <div>
            <h3 style={{ fontSize: "15px", fontWeight: "600", color: "#30283A", margin: "0 0 2px" }}>
              Recent Documents
            </h3>
            <p style={{ fontSize: "12.5px", color: "#6F6878", margin: 0 }}>
              Live document records stored in SQLite with extracted invoice metadata
            </p>
          </div>

          {/* Search & Filters */}
          <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
            <div style={{ position: "relative", minWidth: "210px" }}>
              <Search
                size={14}
                color="#6F6878"
                style={{ position: "absolute", left: "10px", top: "50%", transform: "translateY(-50%)", pointerEvents: "none" }}
              />
              <input
                type="text"
                placeholder="Search file, vendor, invoice..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                style={{
                  width: "100%",
                  padding: "7px 28px 7px 30px",
                  fontSize: "12.5px",
                  border: "1px solid #EAE5EF",
                  borderRadius: "7px",
                  outline: "none",
                  backgroundColor: "#FFFFFF",
                  color: "#30283A",
                }}
              />
              {searchQuery && (
                <button
                  type="button"
                  onClick={() => setSearchQuery("")}
                  aria-label="Clear search"
                  style={{
                    position: "absolute",
                    right: "8px",
                    top: "50%",
                    transform: "translateY(-50%)",
                    border: "none",
                    background: "none",
                    color: "#6F6878",
                    padding: 0,
                    display: "flex",
                  }}
                >
                  <X size={13} />
                </button>
              )}
            </div>

            <select
              value={methodFilter}
              onChange={(e) => setMethodFilter(e.target.value)}
              aria-label="Filter by source or category"
              style={{
                padding: "7px 10px",
                fontSize: "12.5px",
                border: "1px solid #EAE5EF",
                borderRadius: "7px",
                backgroundColor: "#FFFFFF",
                color: "#30283A",
                outline: "none",
                cursor: "pointer",
              }}
            >
              <option value="all">All Sources & Types</option>
              <option value="pymupdf">PyMuPDF (Digital PDF)</option>
              <option value="easyocr">EasyOCR (Scanned / Image)</option>
              <option value="Invoice">Invoices</option>
              <option value="Form">Forms</option>
            </select>

            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              aria-label="Filter by status"
              style={{
                padding: "7px 10px",
                fontSize: "12.5px",
                border: "1px solid #EAE5EF",
                borderRadius: "7px",
                backgroundColor: "#FFFFFF",
                color: "#30283A",
                outline: "none",
                cursor: "pointer",
              }}
            >
              <option value="all">All Statuses</option>
              <option value="review">Pending Review</option>
              <option value="verified">Verified</option>
              <option value="failed">Failed</option>
            </select>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={() => {
                  setSearchQuery("");
                  setMethodFilter("all");
                  setStatusFilter("all");
                }}
                style={{
                  padding: "7px 11px",
                  fontSize: "12px",
                  fontWeight: "600",
                  color: "#B43C4E",
                  backgroundColor: "#FDF1F3",
                  border: "1px solid #F4CCD2",
                  borderRadius: "7px",
                }}
              >
                Clear
              </button>
            )}

            <Link
              to="/history"
              style={{
                padding: "7px 10px",
                fontSize: "12.5px",
                fontWeight: "600",
                color: "#967BAF",
                textDecoration: "none",
                display: "inline-flex",
                alignItems: "center",
                gap: "4px",
              }}
            >
              View Archive
              <ArrowRight size={13} />
            </Link>
          </div>
        </div>

        {loading ? (
          <div style={{ padding: "20px" }}>
            <Skeleton height={38} style={{ marginBottom: "10px" }} />
            <Skeleton height={38} style={{ marginBottom: "10px" }} />
            <Skeleton height={38} />
          </div>
        ) : filteredDocuments.length === 0 ? (
          <div style={{ padding: "42px 20px", textAlign: "center" }}>
            <div
              style={{
                width: "42px",
                height: "42px",
                borderRadius: "10px",
                backgroundColor: "#EEE7F5",
                border: "1px solid #D8CBE6",
                display: "inline-flex",
                alignItems: "center",
                justifyContent: "center",
                marginBottom: "12px",
                color: "#967BAF",
              }}
            >
              <FileText size={20} />
            </div>
            <h4 style={{ fontSize: "14.5px", fontWeight: "600", color: "#30283A", margin: "0 0 4px" }}>
              {hasActiveFilters ? "No matching documents" : "No documents uploaded yet"}
            </h4>
            <p style={{ fontSize: "13px", color: "#6F6878", margin: "0 0 16px" }}>
              {hasActiveFilters
                ? "Try adjusting your search or filter selections."
                : "Upload a PDF, JPG, or PNG document to run PyMuPDF, OpenCV, EasyOCR, and rule-based validation."}
            </p>
            {hasActiveFilters ? (
              <button
                type="button"
                onClick={() => {
                  setSearchQuery("");
                  setMethodFilter("all");
                  setStatusFilter("all");
                }}
                style={{
                  padding: "7px 14px",
                  fontSize: "12.5px",
                  fontWeight: "600",
                  backgroundColor: "#FFFFFF",
                  color: "#30283A",
                  border: "1px solid #EAE5EF",
                  borderRadius: "7px",
                }}
              >
                Reset Filters
              </button>
            ) : (
              <Link
                to="/upload"
                style={{
                  padding: "8px 16px",
                  fontSize: "13px",
                  fontWeight: "600",
                  backgroundColor: "#967BAF",
                  color: "#FFFFFF",
                  borderRadius: "7px",
                  textDecoration: "none",
                  display: "inline-block",
                }}
              >
                Upload Document
              </Link>
            )}
          </div>
        ) : (
          <div className="table-responsive">
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "13px", textAlign: "left" }}>
              <thead>
                <tr
                  style={{
                    backgroundColor: "#FCFBFE",
                    borderBottom: "1px solid #EAE5EF",
                    color: "#6F6878",
                    fontSize: "11px",
                    textTransform: "uppercase",
                    letterSpacing: "0.04em",
                  }}
                >
                  <th style={{ padding: "11px 16px", fontWeight: "600" }}>Document Name</th>
                  <th style={{ padding: "11px 12px", fontWeight: "600" }}>Upload Date</th>
                  <th style={{ padding: "11px 12px", fontWeight: "600" }}>Extraction Method</th>
                  <th style={{ padding: "11px 12px", fontWeight: "600" }}>Status</th>
                  <th style={{ padding: "11px 12px", fontWeight: "600" }}>Invoice Number</th>
                  <th style={{ padding: "11px 12px", fontWeight: "600" }}>Vendor</th>
                  <th style={{ padding: "11px 12px", fontWeight: "600" }}>Amount</th>
                  <th style={{ padding: "11px 16px", fontWeight: "600", textAlign: "right" }}>Action</th>
                </tr>
              </thead>
              <tbody>
                {filteredDocuments.map((doc) => {
                  const activeFields = doc.invoice_fields || doc.extracted_fields || {};
                  const textSourceLabel =
                    doc.text_source === "pymupdf"
                      ? "PyMuPDF"
                      : doc.text_source === "easyocr"
                      ? "EasyOCR"
                      : doc.text_source === "pymupdf+easyocr"
                      ? "PyMuPDF + EasyOCR"
                      : "Rule-Based";
                  const valStatus = doc.validation_results?.status;

                  const vendorName =
                    activeFields.vendor_name ||
                    activeFields.company_name ||
                    doc.extracted_fields?.form_type ||
                    "—";
                  const invoiceNumber =
                    doc.document_type === "Form"
                      ? doc.extracted_fields?.["Application Number"] || "Form"
                      : activeFields.invoice_number && activeFields.invoice_number !== "Not found"
                      ? activeFields.invoice_number
                      : "—";
                  const rawTotal = activeFields.total_amount || activeFields.subtotal || null;
                  const currency =
                    activeFields.currency && activeFields.currency !== "Not found"
                      ? activeFields.currency
                      : rawTotal
                      ? "₹"
                      : "";
                  const totalFormatted =
                    rawTotal && rawTotal !== "Not found"
                      ? `${currency} ${rawTotal}`.trim()
                      : "—";

                  const uploadDate = doc.uploaded_at ? new Date(doc.uploaded_at) : null;
                  const formattedDate =
                    uploadDate && !isNaN(uploadDate.getTime())
                      ? uploadDate.toLocaleDateString(undefined, {
                          year: "numeric",
                          month: "short",
                          day: "numeric",
                        })
                      : "—";

                  return (
                    <tr
                      key={doc.id}
                      style={{ borderBottom: "1px solid #EAE5EF" }}
                      onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = "#F8F7FB")}
                      onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = "transparent")}
                    >
                      <td style={{ padding: "12px 16px" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                          <span
                            style={{
                              width: "30px",
                              height: "30px",
                              borderRadius: "6px",
                              backgroundColor: "#EEE7F5",
                              border: "1px solid #D8CBE6",
                              display: "flex",
                              alignItems: "center",
                              justifyContent: "center",
                              color: "#967BAF",
                              flexShrink: 0,
                            }}
                          >
                            <FileText size={14} />
                          </span>
                          <div style={{ minWidth: 0 }}>
                            <div style={{ fontWeight: "600", color: "#30283A", fontSize: "13px" }}>
                              {doc.filename}
                            </div>
                            <div style={{ fontSize: "11.5px", color: "#6F6878" }}>
                              {doc.document_type || "Invoice"}
                              {doc.page_count ? ` • ${doc.page_count} page${doc.page_count > 1 ? "s" : ""}` : ""}
                            </div>
                          </div>
                        </div>
                      </td>

                      <td style={{ padding: "12px 12px", color: "#6F6878", whiteSpace: "nowrap" }}>
                        {formattedDate}
                      </td>

                      <td style={{ padding: "12px 12px", whiteSpace: "nowrap" }}>
                        <div style={{ display: "flex", alignItems: "center", gap: "6px" }}>
                          <span
                            style={{
                              padding: "3px 9px",
                              borderRadius: "9999px",
                              backgroundColor: doc.text_source === "pymupdf" ? "#EEE7F5" : "#F8F7FB",
                              color: doc.text_source === "pymupdf" ? "#40334F" : "#6F6878",
                              border: `1px solid ${doc.text_source === "pymupdf" ? "#D8CBE6" : "#EAE5EF"}`,
                              fontWeight: "600",
                              fontSize: "11.5px",
                            }}
                          >
                            {textSourceLabel}
                          </span>
                          {valStatus && (
                            <span
                              style={{
                                padding: "2px 7px",
                                borderRadius: "9999px",
                                fontSize: "11px",
                                fontWeight: "600",
                                backgroundColor:
                                  valStatus === "Valid"
                                    ? "#EEF7F3"
                                    : valStatus === "Warning"
                                    ? "#FDF7ED"
                                    : "#FDF1F3",
                                color:
                                  valStatus === "Valid"
                                    ? "#2E6F56"
                                    : valStatus === "Warning"
                                    ? "#9A5B13"
                                    : "#B43C4E",
                              }}
                            >
                              {valStatus}
                            </span>
                          )}
                        </div>
                      </td>

                      <td style={{ padding: "12px 12px", whiteSpace: "nowrap" }}>
                        {doc.processing_status === "failed" ? (
                          <StatusBadge bg="#FDF1F3" border="#F4CCD2" color="#B43C4E" label="Failed" />
                        ) : doc.verified ? (
                          <StatusBadge bg="#EEF7F3" border="#CBE3D7" color="#2E6F56" label="Verified" />
                        ) : (
                          <StatusBadge bg="#FDF7ED" border="#F2DCB8" color="#9A5B13" label="Pending Review" />
                        )}
                      </td>

                      <td style={{ padding: "12px 12px", color: "#30283A", fontFamily: "var(--font-mono)", fontSize: "12.5px", whiteSpace: "nowrap" }}>
                        {invoiceNumber}
                      </td>

                      <td
                        style={{
                          padding: "12px 12px",
                          color: "#30283A",
                          fontWeight: "500",
                          maxWidth: "180px",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                        title={vendorName}
                      >
                        {vendorName}
                      </td>

                      <td style={{ padding: "12px 12px", fontWeight: "600", color: "#30283A", whiteSpace: "nowrap" }}>
                        {totalFormatted}
                      </td>

                      <td style={{ padding: "12px 16px", textAlign: "right", whiteSpace: "nowrap" }}>
                        <Link
                          to={`/review/${doc.id}`}
                          style={{
                            padding: "5px 12px",
                            backgroundColor: "#FFFFFF",
                            color: "#967BAF",
                            border: "1px solid #D8CBE6",
                            borderRadius: "6px",
                            fontWeight: "600",
                            fontSize: "12px",
                            display: "inline-flex",
                            alignItems: "center",
                            gap: "4px",
                            textDecoration: "none",
                          }}
                        >
                          Review
                          <ArrowRight size={12} />
                        </Link>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

function StatCard({ loading, icon, iconBg, title, value, description }) {
  return (
    <div
      style={{
        backgroundColor: "#FFFFFF",
        padding: "16px 18px",
        borderRadius: "10px",
        border: "1px solid #EAE5EF",
        boxShadow: "var(--shadow-xs)",
        display: "flex",
        flexDirection: "column",
        justifyContent: "space-between",
        minHeight: "108px",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "10px", gap: "8px" }}>
        <span style={{ fontSize: "12.5px", fontWeight: "500", color: "#6F6878" }}>
          {title}
        </span>
        <span
          style={{
            width: "30px",
            height: "30px",
            borderRadius: "7px",
            backgroundColor: iconBg,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            flexShrink: 0,
          }}
        >
          {icon}
        </span>
      </div>

      <div>
        {loading ? (
          <Skeleton height={28} width={64} style={{ marginBottom: "6px" }} />
        ) : (
          <div style={{ fontSize: "24px", fontWeight: "700", color: "#30283A", lineHeight: 1.15, marginBottom: "4px" }}>
            {value}
          </div>
        )}
        <div style={{ fontSize: "12px", color: "#6F6878" }}>{description}</div>
      </div>
    </div>
  );
}

function StatusProgressRow({ label, count, percentage, color }) {
  return (
    <div>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: "12.5px", marginBottom: "5px" }}>
        <span style={{ color: "#30283A", fontWeight: "500" }}>{label}</span>
        <span style={{ color: "#6F6878", fontWeight: "600" }}>
          {count} <span style={{ fontWeight: "400" }}>({percentage}%)</span>
        </span>
      </div>
      <div
        style={{
          height: "7px",
          borderRadius: "9999px",
          backgroundColor: "#EFEAF5",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            width: `${Math.min(100, Math.max(0, percentage))}%`,
            height: "100%",
            backgroundColor: color,
            borderRadius: "9999px",
            transition: "width 0.25s ease",
          }}
        />
      </div>
    </div>
  );
}

function StatusBadge({ bg, border, color, label }) {
  return (
    <span
      style={{
        padding: "3px 9px",
        borderRadius: "9999px",
        backgroundColor: bg,
        color,
        border: `1px solid ${border}`,
        fontWeight: "600",
        fontSize: "11.5px",
      }}
    >
      {label}
    </span>
  );
}

function Skeleton({ height = 20, width = "100%", style = {} }) {
  return (
    <div
      style={{
        height: typeof height === "number" ? `${height}px` : height,
        width: typeof width === "number" ? `${width}px` : width,
        borderRadius: "6px",
        backgroundColor: "#EAE5EF",
        opacity: 0.65,
        ...style,
      }}
    />
  );
}
