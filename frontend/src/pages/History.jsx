import { useEffect, useState, useCallback, useMemo } from "react";
import { Link } from "react-router-dom";
import {
  Search,
  RefreshCw,
  Filter,
  FileText,
  CheckCircle2,
  AlertTriangle,
  Eye,
  Download,
  Trash2,
  ArrowRight,
  X,
  ExternalLink,
  Copy,
  Upload,
} from "lucide-react";
import { getDocuments, deleteDocument, getStats, getDocumentFileUrl } from "../services/api";

export default function History() {
  const [documents, setDocuments] = useState([]);
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [successBanner, setSuccessBanner] = useState("");
  const [lastUpdated, setLastUpdated] = useState(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [methodFilter, setMethodFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");
  const [verificationFilter, setVerificationFilter] = useState("all");
  const [sortBy, setSortBy] = useState("date_desc");

  const [selectedDoc, setSelectedDoc] = useState(null);
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [isDeleting, setIsDeleting] = useState(false);
  const [copiedKey, setCopiedKey] = useState(null);

  const loadData = useCallback(async (isRefresh = false) => {
    if (isRefresh) setRefreshing(true);
    setError("");

    try {
      const [statsData, docsData] = await Promise.all([
        getStats().catch(() => null),
        getDocuments({ limit: 100 }).catch(() => ({ documents: [] })),
      ]);

      setStats(statsData);
      setDocuments(docsData?.documents || []);
      setLastUpdated(new Date());
    } catch {
      setError("Failed to load document records from backend. Verify the server is running.");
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
          getStats().catch(() => null),
          getDocuments({ limit: 100 }).catch(() => ({ documents: [] })),
        ]);
        if (active) {
          setStats(statsData);
          setDocuments(docsData?.documents || []);
          setLastUpdated(new Date());
          setError("");
        }
      } catch {
        if (active) {
          setError("Failed to load document records from backend. Verify the server is running.");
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

  const handleDeleteConfirm = async () => {
    if (!deleteTarget) return;

    setIsDeleting(true);
    try {
      await deleteDocument(deleteTarget.id);
      setSuccessBanner(`Document "${deleteTarget.filename}" deleted successfully.`);
      setTimeout(() => setSuccessBanner(""), 4500);

      if (selectedDoc && selectedDoc.id === deleteTarget.id) {
        setSelectedDoc(null);
      }

      setDeleteTarget(null);
      await loadData(false);
    } catch (err) {
      alert(`Deletion failed: ${err.message}`);
    } finally {
      setIsDeleting(false);
    }
  };

  const handleExportJSON = (doc) => {
    const data = JSON.stringify(doc, null, 2);
    const blob = new Blob([data], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = doc.filename ? `${doc.filename}.json` : "document-metadata.json";
    link.click();
    URL.revokeObjectURL(url);
  };

  const handleCopy = (text, key) => {
    if (!navigator.clipboard || !text) return;
    navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1800);
  };

  const filteredDocuments = useMemo(() => {
    let result = documents.filter((doc) => {
      const activeFields = doc.invoice_fields || doc.extracted_fields || {};
      const src = (doc.text_source || "").toLowerCase();

      if (methodFilter === "pymupdf" && !src.includes("pymupdf")) return false;
      if (methodFilter === "easyocr" && !src.includes("easyocr")) return false;
      if (methodFilter === "Invoice" && doc.document_type !== "Invoice") return false;
      if (methodFilter === "Form" && doc.document_type !== "Form") return false;
      if (methodFilter === "Unknown" && doc.document_type && doc.document_type !== "Unknown") return false;

      if (statusFilter === "processed" && doc.processing_status !== "processed") return false;
      if (statusFilter === "failed" && doc.processing_status !== "failed") return false;

      if (verificationFilter === "verified" && !doc.verified) return false;
      if (verificationFilter === "pending" && doc.verified) return false;

      if (searchQuery.trim()) {
        const q = searchQuery.toLowerCase().trim();
        const filename = (doc.filename || "").toLowerCase();
        const docType = (doc.document_type || "").toLowerCase();
        const vendor = (activeFields.vendor_name || activeFields.company_name || doc.extracted_fields?.form_type || "").toLowerCase();
        const customer = (activeFields.customer_name || "").toLowerCase();
        const invNum = (activeFields.invoice_number || "").toLowerCase();
        const gstin = (
          activeFields.vendor_gstin ||
          activeFields.customer_gstin ||
          activeFields.gst_number ||
          ""
        ).toLowerCase();
        const docId = (doc.id || "").toLowerCase();

        return (
          filename.includes(q) ||
          docType.includes(q) ||
          vendor.includes(q) ||
          customer.includes(q) ||
          invNum.includes(q) ||
          gstin.includes(q) ||
          docId.includes(q)
        );
      }

      return true;
    });

    result = [...result].sort((a, b) => {
      if (sortBy === "date_desc") {
        return new Date(b.uploaded_at || 0) - new Date(a.uploaded_at || 0);
      }
      if (sortBy === "date_asc") {
        return new Date(a.uploaded_at || 0) - new Date(b.uploaded_at || 0);
      }
      if (sortBy === "amount_desc" || sortBy === "amount_asc") {
        const getAmt = (d) => {
          const f = d.invoice_fields || d.extracted_fields || {};
          const val = f.total_amount || f.subtotal || 0;
          const num = typeof val === "string" ? parseFloat(val.replace(/[^0-9.-]/g, "")) : Number(val);
          return isNaN(num) ? 0 : num;
        };
        const amtA = getAmt(a);
        const amtB = getAmt(b);
        return sortBy === "amount_desc" ? amtB - amtA : amtA - amtB;
      }
      if (sortBy === "name_asc") {
        return (a.filename || "").localeCompare(b.filename || "");
      }
      if (sortBy === "name_desc") {
        return (b.filename || "").localeCompare(a.filename || "");
      }
      return 0;
    });

    return result;
  }, [documents, searchQuery, methodFilter, statusFilter, verificationFilter, sortBy]);

  const hasActiveFilters =
    searchQuery.trim() !== "" ||
    methodFilter !== "all" ||
    statusFilter !== "all" ||
    verificationFilter !== "all" ||
    sortBy !== "date_desc";

  const clearAllFilters = () => {
    setSearchQuery("");
    setMethodFilter("all");
    setStatusFilter("all");
    setVerificationFilter("all");
    setSortBy("date_desc");
  };

  const totalBackendDocs = stats?.total_documents ?? documents.length;
  const verifiedCount = stats?.verified ?? documents.filter((d) => d.verified).length;
  const pendingCount = stats?.unverified ?? documents.filter((d) => !d.verified).length;
  const invoiceCount =
    stats?.by_type?.Invoice ?? documents.filter((d) => d.document_type === "Invoice").length;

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
            Document History
          </h2>
          <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "10px" }}>
            <p style={{ color: "#6F6878", fontSize: "13.5px", margin: 0 }}>
              Search, filter, inspect, export JSON, or manage all ingested documents.
            </p>
            {lastUpdated && (
              <span style={{ fontSize: "12px", color: "#6F6878" }}>
                • Synced {lastUpdated.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
              </span>
            )}
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
          <button
            type="button"
            onClick={() => loadData(true)}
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
              fontWeight: "500",
              fontSize: "13px",
              boxShadow: "var(--shadow-xs)",
              cursor: refreshing || loading ? "not-allowed" : "pointer",
            }}
          >
            <RefreshCw
              size={14}
              color="#6F6878"
              style={{ animation: refreshing || loading ? "spin 0.9s linear infinite" : "none" }}
            />
            {refreshing ? "Refreshing..." : "Refresh"}
          </button>

          <Link
            to="/upload"
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "7px",
              padding: "8px 16px",
              backgroundColor: "#967BAF",
              color: "#FFFFFF",
              textDecoration: "none",
              borderRadius: "8px",
              fontWeight: "600",
              fontSize: "13px",
            }}
          >
            <Upload size={14} color="#FFFFFF" />
            Upload Document
          </Link>
        </div>
      </div>

      {successBanner && (
        <div
          style={{
            backgroundColor: "#EEF7F3",
            border: "1px solid #CBE3D7",
            color: "#2E6F56",
            padding: "11px 16px",
            borderRadius: "8px",
            fontSize: "13px",
            display: "flex",
            alignItems: "center",
            gap: "8px",
          }}
        >
          <CheckCircle2 size={16} />
          <span>{successBanner}</span>
        </div>
      )}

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
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <AlertTriangle size={16} />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={() => loadData(true)}
            style={{ background: "none", border: "none", color: "#B43C4E", textDecoration: "underline", fontSize: "12.5px", fontWeight: "600" }}
          >
            Retry
          </button>
        </div>
      )}

      {/* Quick Filter Summary Cards */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))",
          gap: "14px",
        }}
      >
        <MetricCard
          title="Total Documents"
          value={totalBackendDocs}
          subtitle="All records in database"
          active={methodFilter === "all" && verificationFilter === "all" && statusFilter === "all"}
          badge="All"
          onClick={clearAllFilters}
        />
        <MetricCard
          title="Verified"
          value={verifiedCount}
          subtitle="Reviewed and approved"
          active={verificationFilter === "verified"}
          badge="Verified"
          onClick={() => setVerificationFilter(verificationFilter === "verified" ? "all" : "verified")}
        />
        <MetricCard
          title="Pending Review"
          value={pendingCount}
          subtitle="Awaiting human review"
          active={verificationFilter === "pending"}
          badge="Queue"
          onClick={() => setVerificationFilter(verificationFilter === "pending" ? "all" : "pending")}
        />
        <MetricCard
          title="Invoices Classified"
          value={invoiceCount}
          subtitle="Keyword-matched invoices"
          active={methodFilter === "Invoice"}
          badge="Category"
          onClick={() => setMethodFilter(methodFilter === "Invoice" ? "all" : "Invoice")}
        />
      </div>

      {/* Search & Filters Card */}
      <div
        style={{
          backgroundColor: "#FFFFFF",
          padding: "16px 18px",
          borderRadius: "10px",
          border: "1px solid #EAE5EF",
          boxShadow: "var(--shadow-xs)",
        }}
      >
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            gap: "10px",
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <div style={{ position: "relative", flex: "1 1 280px", minWidth: "240px" }}>
            <Search
              size={15}
              color="#6F6878"
              style={{ position: "absolute", left: "11px", top: "50%", transform: "translateY(-50%)", pointerEvents: "none" }}
            />
            <input
              type="text"
              placeholder="Search filename, vendor, customer, invoice #, or GSTIN..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{
                width: "100%",
                padding: "8px 32px 8px 34px",
                border: "1px solid #EAE5EF",
                borderRadius: "7px",
                fontSize: "13px",
                color: "#30283A",
                backgroundColor: "#FFFFFF",
                outline: "none",
              }}
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                aria-label="Clear Search"
                style={{
                  position: "absolute",
                  right: "8px",
                  top: "50%",
                  transform: "translateY(-50%)",
                  background: "none",
                  border: "none",
                  color: "#6F6878",
                  padding: "4px",
                  display: "flex",
                }}
              >
                <X size={14} />
              </button>
            )}
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", alignItems: "center" }}>
            <select value={methodFilter} onChange={(e) => setMethodFilter(e.target.value)} aria-label="Filter by source or category" style={selectStyle}>
              <option value="all">All Categories & Sources</option>
              <option value="Invoice">Category: Invoice</option>
              <option value="Form">Category: Form</option>
              <option value="Unknown">Category: Unknown</option>
              <option value="pymupdf">Source: PyMuPDF</option>
              <option value="easyocr">Source: EasyOCR</option>
            </select>

            <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)} aria-label="Filter by processing status" style={selectStyle}>
              <option value="all">All Statuses</option>
              <option value="processed">Processed</option>
              <option value="failed">Failed</option>
            </select>

            <select value={verificationFilter} onChange={(e) => setVerificationFilter(e.target.value)} aria-label="Filter by verification status" style={selectStyle}>
              <option value="all">All Verification</option>
              <option value="verified">Verified Only</option>
              <option value="pending">Pending Review</option>
            </select>

            <select value={sortBy} onChange={(e) => setSortBy(e.target.value)} aria-label="Sort documents" style={selectStyle}>
              <option value="date_desc">Newest First</option>
              <option value="date_asc">Oldest First</option>
              <option value="amount_desc">Amount (High to Low)</option>
              <option value="amount_asc">Amount (Low to High)</option>
              <option value="name_asc">Filename (A to Z)</option>
              <option value="name_desc">Filename (Z to A)</option>
            </select>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={clearAllFilters}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "4px",
                  padding: "7px 11px",
                  fontSize: "12px",
                  fontWeight: "600",
                  color: "#B43C4E",
                  backgroundColor: "#FDF1F3",
                  border: "1px solid #F4CCD2",
                  borderRadius: "7px",
                }}
              >
                <X size={12} />
                Clear
              </button>
            )}
          </div>
        </div>

        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            flexWrap: "wrap",
            gap: "8px",
            marginTop: "12px",
            paddingTop: "10px",
            borderTop: "1px solid #EAE5EF",
            fontSize: "12px",
            color: "#6F6878",
          }}
        >
          <div>
            Showing <strong style={{ color: "#30283A" }}>{filteredDocuments.length}</strong> of{" "}
            <strong style={{ color: "#30283A" }}>{documents.length}</strong> documents
          </div>

          <div style={{ display: "flex", gap: "6px", alignItems: "center", flexWrap: "wrap" }}>
            <FilterChip label="All" active={!hasActiveFilters} onClick={clearAllFilters} />
            <FilterChip
              label="Pending Review"
              active={verificationFilter === "pending"}
              onClick={() => setVerificationFilter(verificationFilter === "pending" ? "all" : "pending")}
            />
            <FilterChip
              label="Verified"
              active={verificationFilter === "verified"}
              onClick={() => setVerificationFilter(verificationFilter === "verified" ? "all" : "verified")}
            />
            <FilterChip
              label="Invoices"
              active={methodFilter === "Invoice"}
              onClick={() => setMethodFilter(methodFilter === "Invoice" ? "all" : "Invoice")}
            />
            <FilterChip
              label="Forms"
              active={methodFilter === "Form"}
              onClick={() => setMethodFilter(methodFilter === "Form" ? "all" : "Form")}
            />
          </div>
        </div>
      </div>

      {/* Archive Table */}
      <div
        style={{
          backgroundColor: "#FFFFFF",
          borderRadius: "10px",
          border: "1px solid #EAE5EF",
          boxShadow: "var(--shadow-xs)",
          overflow: "hidden",
        }}
      >
        {loading ? (
          <TableSkeleton />
        ) : filteredDocuments.length === 0 ? (
          <EmptyState hasFilters={hasActiveFilters} totalDocs={documents.length} onClearFilters={clearAllFilters} />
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
                  <th style={{ padding: "12px 16px", fontWeight: "600" }}>Document</th>
                  <th style={{ padding: "12px 12px", fontWeight: "600" }}>Type</th>
                  <th style={{ padding: "12px 12px", fontWeight: "600" }}>Uploaded</th>
                  <th style={{ padding: "12px 12px", fontWeight: "600" }}>Method</th>
                  <th style={{ padding: "12px 12px", fontWeight: "600" }}>Status</th>
                  <th style={{ padding: "12px 12px", fontWeight: "600" }}>Verification</th>
                  <th style={{ padding: "12px 12px", fontWeight: "600" }}>Vendor</th>
                  <th style={{ padding: "12px 12px", fontWeight: "600" }}>Invoice #</th>
                  <th style={{ padding: "12px 12px", fontWeight: "600" }}>Amount</th>
                  <th style={{ padding: "12px 16px", fontWeight: "600", textAlign: "right" }}>Actions</th>
                </tr>
              </thead>
              <tbody>
                {filteredDocuments.map((doc) => {
                  const activeFields = doc.invoice_fields || doc.extracted_fields || {};
                  const sourceLabel =
                    doc.text_source === "pymupdf"
                      ? "PyMuPDF"
                      : doc.text_source === "easyocr"
                      ? "EasyOCR"
                      : doc.text_source === "pymupdf+easyocr"
                      ? "PyMuPDF + EasyOCR"
                      : "Rule-Based";

                  const vendorName =
                    activeFields.vendor_name ||
                    activeFields.company_name ||
                    doc.extracted_fields?.form_type ||
                    null;
                  const invoiceNumber =
                    doc.document_type === "Form"
                      ? doc.extracted_fields?.["Application Number"] || "Form"
                      : activeFields.invoice_number && activeFields.invoice_number !== "Not found"
                      ? activeFields.invoice_number
                      : null;
                  const rawAmount = activeFields.total_amount || activeFields.subtotal || null;
                  const currency =
                    activeFields.currency && activeFields.currency !== "Not found"
                      ? activeFields.currency
                      : rawAmount
                      ? "₹"
                      : "";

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
                              color: "#967BAF",
                              display: "flex",
                              alignItems: "center",
                              justifyContent: "center",
                              flexShrink: 0,
                            }}
                          >
                            <FileText size={14} />
                          </span>
                          <div>
                            <button
                              type="button"
                              onClick={() => setSelectedDoc(doc)}
                              style={{
                                background: "none",
                                border: "none",
                                padding: 0,
                                fontWeight: "600",
                                color: "#30283A",
                                fontSize: "13px",
                                textAlign: "left",
                              }}
                              title="Inspect document details"
                            >
                              {doc.filename}
                            </button>
                            <div style={{ fontSize: "11px", color: "#6F6878" }}>
                              {doc.page_count ? `${doc.page_count} page${doc.page_count > 1 ? "s" : ""}` : "1 page"} •{" "}
                              <span style={{ fontFamily: "var(--font-mono)" }}>{doc.id ? doc.id.slice(0, 8) : ""}</span>
                            </div>
                          </div>
                        </div>
                      </td>

                      <td style={{ padding: "12px 12px", color: "#6F6878", whiteSpace: "nowrap" }}>
                        {doc.document_type || "Invoice"}
                      </td>

                      <td style={{ padding: "12px 12px", color: "#6F6878", whiteSpace: "nowrap" }}>
                        {formattedDate}
                      </td>

                      <td style={{ padding: "12px 12px", whiteSpace: "nowrap" }}>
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
                          {sourceLabel}
                        </span>
                      </td>

                      <td style={{ padding: "12px 12px", whiteSpace: "nowrap" }}>
                        {doc.processing_status === "processed" ? (
                          <span style={{ color: "#2E6F56", fontWeight: "600", fontSize: "12px" }}>Processed</span>
                        ) : (
                          <span style={{ color: "#B43C4E", fontWeight: "600", fontSize: "12px" }}>Failed</span>
                        )}
                      </td>

                      <td style={{ padding: "12px 12px", whiteSpace: "nowrap" }}>
                        <span
                          style={{
                            padding: "3px 9px",
                            borderRadius: "9999px",
                            backgroundColor: doc.verified ? "#EEF7F3" : "#FDF7ED",
                            color: doc.verified ? "#2E6F56" : "#9A5B13",
                            border: `1px solid ${doc.verified ? "#CBE3D7" : "#F2DCB8"}`,
                            fontWeight: "600",
                            fontSize: "11.5px",
                          }}
                        >
                          {doc.verified ? "Verified" : "Pending Review"}
                        </span>
                      </td>

                      <td
                        style={{
                          padding: "12px 12px",
                          maxWidth: "170px",
                          whiteSpace: "nowrap",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          color: vendorName && vendorName !== "Not found" ? "#30283A" : "#9B93A4",
                          fontWeight: "500",
                        }}
                        title={vendorName || ""}
                      >
                        {vendorName && vendorName !== "Not found" ? vendorName : "—"}
                      </td>

                      <td style={{ padding: "12px 12px", fontFamily: "var(--font-mono)", fontSize: "12px", color: "#30283A", whiteSpace: "nowrap" }}>
                        {invoiceNumber && invoiceNumber !== "Not found" ? invoiceNumber : "—"}
                      </td>

                      <td style={{ padding: "12px 12px", fontWeight: "600", color: "#30283A", whiteSpace: "nowrap" }}>
                        {rawAmount && rawAmount !== "Not found" ? `${currency ? `${currency} ` : ""}${rawAmount}` : "—"}
                      </td>

                      <td style={{ padding: "12px 16px", textAlign: "right", whiteSpace: "nowrap" }}>
                        <div style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
                          <Link
                            to={`/review/${doc.id}`}
                            style={{
                              display: "inline-flex",
                              alignItems: "center",
                              gap: "4px",
                              padding: "5px 10px",
                              backgroundColor: doc.verified ? "#FFFFFF" : "#967BAF",
                              color: doc.verified ? "#30283A" : "#FFFFFF",
                              border: doc.verified ? "1px solid #EAE5EF" : "none",
                              borderRadius: "6px",
                              fontSize: "12px",
                              fontWeight: "600",
                              textDecoration: "none",
                            }}
                          >
                            <span>{doc.verified ? "Review" : "Verify"}</span>
                            <ArrowRight size={12} />
                          </Link>

                          <button type="button" onClick={() => setSelectedDoc(doc)} aria-label={`View details for ${doc.filename}`} style={iconBtnStyle} title="Inspect fields">
                            <Eye size={14} color="#6F6878" />
                          </button>

                          <button type="button" onClick={() => handleExportJSON(doc)} aria-label={`Export JSON for ${doc.filename}`} style={iconBtnStyle} title="Export JSON">
                            <Download size={14} color="#6F6878" />
                          </button>

                          <button
                            type="button"
                            onClick={() => setDeleteTarget({ id: doc.id, filename: doc.filename })}
                            aria-label={`Delete ${doc.filename}`}
                            style={{ ...iconBtnStyle, borderColor: "#F4CCD2" }}
                            title="Delete document"
                          >
                            <Trash2 size={14} color="#B43C4E" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {selectedDoc && (
        <DocumentDetailsModal
          doc={selectedDoc}
          onClose={() => setSelectedDoc(null)}
          onExport={() => handleExportJSON(selectedDoc)}
          onDelete={() => setDeleteTarget({ id: selectedDoc.id, filename: selectedDoc.filename })}
          copiedKey={copiedKey}
          onCopy={handleCopy}
        />
      )}

      {deleteTarget && (
        <DeleteConfirmationModal
          filename={deleteTarget.filename}
          isDeleting={isDeleting}
          onConfirm={handleDeleteConfirm}
          onCancel={() => setDeleteTarget(null)}
        />
      )}
    </div>
  );
}

const selectStyle = {
  padding: "7px 10px",
  fontSize: "12.5px",
  border: "1px solid #EAE5EF",
  borderRadius: "7px",
  backgroundColor: "#FFFFFF",
  color: "#30283A",
  outline: "none",
  cursor: "pointer",
};

const iconBtnStyle = {
  padding: "5px 8px",
  backgroundColor: "#FFFFFF",
  border: "1px solid #EAE5EF",
  borderRadius: "6px",
  display: "inline-flex",
  alignItems: "center",
  justifyContent: "center",
};

function MetricCard({ title, value, subtitle, active, badge, onClick }) {
  return (
    <div
      onClick={onClick}
      style={{
        backgroundColor: "#FFFFFF",
        padding: "16px 18px",
        borderRadius: "10px",
        border: active ? "1.5px solid #967BAF" : "1px solid #EAE5EF",
        boxShadow: "var(--shadow-xs)",
        cursor: "pointer",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
        <span style={{ fontSize: "12.5px", color: "#6F6878", fontWeight: "500" }}>{title}</span>
        <span
          style={{
            padding: "2px 8px",
            fontSize: "11px",
            fontWeight: "600",
            borderRadius: "9999px",
            backgroundColor: active ? "#EEE7F5" : "#F8F7FB",
            color: active ? "#40334F" : "#6F6878",
          }}
        >
          {badge}
        </span>
      </div>
      <div style={{ fontSize: "24px", fontWeight: "700", color: "#30283A", lineHeight: 1.15, marginBottom: "3px" }}>
        {value}
      </div>
      <div style={{ fontSize: "12px", color: "#6F6878" }}>{subtitle}</div>
    </div>
  );
}

function FilterChip({ label, active, onClick }) {
  return (
    <button
      type="button"
      onClick={onClick}
      style={{
        padding: "3px 10px",
        borderRadius: "9999px",
        fontSize: "11.5px",
        fontWeight: "600",
        border: active ? "1px solid #967BAF" : "1px solid #EAE5EF",
        backgroundColor: active ? "#EEE7F5" : "#FFFFFF",
        color: active ? "#40334F" : "#6F6878",
      }}
    >
      {label}
    </button>
  );
}

function TableSkeleton() {
  return (
    <div style={{ padding: "18px" }}>
      {[1, 2, 3, 4].map((i) => (
        <div key={i} style={{ height: "38px", borderRadius: "6px", backgroundColor: "#EAE5EF", opacity: 0.6, marginBottom: "10px" }} />
      ))}
    </div>
  );
}

function EmptyState({ hasFilters, totalDocs, onClearFilters }) {
  return (
    <div style={{ padding: "48px 20px", textAlign: "center" }}>
      <div
        style={{
          width: "42px",
          height: "42px",
          borderRadius: "10px",
          backgroundColor: "#EEE7F5",
          border: "1px solid #D8CBE6",
          color: "#967BAF",
          display: "inline-flex",
          alignItems: "center",
          justifyContent: "center",
          marginBottom: "12px",
        }}
      >
        <Filter size={20} />
      </div>
      <h3 style={{ fontSize: "15px", fontWeight: "600", color: "#30283A", margin: "0 0 4px" }}>
        {hasFilters ? "No matching documents found" : "Archive is empty"}
      </h3>
      <p style={{ fontSize: "13px", color: "#6F6878", margin: "0 0 16px" }}>
        {hasFilters ? "No documents match your active filters." : "Upload a PDF or image to populate the archive."}
      </p>
      {hasFilters ? (
        <button
          type="button"
          onClick={onClearFilters}
          style={{
            padding: "8px 16px",
            backgroundColor: "#967BAF",
            color: "#FFFFFF",
            border: "none",
            borderRadius: "7px",
            fontSize: "13px",
            fontWeight: "600",
          }}
        >
          Reset Filters
        </button>
      ) : (
        <Link
          to="/upload"
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: "6px",
            padding: "8px 16px",
            backgroundColor: "#967BAF",
            color: "#FFFFFF",
            textDecoration: "none",
            borderRadius: "7px",
            fontSize: "13px",
            fontWeight: "600",
          }}
        >
          Upload Document
        </Link>
      )}
      {hasFilters && totalDocs > 0 && (
        <div style={{ marginTop: "10px", fontSize: "12px", color: "#6F6878" }}>
          {totalDocs} total documents in database
        </div>
      )}
    </div>
  );
}

function DocumentDetailsModal({ doc, onClose, onExport, onDelete, copiedKey, onCopy }) {
  const [activeTab, setActiveTab] = useState("fields");

  const activeFields = doc.invoice_fields || doc.extracted_fields || {};
  const sourceLabel =
    doc.text_source === "pymupdf"
      ? "PyMuPDF"
      : doc.text_source === "easyocr"
      ? "OpenCV + EasyOCR"
      : doc.text_source === "pymupdf+easyocr"
      ? "PyMuPDF + EasyOCR"
      : "Rule-Based";

  const fileUrl = getDocumentFileUrl(doc.id);

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        backgroundColor: "rgba(48, 37, 42, 0.48)",
        zIndex: 1000,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "20px",
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        style={{
          backgroundColor: "#FFFFFF",
          borderRadius: "12px",
          border: "1px solid #EAE5EF",
          width: "100%",
          maxWidth: "820px",
          maxHeight: "90vh",
          display: "flex",
          flexDirection: "column",
          boxShadow: "0 12px 32px rgba(48, 37, 42, 0.2)",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            padding: "16px 20px",
            borderBottom: "1px solid #EAE5EF",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "flex-start",
            backgroundColor: "#FCFBFE",
          }}
        >
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: "8px", marginBottom: "4px" }}>
              <FileText size={16} color="#967BAF" />
              <h2 style={{ fontSize: "16px", fontWeight: "600", color: "#30283A", margin: 0 }}>
                {doc.filename}
              </h2>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "8px", fontSize: "12px", color: "#6F6878" }}>
              <span>ID: <code style={{ backgroundColor: "#EEE7F5", color: "#40334F", padding: "1px 5px", borderRadius: "4px" }}>{doc.id}</code></span>
              <button
                type="button"
                onClick={() => onCopy(doc.id, "doc-id")}
                style={{
                  background: "none",
                  border: "none",
                  padding: 0,
                  color: "#967BAF",
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "3px",
                  fontSize: "11.5px",
                  fontWeight: "600",
                }}
              >
                <Copy size={11} />
                {copiedKey === "doc-id" ? "Copied" : "Copy"}
              </button>
            </div>
          </div>

          <button type="button" onClick={onClose} aria-label="Close Modal" style={{ background: "none", border: "none", color: "#6F6878", padding: "4px" }}>
            <X size={18} />
          </button>
        </div>

        <div
          style={{
            padding: "10px 20px",
            backgroundColor: "#FFFFFF",
            borderBottom: "1px solid #EAE5EF",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: "10px",
          }}
        >
          <div style={{ display: "flex", gap: "6px" }}>
            <button
              type="button"
              onClick={() => setActiveTab("fields")}
              style={{
                padding: "6px 12px",
                borderRadius: "6px",
                fontSize: "12.5px",
                fontWeight: "600",
                border: "none",
                backgroundColor: activeTab === "fields" ? "#EEE7F5" : "transparent",
                color: activeTab === "fields" ? "#40334F" : "#6F6878",
              }}
            >
              Extracted Fields
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("json")}
              style={{
                padding: "6px 12px",
                borderRadius: "6px",
                fontSize: "12.5px",
                fontWeight: "600",
                border: "none",
                backgroundColor: activeTab === "json" ? "#EEE7F5" : "transparent",
                color: activeTab === "json" ? "#40334F" : "#6F6878",
              }}
            >
              Raw JSON
            </button>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <a
              href={fileUrl}
              target="_blank"
              rel="noreferrer"
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "4px",
                padding: "6px 11px",
                fontSize: "12px",
                fontWeight: "600",
                color: "#30283A",
                backgroundColor: "#FFFFFF",
                border: "1px solid #EAE5EF",
                borderRadius: "6px",
                textDecoration: "none",
              }}
            >
              <ExternalLink size={12} />
              Open File
            </a>

            <button
              type="button"
              onClick={onExport}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "4px",
                padding: "6px 11px",
                fontSize: "12px",
                fontWeight: "600",
                color: "#30283A",
                backgroundColor: "#FFFFFF",
                border: "1px solid #EAE5EF",
                borderRadius: "6px",
              }}
            >
              <Download size={12} />
              Export
            </button>

            <Link
              to={`/review/${doc.id}`}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "4px",
                padding: "6px 12px",
                fontSize: "12px",
                fontWeight: "600",
                color: "#FFFFFF",
                backgroundColor: "#967BAF",
                borderRadius: "6px",
                textDecoration: "none",
              }}
            >
              Verify
              <ArrowRight size={12} />
            </Link>

            <button
              type="button"
              onClick={onDelete}
              style={{
                padding: "6px 9px",
                backgroundColor: "#FDF1F3",
                color: "#B43C4E",
                border: "1px solid #F4CCD2",
                borderRadius: "6px",
                display: "inline-flex",
                alignItems: "center",
              }}
              title="Delete Document"
            >
              <Trash2 size={13} />
            </button>
          </div>
        </div>

        <div style={{ padding: "18px 20px", overflowY: "auto", flex: 1 }}>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))",
              gap: "10px",
              padding: "12px 14px",
              backgroundColor: "#FCFBFE",
              borderRadius: "8px",
              border: "1px solid #EAE5EF",
              marginBottom: "18px",
            }}
          >
            <div>
              <span style={{ fontSize: "11px", color: "#6F6878", display: "block" }}>Source Engine</span>
              <strong style={{ fontSize: "13px", color: "#30283A" }}>
                {sourceLabel}
              </strong>
            </div>
            <div>
              <span style={{ fontSize: "11px", color: "#6F6878", display: "block" }}>Status</span>
              <strong style={{ fontSize: "13px", color: doc.processing_status === "processed" ? "#2E6F56" : "#B43C4E" }}>
                {doc.processing_status || "processed"}
              </strong>
            </div>
            <div>
              <span style={{ fontSize: "11px", color: "#6F6878", display: "block" }}>Verification</span>
              <strong style={{ fontSize: "13px", color: doc.verified ? "#2E6F56" : "#9A5B13" }}>
                {doc.verified ? "Verified" : "Pending"}
              </strong>
            </div>
            <div>
              <span style={{ fontSize: "11px", color: "#6F6878", display: "block" }}>Score</span>
              <strong style={{ fontSize: "13px", color: "#30283A" }}>
                {doc.coverage_score ?? doc.confidence_score ?? 0}%
              </strong>
            </div>
            <div>
              <span style={{ fontSize: "11px", color: "#6F6878", display: "block" }}>Pages</span>
              <strong style={{ fontSize: "13px", color: "#30283A" }}>{doc.page_count || 1}</strong>
            </div>
          </div>

          {activeTab === "fields" ? (
            <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
              <FieldSection title="Parties & Entities">
                <FieldDetailCard label="Vendor Name" value={activeFields.vendor_name || activeFields.company_name} onCopy={onCopy} copyKey="modal-vendor" copiedKey={copiedKey} />
                <FieldDetailCard label="Customer Name" value={activeFields.customer_name} onCopy={onCopy} copyKey="modal-customer" copiedKey={copiedKey} />
                <FieldDetailCard label="Vendor GSTIN" value={activeFields.vendor_gstin || activeFields.gst_number} onCopy={onCopy} copyKey="modal-vgst" copiedKey={copiedKey} />
                <FieldDetailCard label="Customer GSTIN" value={activeFields.customer_gstin} onCopy={onCopy} copyKey="modal-cgst-num" copiedKey={copiedKey} />
              </FieldSection>

              <FieldSection title="Invoice Details">
                <FieldDetailCard label="Invoice Number" value={activeFields.invoice_number} onCopy={onCopy} copyKey="modal-invnum" copiedKey={copiedKey} />
                <FieldDetailCard label="Invoice Date" value={activeFields.invoice_date} onCopy={onCopy} copyKey="modal-date" copiedKey={copiedKey} />
                <FieldDetailCard label="Due Date" value={activeFields.due_date} onCopy={onCopy} copyKey="modal-duedate" copiedKey={copiedKey} />
                <FieldDetailCard label="PO Number" value={activeFields.po_number} onCopy={onCopy} copyKey="modal-po" copiedKey={copiedKey} />
              </FieldSection>

              <FieldSection title="Financial Breakdown">
                <FieldDetailCard label="Subtotal" value={activeFields.subtotal ? `${activeFields.currency || "₹"} ${activeFields.subtotal}` : undefined} onCopy={onCopy} copyKey="modal-subtotal" copiedKey={copiedKey} />
                <FieldDetailCard label="CGST" value={activeFields.cgst ? `${activeFields.currency || "₹"} ${activeFields.cgst}` : undefined} onCopy={onCopy} copyKey="modal-cgst" copiedKey={copiedKey} />
                <FieldDetailCard label="SGST" value={activeFields.sgst ? `${activeFields.currency || "₹"} ${activeFields.sgst}` : undefined} onCopy={onCopy} copyKey="modal-sgst" copiedKey={copiedKey} />
                <FieldDetailCard label="Total Tax" value={activeFields.total_tax ? `${activeFields.currency || "₹"} ${activeFields.total_tax}` : undefined} onCopy={onCopy} copyKey="modal-tax" copiedKey={copiedKey} />
                <FieldDetailCard label="Total Amount" value={activeFields.total_amount ? `${activeFields.currency || "₹"} ${activeFields.total_amount}` : undefined} highlight onCopy={onCopy} copyKey="modal-total" copiedKey={copiedKey} />
                <FieldDetailCard label="Currency" value={activeFields.currency} onCopy={onCopy} copyKey="modal-curr" copiedKey={copiedKey} />
              </FieldSection>
            </div>
          ) : (
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
                <span style={{ fontSize: "12px", color: "#6F6878", fontWeight: "600" }}>Document Metadata JSON</span>
                <button
                  type="button"
                  onClick={() => onCopy(JSON.stringify(doc, null, 2), "modal-json")}
                  style={{
                    background: "none",
                    border: "none",
                    color: "#967BAF",
                    fontSize: "12px",
                    fontWeight: "600",
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "4px",
                  }}
                >
                  <Copy size={12} />
                  {copiedKey === "modal-json" ? "Copied" : "Copy JSON"}
                </button>
              </div>
              <pre
                style={{
                  backgroundColor: "#F8F7FB",
                  color: "#30283A",
                  border: "1px solid #EAE5EF",
                  padding: "14px",
                  borderRadius: "8px",
                  fontSize: "12px",
                  fontFamily: "var(--font-mono)",
                  overflowX: "auto",
                  maxHeight: "340px",
                }}
              >
                {JSON.stringify(doc, null, 2)}
              </pre>
            </div>
          )}
        </div>

        <div
          style={{
            padding: "14px 20px",
            borderTop: "1px solid #EAE5EF",
            backgroundColor: "#FCFBFE",
            display: "flex",
            justifyContent: "flex-end",
            gap: "10px",
          }}
        >
          <button
            type="button"
            onClick={onClose}
            style={{
              padding: "7px 14px",
              backgroundColor: "#FFFFFF",
              border: "1px solid #EAE5EF",
              borderRadius: "7px",
              fontSize: "13px",
              fontWeight: "600",
              color: "#30283A",
            }}
          >
            Close
          </button>
          <Link
            to={`/review/${doc.id}`}
            style={{
              padding: "7px 16px",
              backgroundColor: "#967BAF",
              color: "#FFFFFF",
              borderRadius: "7px",
              fontSize: "13px",
              fontWeight: "600",
              textDecoration: "none",
              display: "inline-flex",
              alignItems: "center",
              gap: "5px",
            }}
          >
            Open in Verification
            <ArrowRight size={13} />
          </Link>
        </div>
      </div>
    </div>
  );
}

function FieldSection({ title, children }) {
  return (
    <div>
      <h3 style={{ fontSize: "12px", fontWeight: "600", color: "#6F6878", textTransform: "uppercase", letterSpacing: "0.04em", margin: "0 0 8px" }}>
        {title}
      </h3>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: "10px" }}>
        {children}
      </div>
    </div>
  );
}

function FieldDetailCard({ label, value, highlight = false, onCopy, copyKey, copiedKey }) {
  const displayVal = value && value !== "Not found" ? String(value) : "—";
  const isAvailable = displayVal !== "—";

  return (
    <div
      style={{
        padding: "10px 12px",
        borderRadius: "8px",
        backgroundColor: highlight ? "#F5F0FA" : "#FCFBFE",
        border: highlight ? "1px solid #D8CBE6" : "1px solid #EAE5EF",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "3px" }}>
        <span style={{ fontSize: "11px", color: highlight ? "#40334F" : "#6F6878", fontWeight: "600" }}>
          {label}
        </span>
        {isAvailable && onCopy && (
          <button
            type="button"
            onClick={() => onCopy(displayVal, copyKey)}
            style={{
              background: "none",
              border: "none",
              padding: 0,
              color: "#6F6878",
              fontSize: "10px",
              display: "flex",
              alignItems: "center",
              gap: "2px",
            }}
            title="Copy value"
          >
            <Copy size={11} />
            {copiedKey === copyKey ? "Copied" : ""}
          </button>
        )}
      </div>
      <div
        style={{
          fontSize: highlight ? "14.5px" : "13px",
          fontWeight: highlight ? "700" : "600",
          color: isAvailable ? (highlight ? "#40334F" : "#30283A") : "#9B93A4",
          wordBreak: "break-all",
        }}
      >
        {displayVal}
      </div>
    </div>
  );
}

function DeleteConfirmationModal({ filename, isDeleting, onConfirm, onCancel }) {
  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        backgroundColor: "rgba(48, 37, 42, 0.5)",
        zIndex: 1100,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: "20px",
      }}
    >
      <div
        style={{
          backgroundColor: "#FFFFFF",
          borderRadius: "12px",
          border: "1px solid #EAE5EF",
          width: "100%",
          maxWidth: "440px",
          padding: "22px",
          boxShadow: "0 12px 32px rgba(48, 37, 42, 0.2)",
        }}
      >
        <div style={{ display: "flex", alignItems: "flex-start", gap: "12px", marginBottom: "14px" }}>
          <div
            style={{
              width: "38px",
              height: "38px",
              borderRadius: "50%",
              backgroundColor: "#FDF1F3",
              color: "#B43C4E",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              flexShrink: 0,
            }}
          >
            <Trash2 size={18} />
          </div>
          <div>
            <h3 style={{ fontSize: "16px", fontWeight: "600", color: "#30283A", margin: "0 0 4px" }}>
              Delete Document Record
            </h3>
            <p style={{ fontSize: "13px", color: "#6F6878", margin: 0, lineHeight: 1.5 }}>
              Permanently delete <strong style={{ color: "#30283A" }}>{filename}</strong> and its extracted metadata and audit logs?
            </p>
          </div>
        </div>

        <div style={{ display: "flex", justifyContent: "flex-end", gap: "10px", marginTop: "18px" }}>
          <button
            type="button"
            onClick={onCancel}
            disabled={isDeleting}
            style={{
              padding: "8px 14px",
              backgroundColor: "#FFFFFF",
              border: "1px solid #EAE5EF",
              borderRadius: "7px",
              fontSize: "13px",
              fontWeight: "600",
              color: "#30283A",
            }}
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={onConfirm}
            disabled={isDeleting}
            style={{
              padding: "8px 16px",
              backgroundColor: "#B43C4E",
              border: "none",
              borderRadius: "7px",
              fontSize: "13px",
              fontWeight: "600",
              color: "#FFFFFF",
            }}
          >
            {isDeleting ? "Deleting..." : "Delete"}
          </button>
        </div>
      </div>
    </div>
  );
}
