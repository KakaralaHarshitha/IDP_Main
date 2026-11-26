import { useEffect, useState, useMemo } from "react";
import { useParams, useNavigate, Link } from "react-router-dom";
import {
  FileText,
  Sparkles,
  Loader2,
  CheckCircle2,
  AlertCircle,
  Table2,
  Calculator,
  ExternalLink,
  X,
  ArrowLeft,
  ArrowRight,
} from "lucide-react";
import {
  getDocument,
  getDocuments,
  updateDocument,
  verifyDocument,
  saveGroundTruth,
  getDocumentFileUrl,
  runLayoutLMExtraction,
  getAuditLog,
} from "../services/api";

export default function DocumentReview() {
  const { id: paramId } = useParams();
  const navigate = useNavigate();

  const [doc, setDoc] = useState(null);
  const [docList, setDocList] = useState([]);
  const [auditLog, setAuditLog] = useState([]);
  const [loading, setLoading] = useState(true);
  const [feedback, setFeedback] = useState({ type: "", message: "" });

  const [activeTab, setActiveTab] = useState("edit");
  const [fields, setFields] = useState({});
  const [verified, setVerified] = useState(false);
  const [hasUnsavedChanges, setHasUnsavedChanges] = useState(false);
  const [saving, setSaving] = useState(false);
  const [runningModel, setRunningModel] = useState(false);

  const [zoom, setZoom] = useState(100);
  const [currentPage, setCurrentPage] = useState(1);

  useEffect(() => {
    const handleBeforeUnload = (e) => {
      if (hasUnsavedChanges) {
        e.preventDefault();
        e.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => window.removeEventListener("beforeunload", handleBeforeUnload);
  }, [hasUnsavedChanges]);

  useEffect(() => {
    let active = true;

    async function fetchDocument() {
      try {
        let activeId = paramId;

        if (!activeId) {
          const recent = await getDocuments({ limit: 1 }).catch(() => ({ documents: [] }));
          if (recent.documents && recent.documents.length > 0) {
            activeId = recent.documents[0].id;
          } else {
            if (active) {
              setDoc(null);
              setLoading(false);
            }
            return;
          }
        }

        const [data, logs, allDocs] = await Promise.all([
          getDocument(activeId),
          getAuditLog(activeId).catch(() => []),
          getDocuments({ limit: 25 }).catch(() => ({ documents: [] })),
        ]);

        if (active) {
          setDoc(data);
          setVerified(Boolean(data.verified));
          setAuditLog(logs || []);
          setDocList(allDocs?.documents || []);
          setCurrentPage(1);

          const isLayoutLM =
            data.extraction_method === "layoutlm" ||
            Boolean(data.layoutlm_fields && Object.keys(data.layoutlm_fields).length > 0);

          const sourceFields =
            isLayoutLM && data.layoutlm_fields
              ? data.layoutlm_fields
              : data.invoice_fields || data.extracted_fields || {};

          const initialFields =
            data.verified && data.invoice_fields && Object.keys(data.invoice_fields).length > 0
              ? data.invoice_fields
              : sourceFields;

          setFields({
            vendor_name: initialFields.vendor_name || initialFields.company_name || "",
            customer_name: initialFields.customer_name || "",
            gst_number: initialFields.gst_number || "",
            customer_gst:
              initialFields.customer_gst ||
              initialFields.buyer_gstin ||
              initialFields.customer_gstin ||
              "",
            invoice_number: initialFields.invoice_number || "",
            invoice_date: initialFields.invoice_date || "",
            due_date: initialFields.due_date || "",
            gross_amount: initialFields.gross_amount || "",
            subtotal: initialFields.subtotal || "",
            cgst_amount: initialFields.cgst_amount || "",
            sgst_amount: initialFields.sgst_amount || "",
            tax_amount: initialFields.tax_amount || "",
            total_amount: initialFields.total_amount || "",
            currency: initialFields.currency || "",
          });
          setHasUnsavedChanges(false);
        }
      } catch (err) {
        if (active) {
          setFeedback({ type: "error", message: err.message || "Failed to load document." });
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    }

    fetchDocument();
    return () => {
      active = false;
    };
  }, [paramId]);

  const handleFieldChange = (key, value) => {
    setFields((prev) => ({
      ...prev,
      [key]: value,
      ...(key === "vendor_name" ? { company_name: value } : {}),
    }));
    setHasUnsavedChanges(true);
  };

  const handleSaveOnly = async () => {
    if (!doc || saving) return;
    setSaving(true);
    setFeedback({ type: "", message: "" });

    try {
      const updated = await updateDocument(doc.id, { invoice_fields: fields });
      const logs = await getAuditLog(doc.id).catch(() => []);
      setDoc(updated);
      setAuditLog(logs);
      setHasUnsavedChanges(false);
      setFeedback({ type: "success", message: "Draft saved and recorded in audit log." });
    } catch (err) {
      setFeedback({ type: "error", message: err.message || "Failed to save field modifications." });
    } finally {
      setSaving(false);
    }
  };

  const handleApprove = async () => {
    if (!doc || saving) return;
    setSaving(true);
    setFeedback({ type: "", message: "" });

    try {
      await updateDocument(doc.id, { invoice_fields: fields });
      const updated = await verifyDocument(doc.id, true);
      const logs = await getAuditLog(doc.id).catch(() => []);

      setDoc(updated);
      setVerified(true);
      setAuditLog(logs);
      setHasUnsavedChanges(false);
      setFeedback({ type: "success", message: "Document verified and approved." });
    } catch (err) {
      setFeedback({ type: "error", message: err.message || "Approval failed." });
    } finally {
      setSaving(false);
    }
  };

  const handleReject = async () => {
    if (!doc || saving) return;
    setSaving(true);
    setFeedback({ type: "", message: "" });

    try {
      const updated = await verifyDocument(doc.id, false);
      const logs = await getAuditLog(doc.id).catch(() => []);

      setDoc(updated);
      setVerified(false);
      setAuditLog(logs);
      setFeedback({ type: "info", message: "Document reopened for review." });
    } catch (err) {
      setFeedback({ type: "error", message: err.message || "Action failed." });
    } finally {
      setSaving(false);
    }
  };

  const handleRunLayoutLM = async () => {
    if (!doc || runningModel) return;
    setRunningModel(true);
    setFeedback({ type: "", message: "" });

    try {
      const res = await runLayoutLMExtraction(doc.id);
      const updated = await getDocument(doc.id);
      setDoc(updated);

      const newFields = res.fields || updated.layoutlm_fields || {};
      setFields((prev) => ({
        ...prev,
        ...newFields,
        vendor_name: newFields.vendor_name || newFields.company_name || prev.vendor_name,
        customer_name: newFields.customer_name || prev.customer_name,
        gst_number: newFields.gst_number || prev.gst_number,
        customer_gst: newFields.customer_gst || newFields.buyer_gstin || prev.customer_gst,
        invoice_number: newFields.invoice_number || prev.invoice_number,
        invoice_date: newFields.invoice_date || prev.invoice_date,
        due_date: newFields.due_date || prev.due_date,
        gross_amount: newFields.gross_amount || prev.gross_amount,
        subtotal: newFields.subtotal || prev.subtotal,
        cgst_amount: newFields.cgst_amount || prev.cgst_amount,
        sgst_amount: newFields.sgst_amount || prev.sgst_amount,
        tax_amount: newFields.tax_amount || prev.tax_amount,
        total_amount: newFields.total_amount || prev.total_amount,
        currency: newFields.currency || prev.currency,
      }));

      setHasUnsavedChanges(true);
      setFeedback({
        type: "success",
        message: "LayoutLMv3 extraction completed and loaded into review fields.",
      });
    } catch (err) {
      setFeedback({ type: "error", message: err.message || "LayoutLMv3 inference failed." });
    } finally {
      setRunningModel(false);
    }
  };

  const handleSaveGroundTruth = async () => {
    if (!doc || saving) return;
    setSaving(true);
    setFeedback({ type: "", message: "" });

    try {
      await saveGroundTruth(doc.id, fields);
      setFeedback({
        type: "success",
        message: "Saved as Ground Truth for Model Performance benchmarks.",
      });
    } catch (err) {
      setFeedback({ type: "error", message: err.message || "Failed to save ground truth." });
    } finally {
      setSaving(false);
    }
  };

  const confidenceMap = useMemo(() => {
    if (!doc) return {};
    return doc.layoutlm_confidence || {};
  }, [doc]);

  const comparisonList = useMemo(() => {
    if (!doc) return [];

    const baseline = doc.baseline_fields || doc.baseline_invoice_fields || doc.extracted_fields || {};
    const layoutlm = doc.layoutlm_fields || {};

    const fieldKeys = [
      { key: "vendor_name", label: "Vendor Name" },
      { key: "customer_name", label: "Customer Name" },
      { key: "invoice_number", label: "Invoice Number" },
      { key: "invoice_date", label: "Invoice Date" },
      { key: "due_date", label: "Due Date" },
      { key: "gst_number", label: "Vendor GSTIN" },
      { key: "customer_gst", label: "Customer GSTIN" },
      { key: "subtotal", label: "Subtotal" },
      { key: "cgst_amount", label: "CGST" },
      { key: "sgst_amount", label: "SGST" },
      { key: "tax_amount", label: "Total Tax" },
      { key: "total_amount", label: "Total Amount" },
      { key: "currency", label: "Currency" },
    ];

    return fieldKeys.map(({ key, label }) => {
      const bVal = baseline[key] || (key === "vendor_name" ? baseline.company_name : null) || null;
      const lVal = layoutlm[key] || (key === "vendor_name" ? layoutlm.company_name : null) || null;

      const normB = bVal ? String(bVal).trim().toLowerCase() : "";
      const normL = lVal ? String(lVal).trim().toLowerCase() : "";

      let status = "match";
      if (!normB && !normL) {
        status = "both_empty";
      } else if (!normB && normL) {
        status = "layoutlm_only";
      } else if (normB && !normL) {
        status = "baseline_only";
      } else if (normB !== normL) {
        status = "mismatch";
      }

      return {
        key,
        label,
        baselineValue: bVal,
        layoutlmValue: lVal,
        status,
        confidence: confidenceMap[key],
      };
    });
  }, [doc, confidenceMap]);

  if (loading) {
    return (
      <div style={{ textAlign: "center", padding: "72px 20px", color: "#6F6878" }}>
        <Loader2 size={28} color="#967BAF" style={{ animation: "spin 1s linear infinite", marginBottom: "10px" }} />
        <h2 style={{ fontSize: "16px", color: "#30283A", margin: 0 }}>Loading document for verification...</h2>
        <p style={{ fontSize: "13px", color: "#6F6878", marginTop: "4px" }}>Fetching preview, fields, and validation results</p>
      </div>
    );
  }

  if (!doc) {
    return (
      <div style={{ maxWidth: "560px", margin: "48px auto", textAlign: "center" }}>
        <div
          style={{
            backgroundColor: "#FFFFFF",
            padding: "36px",
            borderRadius: "10px",
            border: "1px solid #EAE5EF",
            boxShadow: "var(--shadow-xs)",
          }}
        >
          <div
            style={{
              width: "44px",
              height: "44px",
              borderRadius: "10px",
              backgroundColor: "#EEE7F5",
              color: "#967BAF",
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              marginBottom: "12px",
            }}
          >
            <FileText size={22} />
          </div>
          <h2 style={{ fontSize: "16px", fontWeight: "600", color: "#30283A", margin: "0 0 6px" }}>No Document Selected</h2>
          <p style={{ fontSize: "13px", color: "#6F6878", margin: "0 0 18px" }}>
            Upload a document first to inspect extracted fields and perform verification.
          </p>
          <Link
            to="/upload"
            style={{
              display: "inline-block",
              padding: "9px 18px",
              backgroundColor: "#967BAF",
              color: "#FFFFFF",
              textDecoration: "none",
              borderRadius: "7px",
              fontWeight: "600",
              fontSize: "13px",
            }}
          >
            Upload Document
          </Link>
        </div>
      </div>
    );
  }

  const isPdf = (doc.filename || "").toLowerCase().endsWith(".pdf");
  const fileUrl = getDocumentFileUrl(doc.id);
  const isLayoutLM =
    doc.extraction_method === "layoutlm" ||
    Boolean(doc.layoutlm_fields && Object.keys(doc.layoutlm_fields).length > 0);
  const totalPages = doc.page_count ?? 1;
  const validationResults = doc.validation_results || null;
  const dateValidation = validationResults?.dates || {};
  const lineItems = Array.isArray(doc.line_items) ? doc.line_items : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px", paddingBottom: "32px" }}>
      {/* Header & Action Toolbar */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "12px",
          paddingBottom: "14px",
          borderBottom: "1px solid #EAE5EF",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "10px", flexWrap: "wrap" }}>
          <h2 style={{ fontSize: "18px", fontWeight: "600", color: "#30283A", margin: 0 }}>
            {doc.filename}
          </h2>

          <span
            style={{
              fontSize: "11.5px",
              fontWeight: "600",
              padding: "3px 9px",
              borderRadius: "9999px",
              backgroundColor: verified ? "#EEF7F3" : "#FDF7ED",
              color: verified ? "#2E6F56" : "#9A5B13",
              border: `1px solid ${verified ? "#CBE3D7" : "#F2DCB8"}`,
            }}
          >
            {verified ? "Verified" : "Pending Review"}
          </span>

          {hasUnsavedChanges && (
            <span
              style={{
                fontSize: "11.5px",
                fontWeight: "600",
                padding: "3px 9px",
                borderRadius: "9999px",
                backgroundColor: "#FDF7ED",
                color: "#9A5B13",
                border: "1px solid #F2DCB8",
              }}
            >
              Unsaved Changes
            </span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap" }}>
          {docList.length > 1 && (
            <select
              value={doc.id}
              onChange={(e) => navigate(`/review/${e.target.value}`)}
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
              {docList.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.filename} ({d.verified ? "Verified" : "Pending"})
                </option>
              ))}
            </select>
          )}

          <button
            type="button"
            onClick={handleRunLayoutLM}
            disabled={runningModel}
            style={{
              padding: "7px 12px",
              fontSize: "12.5px",
              fontWeight: "600",
              backgroundColor: runningModel ? "#EFEAF5" : "#EEE7F5",
              color: runningModel ? "#6F6878" : "#40334F",
              border: "1px solid #D8CBE6",
              borderRadius: "7px",
              cursor: runningModel ? "not-allowed" : "pointer",
              display: "inline-flex",
              alignItems: "center",
              gap: "6px",
            }}
          >
            {runningModel ? <Loader2 size={14} style={{ animation: "spin 1s linear infinite" }} /> : <Sparkles size={14} />}
            {runningModel ? "Running LayoutLMv3..." : "Run LayoutLMv3"}
          </button>

          <button
            type="button"
            onClick={handleSaveOnly}
            disabled={saving || !hasUnsavedChanges}
            style={{
              padding: "7px 12px",
              fontSize: "12.5px",
              fontWeight: "600",
              backgroundColor: "#FFFFFF",
              color: hasUnsavedChanges ? "#30283A" : "#9B93A4",
              border: "1px solid #EAE5EF",
              borderRadius: "7px",
              cursor: hasUnsavedChanges ? "pointer" : "default",
            }}
          >
            {saving ? "Saving..." : "Save Draft"}
          </button>

          {verified && (
            <button
              type="button"
              onClick={handleReject}
              disabled={saving}
              style={{
                padding: "7px 12px",
                fontSize: "12.5px",
                fontWeight: "600",
                backgroundColor: "#FDF7ED",
                color: "#9A5B13",
                border: "1px solid #F2DCB8",
                borderRadius: "7px",
              }}
            >
              Reopen
            </button>
          )}

          <button
            type="button"
            onClick={handleApprove}
            disabled={saving}
            style={{
              padding: "7px 16px",
              fontSize: "12.5px",
              fontWeight: "600",
              backgroundColor: "#967BAF",
              color: "#FFFFFF",
              border: "none",
              borderRadius: "7px",
              display: "inline-flex",
              alignItems: "center",
              gap: "5px",
            }}
          >
            <CheckCircle2 size={14} />
            {saving ? "Saving..." : verified ? "Update Verified" : "Approve & Verify"}
          </button>
        </div>
      </div>

      {/* Feedback Banner */}
      {feedback.message && (
        <div
          style={{
            padding: "11px 14px",
            borderRadius: "8px",
            fontSize: "13px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            backgroundColor:
              feedback.type === "success"
                ? "#EEF7F3"
                : feedback.type === "info"
                ? "#F5F0FA"
                : "#FDF1F3",
            border: `1px solid ${
              feedback.type === "success"
                ? "#CBE3D7"
                : feedback.type === "info"
                ? "#D8CBE6"
                : "#F4CCD2"
            }`,
            color:
              feedback.type === "success"
                ? "#2E6F56"
                : feedback.type === "info"
                ? "#40334F"
                : "#B43C4E",
          }}
        >
          <span>{feedback.message}</span>
          <button
            type="button"
            onClick={() => setFeedback({ type: "", message: "" })}
            style={{ border: "none", background: "none", color: "inherit", padding: "2px", display: "flex" }}
          >
            <X size={15} />
          </button>
        </div>
      )}

      {/* Two-Panel Workspace */}
      <div className="review-workspace-grid">
        {/* LEFT PANEL: Document Preview */}
        <div
          style={{
            backgroundColor: "#FFFFFF",
            borderRadius: "10px",
            border: "1px solid #EAE5EF",
            padding: "16px",
            boxShadow: "var(--shadow-xs)",
            display: "flex",
            flexDirection: "column",
            height: "calc(100vh - 200px)",
            minHeight: "640px",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: "10px",
              paddingBottom: "10px",
              borderBottom: "1px solid #EAE5EF",
              flexWrap: "wrap",
              gap: "8px",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <span style={{ fontSize: "13px", fontWeight: "600", color: "#30283A" }}>Document Preview</span>
              <span
                style={{
                  fontSize: "11px",
                  padding: "2px 7px",
                  borderRadius: "4px",
                  backgroundColor: "#F8F7FB",
                  border: "1px solid #EAE5EF",
                  color: "#6F6878",
                  fontWeight: "600",
                }}
              >
                {isPdf ? "PDF" : "IMAGE"}
              </span>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              {isPdf && totalPages > 1 && (
                <div style={{ display: "flex", alignItems: "center", gap: "4px" }}>
                  <button
                    type="button"
                    onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                    disabled={currentPage <= 1}
                    style={{ border: "1px solid #EAE5EF", backgroundColor: "#FFFFFF", borderRadius: "5px", padding: "3px 6px" }}
                  >
                    <ArrowLeft size={12} color={currentPage <= 1 ? "#D8CBE6" : "#30283A"} />
                  </button>
                  <span style={{ fontSize: "11.5px", color: "#6F6878", minWidth: "44px", textAlign: "center" }}>
                    {currentPage} / {totalPages}
                  </span>
                  <button
                    type="button"
                    onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
                    disabled={currentPage >= totalPages}
                    style={{ border: "1px solid #EAE5EF", backgroundColor: "#FFFFFF", borderRadius: "5px", padding: "3px 6px" }}
                  >
                    <ArrowRight size={12} color={currentPage >= totalPages ? "#D8CBE6" : "#30283A"} />
                  </button>
                </div>
              )}

              <div style={{ display: "flex", alignItems: "center", border: "1px solid #EAE5EF", borderRadius: "6px" }}>
                <button
                  type="button"
                  title="Zoom Out"
                  onClick={() => setZoom((z) => Math.max(50, z - 15))}
                  style={{ border: "none", background: "none", padding: "3px 8px", fontSize: "12px", color: "#6F6878" }}
                >
                  -
                </button>
                <span style={{ fontSize: "11.5px", color: "#30283A", padding: "0 4px", minWidth: "36px", textAlign: "center" }}>
                  {zoom}%
                </span>
                <button
                  type="button"
                  title="Zoom In"
                  onClick={() => setZoom((z) => Math.min(200, z + 15))}
                  style={{ border: "none", background: "none", padding: "3px 8px", fontSize: "12px", color: "#6F6878" }}
                >
                  +
                </button>
                <button
                  type="button"
                  title="Reset Zoom"
                  onClick={() => setZoom(100)}
                  style={{ border: "none", borderLeft: "1px solid #EAE5EF", background: "none", padding: "3px 7px", fontSize: "10.5px", color: "#6F6878" }}
                >
                  1:1
                </button>
              </div>

              <a
                href={fileUrl}
                target="_blank"
                rel="noreferrer"
                style={{
                  color: "#967BAF",
                  fontSize: "12px",
                  fontWeight: "600",
                  textDecoration: "none",
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "3px",
                }}
              >
                Expand
                <ExternalLink size={12} />
              </a>
            </div>
          </div>

          <div
            style={{
              flex: 1,
              backgroundColor: "#F8F7FB",
              borderRadius: "8px",
              border: "1px solid #EAE5EF",
              overflow: "auto",
              display: "flex",
              justifyContent: "center",
              alignItems: "flex-start",
              padding: "14px",
            }}
          >
            {isPdf ? (
              <div style={{ width: `${zoom}%`, minWidth: "100%", height: "100%" }}>
                <iframe
                  src={`${fileUrl}#page=${currentPage}&zoom=${zoom}`}
                  title="Document Preview"
                  style={{
                    width: "100%",
                    height: "100%",
                    minHeight: "520px",
                    border: "none",
                    borderRadius: "6px",
                    backgroundColor: "#FFFFFF",
                  }}
                />
              </div>
            ) : (
              <div style={{ transform: `scale(${zoom / 100})`, transformOrigin: "top center" }}>
                <img
                  src={fileUrl}
                  alt={doc.filename}
                  style={{ maxWidth: "100%", height: "auto", borderRadius: "6px", backgroundColor: "#FFFFFF" }}
                />
              </div>
            )}
          </div>

          <div style={{ marginTop: "8px", display: "flex", justifyContent: "space-between", fontSize: "11.5px", color: "#6F6878" }}>
            <span>{doc.filename}</span>
            <span>{doc.pages_processed ?? 1} of {totalPages} pages parsed</span>
          </div>
        </div>

        {/* RIGHT PANEL: Extraction & Verification */}
        <div
          style={{
            backgroundColor: "#FFFFFF",
            borderRadius: "10px",
            border: "1px solid #EAE5EF",
            padding: "18px 20px",
            boxShadow: "var(--shadow-xs)",
            display: "flex",
            flexDirection: "column",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              borderBottom: "1px solid #EAE5EF",
              paddingBottom: "10px",
              marginBottom: "16px",
              flexWrap: "wrap",
              gap: "8px",
            }}
          >
            <div style={{ display: "flex", gap: "6px" }}>
              {[
                { key: "edit", label: "Extracted Fields" },
                { key: "compare", label: "Method Comparison" },
                { key: "audit", label: `Audit Log (${auditLog.length})` },
              ].map((t) => (
                <button
                  key={t.key}
                  type="button"
                  onClick={() => setActiveTab(t.key)}
                  style={{
                    padding: "6px 12px",
                    fontSize: "12.5px",
                    fontWeight: activeTab === t.key ? "600" : "500",
                    backgroundColor: activeTab === t.key ? "#EEE7F5" : "transparent",
                    color: activeTab === t.key ? "#40334F" : "#6F6878",
                    border: "none",
                    borderRadius: "6px",
                  }}
                >
                  {t.label}
                </button>
              ))}
            </div>

            <span
              style={{
                fontSize: "11.5px",
                fontWeight: "600",
                padding: "3px 9px",
                borderRadius: "9999px",
                backgroundColor: isLayoutLM ? "#EEE7F5" : "#F8F7FB",
                color: isLayoutLM ? "#40334F" : "#6F6878",
                border: `1px solid ${isLayoutLM ? "#D8CBE6" : "#EAE5EF"}`,
              }}
            >
              {isLayoutLM ? "LayoutLMv3 Active" : "Baseline OCR Active"}
            </span>
          </div>

          {activeTab === "edit" && (
            <div>
              <p style={{ color: "#6F6878", fontSize: "12.5px", margin: "0 0 16px" }}>
                Review and edit extracted invoice fields below. All edits are logged in the audit trail.
              </p>

              <SectionBlock title="Vendor & Customer Details">
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px" }}>
                  <FieldInput label="Vendor Name" value={fields.vendor_name} onChange={(v) => handleFieldChange("vendor_name", v)} confidence={confidenceMap.vendor_name} />
                  <FieldInput label="Customer Name" value={fields.customer_name} onChange={(v) => handleFieldChange("customer_name", v)} confidence={confidenceMap.customer_name} />
                  <FieldInput label="Vendor GSTIN" value={fields.gst_number} onChange={(v) => handleFieldChange("gst_number", v)} confidence={confidenceMap.gst_number} />
                  <FieldInput label="Customer GSTIN" value={fields.customer_gst} onChange={(v) => handleFieldChange("customer_gst", v)} confidence={confidenceMap.customer_gst} />
                </div>
              </SectionBlock>

              <SectionBlock title="Invoice Information">
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))", gap: "10px" }}>
                  <FieldInput label="Invoice Number" value={fields.invoice_number} onChange={(v) => handleFieldChange("invoice_number", v)} confidence={confidenceMap.invoice_number} />
                  <FieldInput label="Invoice Date" value={fields.invoice_date} onChange={(v) => handleFieldChange("invoice_date", v)} confidence={confidenceMap.invoice_date} dateMeta={dateValidation.invoice_date} />
                  <FieldInput label="Due Date" value={fields.due_date} onChange={(v) => handleFieldChange("due_date", v)} confidence={confidenceMap.due_date} dateMeta={dateValidation.due_date} />
                  <FieldInput label="Currency" value={fields.currency} onChange={(v) => handleFieldChange("currency", v)} confidence={confidenceMap.currency} />
                </div>
              </SectionBlock>

              <SectionBlock title="Financial Breakdown">
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: "10px" }}>
                  <FieldInput label="Subtotal" value={fields.subtotal} onChange={(v) => handleFieldChange("subtotal", v)} confidence={confidenceMap.subtotal} />
                  <FieldInput label="CGST" value={fields.cgst_amount} onChange={(v) => handleFieldChange("cgst_amount", v)} confidence={confidenceMap.cgst_amount} />
                  <FieldInput label="SGST" value={fields.sgst_amount} onChange={(v) => handleFieldChange("sgst_amount", v)} confidence={confidenceMap.sgst_amount} />
                  <FieldInput label="Total Tax" value={fields.tax_amount} onChange={(v) => handleFieldChange("tax_amount", v)} confidence={confidenceMap.tax_amount} />
                  <FieldInput label="Total Amount" value={fields.total_amount} onChange={(v) => handleFieldChange("total_amount", v)} confidence={confidenceMap.total_amount} isKeyTotal />
                  <FieldInput label="Gross Amount" value={fields.gross_amount} onChange={(v) => handleFieldChange("gross_amount", v)} confidence={confidenceMap.gross_amount} />
                </div>
              </SectionBlock>

              <FinancialValidationCard validationResults={validationResults} fields={fields} />

              <LineItemsTable lineItems={lineItems} currency={fields.currency || "₹"} />

              <div
                style={{
                  padding: "10px 12px",
                  backgroundColor: "#FCFBFE",
                  borderRadius: "8px",
                  border: "1px solid #EAE5EF",
                  fontSize: "11.5px",
                  color: "#6F6878",
                  marginBottom: "16px",
                }}
              >
                <strong style={{ color: "#30283A" }}>Note: </strong>
                Confidence percentages reflect token prediction probability during inference; verify numbers against the preview.
              </div>

              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  paddingTop: "14px",
                  borderTop: "1px solid #EAE5EF",
                  flexWrap: "wrap",
                  gap: "10px",
                }}
              >
                <button
                  type="button"
                  onClick={handleSaveGroundTruth}
                  disabled={saving}
                  style={{
                    padding: "8px 12px",
                    fontSize: "12px",
                    fontWeight: "600",
                    backgroundColor: "#FFFFFF",
                    color: "#30283A",
                    border: "1px solid #EAE5EF",
                    borderRadius: "7px",
                  }}
                >
                  Save as Benchmark Ground Truth
                </button>

                <div style={{ display: "flex", gap: "8px" }}>
                  <button
                    type="button"
                    onClick={handleSaveOnly}
                    disabled={saving || !hasUnsavedChanges}
                    style={{
                      padding: "8px 14px",
                      fontSize: "12.5px",
                      fontWeight: "600",
                      backgroundColor: "#FFFFFF",
                      color: hasUnsavedChanges ? "#30283A" : "#9B93A4",
                      border: "1px solid #EAE5EF",
                      borderRadius: "7px",
                    }}
                  >
                    Save Changes
                  </button>

                  <button
                    type="button"
                    onClick={handleApprove}
                    disabled={saving}
                    style={{
                      padding: "8px 16px",
                      fontSize: "12.5px",
                      fontWeight: "600",
                      backgroundColor: "#967BAF",
                      color: "#FFFFFF",
                      border: "none",
                      borderRadius: "7px",
                    }}
                  >
                    {verified ? "Update Verified Record" : "Approve & Verify"}
                  </button>
                </div>
              </div>
            </div>
          )}

          {activeTab === "compare" && (
            <div>
              <div style={{ marginBottom: "12px" }}>
                <h3 style={{ fontSize: "14px", fontWeight: "600", color: "#30283A", margin: "0 0 2px" }}>
                  Extraction Method Comparison
                </h3>
                <p style={{ fontSize: "12px", color: "#6F6878", margin: 0 }}>
                  Baseline OCR (O1) vs LayoutLMv3 Spatial Classifier (O2)
                </p>
              </div>

              <div className="table-responsive">
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12.5px", textAlign: "left" }}>
                  <thead>
                    <tr style={{ backgroundColor: "#FCFBFE", borderBottom: "1px solid #EAE5EF", color: "#6F6878" }}>
                      <th style={{ padding: "9px 10px", fontWeight: "600" }}>Field</th>
                      <th style={{ padding: "9px 10px", fontWeight: "600" }}>Baseline OCR</th>
                      <th style={{ padding: "9px 10px", fontWeight: "600" }}>LayoutLMv3</th>
                      <th style={{ padding: "9px 10px", fontWeight: "600" }}>Agreement</th>
                      <th style={{ padding: "9px 10px", fontWeight: "600", textAlign: "right" }}>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {comparisonList.map((item) => {
                      const isMatch = item.status === "match";
                      const isMismatch = item.status === "mismatch";
                      const isLayoutOnly = item.status === "layoutlm_only";

                      return (
                        <tr
                          key={item.key}
                          style={{
                            borderBottom: "1px solid #EAE5EF",
                            backgroundColor: isMismatch ? "#FDF1F3" : "transparent",
                          }}
                        >
                          <td style={{ padding: "9px 10px", fontWeight: "600", color: "#30283A" }}>{item.label}</td>
                          <td style={{ padding: "9px 10px", color: item.baselineValue ? "#30283A" : "#9B93A4" }}>
                            {item.baselineValue || "—"}
                          </td>
                          <td style={{ padding: "9px 10px", fontWeight: "500", color: item.layoutlmValue ? "#40334F" : "#9B93A4" }}>
                            {item.layoutlmValue || "—"}
                          </td>
                          <td style={{ padding: "9px 10px" }}>
                            {isMatch ? (
                              <span style={{ fontSize: "11px", fontWeight: "600", color: "#2E6F56", backgroundColor: "#EEF7F3", padding: "2px 7px", borderRadius: "9999px" }}>
                                Match
                              </span>
                            ) : isMismatch ? (
                              <span style={{ fontSize: "11px", fontWeight: "600", color: "#B43C4E", backgroundColor: "#FDF1F3", padding: "2px 7px", borderRadius: "9999px" }}>
                                Mismatch
                              </span>
                            ) : isLayoutOnly ? (
                              <span style={{ fontSize: "11px", fontWeight: "600", color: "#40334F", backgroundColor: "#EEE7F5", padding: "2px 7px", borderRadius: "9999px" }}>
                                LayoutLM Only
                              </span>
                            ) : (
                              <span style={{ fontSize: "11px", color: "#9B93A4" }}>Empty</span>
                            )}
                          </td>
                          <td style={{ padding: "9px 10px", textAlign: "right", whiteSpace: "nowrap" }}>
                            {item.layoutlmValue && (
                              <button
                                type="button"
                                onClick={() => handleFieldChange(item.key, item.layoutlmValue)}
                                style={{
                                  padding: "3px 8px",
                                  fontSize: "11px",
                                  fontWeight: "600",
                                  backgroundColor: "#EEE7F5",
                                  color: "#40334F",
                                  border: "1px solid #D8CBE6",
                                  borderRadius: "5px",
                                }}
                              >
                                Use Value
                              </button>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div
                style={{
                  marginTop: "16px",
                  padding: "12px 14px",
                  backgroundColor: "#FCFBFE",
                  borderRadius: "8px",
                  border: "1px solid #EAE5EF",
                  fontSize: "12px",
                  color: "#6F6878",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: "6px", fontWeight: "600", color: "#30283A", marginBottom: "4px" }}>
                  <Table2 size={14} color="#967BAF" />
                  <span>Line-Item Table Extraction</span>
                </div>
                <p style={{ margin: 0 }}>
                  Structured line-item extraction is handled by LayoutLMv3 ({lineItems.length} row{lineItems.length === 1 ? "" : "s"} detected).
                </p>
              </div>
            </div>
          )}

          {activeTab === "audit" && (
            <div>
              <div style={{ marginBottom: "12px" }}>
                <h3 style={{ fontSize: "14px", fontWeight: "600", color: "#30283A", margin: "0 0 2px" }}>
                  Audit Log
                </h3>
                <p style={{ fontSize: "12px", color: "#6F6878", margin: 0 }}>
                  History of human edits, saves, and verifications
                </p>
              </div>

              {auditLog.length === 0 ? (
                <div style={{ padding: "28px 16px", textAlign: "center", color: "#6F6878", fontSize: "13px" }}>
                  No edits logged for this document yet.
                </div>
              ) : (
                <div className="table-responsive">
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px", textAlign: "left" }}>
                    <thead>
                      <tr style={{ backgroundColor: "#FCFBFE", borderBottom: "1px solid #EAE5EF", color: "#6F6878" }}>
                        <th style={{ padding: "8px 10px", fontWeight: "600" }}>Time</th>
                        <th style={{ padding: "8px 10px", fontWeight: "600" }}>Action</th>
                        <th style={{ padding: "8px 10px", fontWeight: "600" }}>Field</th>
                        <th style={{ padding: "8px 10px", fontWeight: "600" }}>Old Value</th>
                        <th style={{ padding: "8px 10px", fontWeight: "600" }}>New Value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {auditLog.map((entry) => (
                        <tr key={entry.id} style={{ borderBottom: "1px solid #EAE5EF" }}>
                          <td style={{ padding: "8px 10px", color: "#6F6878", whiteSpace: "nowrap" }}>
                            {entry.timestamp ? new Date(entry.timestamp).toLocaleTimeString() : "-"}
                          </td>
                          <td style={{ padding: "8px 10px" }}>
                            <span
                              style={{
                                padding: "2px 6px",
                                borderRadius: "4px",
                                fontSize: "10.5px",
                                fontWeight: "600",
                                textTransform: "uppercase",
                                backgroundColor: "#EEE7F5",
                                color: "#40334F",
                              }}
                            >
                              {entry.action}
                            </span>
                          </td>
                          <td style={{ padding: "8px 10px", fontWeight: "600", color: "#30283A" }}>{entry.field_name}</td>
                          <td style={{ padding: "8px 10px", color: "#6F6878" }}>{entry.old_value || "(empty)"}</td>
                          <td style={{ padding: "8px 10px", color: "#2E6F56", fontWeight: "600" }}>{entry.new_value || "(empty)"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function SectionBlock({ title, children }) {
  return (
    <div style={{ marginBottom: "18px" }}>
      <div
        style={{
          fontSize: "11.5px",
          fontWeight: "600",
          textTransform: "uppercase",
          letterSpacing: "0.04em",
          color: "#6F6878",
          marginBottom: "10px",
          display: "flex",
          alignItems: "center",
          gap: "6px",
        }}
      >
        <span style={{ width: "3px", height: "12px", backgroundColor: "#967BAF", borderRadius: "2px" }} />
        {title}
      </div>
      {children}
    </div>
  );
}

function FieldInput({ label, value, onChange, confidence, isKeyTotal = false, dateMeta = null }) {
  let confBadge;
  if (typeof confidence === "number" && !isNaN(confidence)) {
    const confVal = confidence <= 1.0 ? Math.round(confidence * 100) : Math.round(confidence);
    if (confVal >= 80) {
      confBadge = { text: `${confVal}%`, level: "high", color: "#2E6F56", bg: "#EEF7F3", border: "#CBE3D7" };
    } else if (confVal >= 50) {
      confBadge = { text: `${confVal}%`, level: "medium", color: "#9A5B13", bg: "#FDF7ED", border: "#F2DCB8" };
    } else {
      confBadge = { text: `${confVal}% Low`, level: "low", color: "#B43C4E", bg: "#FDF1F3", border: "#F4CCD2" };
    }
  } else {
    confBadge = { text: "—", level: "missing", color: "#6F6878", bg: "#F8F7FB", border: "#EAE5EF" };
  }

  const needsAttention = confBadge.level === "low" || (!value && isKeyTotal);

  return (
    <div style={{ marginBottom: "4px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "3px" }}>
        <label style={{ fontSize: "11.5px", fontWeight: "600", color: "#30283A" }}>{label}</label>
        <span
          style={{
            fontSize: "10px",
            fontWeight: "600",
            padding: "1px 5px",
            borderRadius: "4px",
            backgroundColor: confBadge.bg,
            color: confBadge.color,
            border: `1px solid ${confBadge.border}`,
          }}
        >
          {confBadge.text}
        </span>
      </div>

      <input
        type="text"
        value={value || ""}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Not detected"
        style={{
          width: "100%",
          padding: "7px 10px",
          border: `1px solid ${needsAttention ? "#F4CCD2" : "#EAE5EF"}`,
          borderRadius: "6px",
          fontSize: "13px",
          fontWeight: isKeyTotal ? "600" : "500",
          backgroundColor: "#FFFFFF",
          color: "#30283A",
          outline: "none",
        }}
      />

      {dateMeta && (
        <div style={{ marginTop: "4px", fontSize: "11px" }}>
          {dateMeta.is_ambiguous ? (
            <div
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "4px",
                padding: "2px 6px",
                borderRadius: "4px",
                backgroundColor: "#FDF7ED",
                color: "#9A5B13",
                border: "1px solid #F2DCB8",
                fontWeight: "600",
              }}
            >
              <AlertCircle size={11} />
              <span>
                Ambiguous date
                {dateMeta.possible_dates?.length ? ` (${dateMeta.possible_dates.join(" or ")})` : ""}
              </span>
            </div>
          ) : dateMeta.is_valid === false && dateMeta.error ? (
            <div
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "4px",
                padding: "2px 6px",
                borderRadius: "4px",
                backgroundColor: "#FDF1F3",
                color: "#B43C4E",
                border: "1px solid #F4CCD2",
                fontWeight: "600",
              }}
            >
              <AlertCircle size={11} />
              <span>{dateMeta.error}</span>
            </div>
          ) : dateMeta.normalized ? (
            <div
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "4px",
                padding: "2px 6px",
                borderRadius: "4px",
                backgroundColor: "#EEF7F3",
                color: "#2E6F56",
                border: "1px solid #CBE3D7",
                fontSize: "10.5px",
                fontWeight: "600",
              }}
            >
              <CheckCircle2 size={11} />
              <span>ISO: {dateMeta.normalized}</span>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}

function FinancialValidationCard({ validationResults, fields }) {
  const fin =
    validationResults?.financials ||
    (validationResults?.calculated_total !== undefined ? validationResults : null);
  const currency = fields?.currency || "₹";

  const subtotal =
    fin?.subtotal != null
      ? Number(fin.subtotal)
      : fields?.subtotal
      ? parseFloat(String(fields.subtotal).replace(/[^0-9.-]/g, ""))
      : null;

  const tax =
    fin?.tax_amount != null
      ? Number(fin.tax_amount)
      : fields?.tax_amount
      ? parseFloat(String(fields.tax_amount).replace(/[^0-9.-]/g, ""))
      : null;

  const discount = fin?.discount != null ? Number(fin.discount) : 0;
  const shipping = fin?.shipping_amount != null ? Number(fin.shipping_amount) : 0;

  const extractedTotal =
    fin?.extracted_total != null
      ? Number(fin.extracted_total)
      : fields?.total_amount
      ? parseFloat(String(fields.total_amount).replace(/[^0-9.-]/g, ""))
      : null;

  const calculatedTotal =
    fin?.calculated_total != null
      ? Number(fin.calculated_total)
      : subtotal !== null
      ? Math.round((subtotal + (tax || 0) - discount + shipping) * 100) / 100
      : null;

  const diff =
    fin?.difference != null
      ? Number(fin.difference)
      : calculatedTotal !== null && extractedTotal !== null
      ? Math.round(Math.abs(calculatedTotal - extractedTotal) * 100) / 100
      : null;

  const tolerance = fin?.tolerance || 0.05;
  const hasErrors = Boolean(fin?.validation_errors && fin.validation_errors.length > 0);
  const isReconciled =
    diff !== null ? diff <= tolerance && !hasErrors && fin?.is_valid !== false : fin?.is_valid ?? null;

  const formatAmount = (val) => {
    if (val === null || val === undefined || isNaN(val)) return "—";
    return `${currency} ${Number(val).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  };

  return (
    <div
      style={{
        backgroundColor: "#FCFBFE",
        borderRadius: "8px",
        border: `1px solid ${isReconciled === true ? "#CBE3D7" : isReconciled === false ? "#F4CCD2" : "#EAE5EF"}`,
        padding: "14px 16px",
        marginBottom: "18px",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px", marginBottom: "12px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <Calculator size={16} color="#967BAF" />
          <div>
            <h4 style={{ fontSize: "13px", fontWeight: "600", color: "#30283A", margin: 0 }}>
              Financial Validation
            </h4>
            <span style={{ fontSize: "11px", color: "#6F6878" }}>
              Subtotal + Tax - Discount + Charges vs Extracted Total
            </span>
          </div>
        </div>

        <span
          style={{
            fontSize: "11px",
            fontWeight: "600",
            padding: "3px 9px",
            borderRadius: "9999px",
            backgroundColor: isReconciled === true ? "#EEF7F3" : isReconciled === false ? "#FDF1F3" : "#FFFFFF",
            color: isReconciled === true ? "#2E6F56" : isReconciled === false ? "#B43C4E" : "#6F6878",
            border: `1px solid ${isReconciled === true ? "#CBE3D7" : isReconciled === false ? "#F4CCD2" : "#EAE5EF"}`,
          }}
        >
          {isReconciled === true ? "Reconciled" : isReconciled === false ? "Discrepancy" : "Pending"}
        </span>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))", gap: "8px" }}>
        <FinancialStatBox label="Subtotal" value={formatAmount(subtotal)} />
        <FinancialStatBox label="Tax" value={formatAmount(tax)} />
        {discount > 0 && <FinancialStatBox label="Discount" value={formatAmount(discount)} />}
        {shipping > 0 && <FinancialStatBox label="Charges" value={formatAmount(shipping)} />}
        <FinancialStatBox label="Calculated" value={formatAmount(calculatedTotal)} highlight={isReconciled === true} />
        <FinancialStatBox label="Extracted" value={formatAmount(extractedTotal)} isKeyTotal />
        <FinancialStatBox label="Difference" value={diff !== null ? formatAmount(diff) : "—"} isDiscrepancy={diff !== null && diff > tolerance} />
      </div>

      {hasErrors && (
        <div style={{ backgroundColor: "#FDF1F3", borderRadius: "6px", border: "1px solid #F4CCD2", padding: "8px 10px", marginTop: "10px" }}>
          <ul style={{ margin: 0, paddingLeft: "16px", fontSize: "11.5px", color: "#B43C4E" }}>
            {fin.validation_errors.map((err, i) => (
              <li key={i}>{err}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function FinancialStatBox({ label, value, isKeyTotal = false, isDiscrepancy = false, highlight = false }) {
  return (
    <div
      style={{
        padding: "8px 10px",
        backgroundColor: isDiscrepancy ? "#FDF1F3" : highlight ? "#EEF7F3" : "#FFFFFF",
        border: `1px solid ${isDiscrepancy ? "#F4CCD2" : highlight ? "#CBE3D7" : "#EAE5EF"}`,
        borderRadius: "6px",
      }}
    >
      <div style={{ fontSize: "10px", fontWeight: "600", color: "#6F6878", textTransform: "uppercase", marginBottom: "2px" }}>
        {label}
      </div>
      <div style={{ fontSize: "12.5px", fontWeight: isKeyTotal || highlight ? "700" : "600", color: isDiscrepancy ? "#B43C4E" : "#30283A" }}>
        {value}
      </div>
    </div>
  );
}

function LineItemsTable({ lineItems = [], currency = "₹" }) {
  const items = useMemo(() => (Array.isArray(lineItems) ? lineItems : []), [lineItems]);

  const formatNum = (val) => {
    if (val === null || val === undefined || val === "") return "—";
    const num = Number(val);
    return isNaN(num) ? String(val) : num.toLocaleString();
  };

  const formatPrice = (val) => {
    if (val === null || val === undefined || val === "") return "—";
    const num = Number(val);
    return isNaN(num) ? String(val) : `${currency} ${num.toFixed(2)}`;
  };

  const totalSum = useMemo(() => {
    return items.reduce((acc, it) => {
      const val = Number(it.item_total);
      return !isNaN(val) ? acc + val : acc;
    }, 0);
  }, [items]);

  return (
    <div style={{ marginBottom: "18px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
        <div style={{ fontSize: "11.5px", fontWeight: "600", textTransform: "uppercase", letterSpacing: "0.04em", color: "#6F6878", display: "flex", alignItems: "center", gap: "6px" }}>
          <span style={{ width: "3px", height: "12px", backgroundColor: "#C6B2D9", borderRadius: "2px" }} />
          Line Items ({items.length})
        </div>
      </div>

      {items.length === 0 ? (
        <div
          style={{
            padding: "16px",
            textAlign: "center",
            backgroundColor: "#FCFBFE",
            borderRadius: "8px",
            border: "1px dashed #D8CBE6",
            color: "#6F6878",
            fontSize: "12px",
          }}
        >
          No structured line items detected. Run LayoutLMv3 if this invoice contains an item table.
        </div>
      ) : (
        <div className="table-responsive" style={{ borderRadius: "8px", border: "1px solid #EAE5EF" }}>
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "12px", textAlign: "left" }}>
            <thead>
              <tr style={{ backgroundColor: "#FCFBFE", borderBottom: "1px solid #EAE5EF", color: "#6F6878" }}>
                <th style={{ padding: "8px 10px", fontWeight: "600" }}>#</th>
                <th style={{ padding: "8px 10px", fontWeight: "600" }}>Page</th>
                <th style={{ padding: "8px 10px", fontWeight: "600" }}>Description</th>
                <th style={{ padding: "8px 10px", fontWeight: "600", textAlign: "right" }}>Qty</th>
                <th style={{ padding: "8px 10px", fontWeight: "600", textAlign: "right" }}>Unit Price</th>
                <th style={{ padding: "8px 10px", fontWeight: "600", textAlign: "right" }}>Total</th>
                <th style={{ padding: "8px 10px", fontWeight: "600", textAlign: "center" }}>Status</th>
              </tr>
            </thead>
            <tbody>
              {items.map((it, idx) => {
                const isMismatch = it.suspicious || Boolean(it.validation_error);
                const isPartial = !isMismatch && (it.quantity === null || it.unit_price === null) && it.item_total !== null;

                return (
                  <tr key={idx} style={{ borderBottom: "1px solid #EAE5EF", backgroundColor: isMismatch ? "#FDF1F3" : "#FFFFFF" }}>
                    <td style={{ padding: "8px 10px", color: "#6F6878" }}>{it.row_index ?? idx + 1}</td>
                    <td style={{ padding: "8px 10px", color: "#6F6878" }}>P{it.page ?? 1}</td>
                    <td style={{ padding: "8px 10px", color: "#30283A", fontWeight: "500" }}>{it.description || it.raw_description || "—"}</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", color: "#30283A" }}>{formatNum(it.quantity ?? it.raw_quantity)}</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", color: "#30283A" }}>{formatPrice(it.unit_price ?? it.raw_unit_price)}</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: "600", color: "#30283A" }}>{formatPrice(it.item_total ?? it.raw_item_total)}</td>
                    <td style={{ padding: "8px 10px", textAlign: "center" }}>
                      {isMismatch ? (
                        <span style={{ fontSize: "10.5px", fontWeight: "600", color: "#B43C4E" }}>Mismatch</span>
                      ) : isPartial ? (
                        <span style={{ fontSize: "10.5px", fontWeight: "600", color: "#6F6878" }}>Partial</span>
                      ) : (
                        <span style={{ fontSize: "10.5px", fontWeight: "600", color: "#2E6F56" }}>Valid</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
            {items.length > 0 && totalSum > 0 && (
              <tfoot>
                <tr style={{ backgroundColor: "#FCFBFE", borderTop: "1px solid #EAE5EF", fontWeight: "600" }}>
                  <td colSpan={5} style={{ padding: "8px 10px", textAlign: "right", color: "#6F6878" }}>
                    Sum of Line Totals:
                  </td>
                  <td style={{ padding: "8px 10px", textAlign: "right", color: "#30283A" }}>
                    {currency} {totalSum.toFixed(2)}
                  </td>
                  <td />
                </tr>
              </tfoot>
            )}
          </table>
        </div>
      )}
    </div>
  );
}
