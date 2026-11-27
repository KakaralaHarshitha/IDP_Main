import { useState, useRef } from "react";
import { useNavigate } from "react-router-dom";
import {
  UploadCloud,
  FileText,
  Image as ImageIcon,
  CheckCircle2,
  Check,
  AlertCircle,
  Trash2,
  Loader2,
  ArrowRight,
} from "lucide-react";
import { getDocuments, uploadDocument } from "../services/api";

const MAX_UPLOAD_MB = 20;
const MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024;
const ALLOWED_EXTENSIONS = [".pdf", ".png", ".jpg", ".jpeg"];
const ALLOWED_MIME_TYPES = [
  "application/pdf",
  "image/png",
  "image/jpeg",
  "image/jpg",
];

export default function UploadProcess() {
  const navigate = useNavigate();
  const fileInputRef = useRef(null);

  const [file, setFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [validationError, setValidationError] = useState("");

  const [isUploading, setIsUploading] = useState(false);
  const [uploadStage, setUploadStage] = useState("idle");
  const [result, setResult] = useState(null);
  const [apiError, setApiError] = useState("");
  const [duplicateNotice, setDuplicateNotice] = useState("");
  const lastSubmittedRef = useRef("");

  const validateFile = (selectedFile) => {
    if (!selectedFile) return "No file selected.";
    if (selectedFile.size === 0) {
      return "The selected file is empty (0 bytes). Please select a valid document.";
    }
    if (selectedFile.size > MAX_UPLOAD_BYTES) {
      const sizeMB = (selectedFile.size / (1024 * 1024)).toFixed(1);
      return `File size (${sizeMB} MB) exceeds the maximum allowed limit of ${MAX_UPLOAD_MB} MB.`;
    }
    const ext = "." + (selectedFile.name.split(".").pop() || "").toLowerCase();
    const isExtensionAllowed = ALLOWED_EXTENSIONS.includes(ext);
    const isMimeAllowed = !selectedFile.type || ALLOWED_MIME_TYPES.includes(selectedFile.type);

    if (!isExtensionAllowed || !isMimeAllowed) {
      return `Unsupported file format "${ext}". Allowed formats: PDF, PNG, JPG, JPEG.`;
    }
    return null;
  };

  const handleSelectFile = async (selectedFile) => {
    setValidationError("");
    setApiError("");
    setDuplicateNotice("");
    setResult(null);
    setUploadStage("idle");
    lastSubmittedRef.current = "";

    if (!selectedFile) {
      setFile(null);
      return;
    }

    const errorMsg = validateFile(selectedFile);
    if (errorMsg) {
      setValidationError(errorMsg);
      setFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
    } else {
      setFile(selectedFile);
      try {
        const res = await getDocuments({ q: selectedFile.name, limit: 20 });
        const exact = (res?.documents || []).some(
          (d) => (d.filename || "").toLowerCase() === selectedFile.name.toLowerCase()
        );
        if (exact) {
          setDuplicateNotice(
            `A document named "${selectedFile.name}" already exists in history. Uploading again will create a separate record.`
          );
        }
      } catch {
        // Non-blocking duplicate pre-check
      }
    }
  };

  const handleFileChange = (e) => {
    handleSelectFile(e.target.files?.[0] || null);
  };

  const handleDragEnter = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(true);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleSelectFile(e.dataTransfer.files[0]);
    }
  };

  const handleRemoveFile = () => {
    setFile(null);
    setValidationError("");
    setApiError("");
    setDuplicateNotice("");
    setResult(null);
    setUploadStage("idle");
    lastSubmittedRef.current = "";
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleUpload = async () => {
    if (!file || isUploading) return;
    const signature = `${file.name}:${file.size}:${file.lastModified}`;
    if (uploadStage === "completed" && lastSubmittedRef.current === signature) {
      setApiError("This file was already uploaded in the current session. Click 'Upload Another' to process a new document.");
      return;
    }

    const errorMsg = validateFile(file);
    if (errorMsg) {
      setValidationError(errorMsg);
      return;
    }

    setIsUploading(true);
    setUploadStage("uploading");
    setApiError("");
    setResult(null);

    try {
      const data = await uploadDocument(file);
      lastSubmittedRef.current = signature;
      setResult(data);
      setUploadStage("completed");
    } catch (err) {
      setUploadStage("failed");
      setApiError(
        err.message ||
          "Unable to process document. Please make sure the backend server is running at http://127.0.0.1:8000."
      );
    } finally {
      setIsUploading(false);
    }
  };

  const formatFileSize = (bytes) => {
    if (!bytes && bytes !== 0) return "-";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  };

  const isPDF = file?.name?.toLowerCase().endsWith(".pdf");

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "20px", paddingBottom: "32px" }}>
      {/* Intro */}
      <div>
        <h2 style={{ fontSize: "20px", fontWeight: "600", color: "#30283A", margin: "0 0 4px" }}>
          Upload & Process Document
        </h2>
        <p style={{ color: "#6F6878", fontSize: "13.5px", margin: 0, maxWidth: "700px" }}>
          Submit PDF or image invoices, receipts, and forms for automated OCR, classification, and baseline field extraction.
        </p>
      </div>

      {/* Main Two-Column Grid */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))",
          gap: "20px",
        }}
      >
        {/* Left: File Upload Dropzone */}
        <div
          style={{
            backgroundColor: "#FFFFFF",
            borderRadius: "10px",
            border: "1px solid #EAE5EF",
            padding: "22px",
            boxShadow: "var(--shadow-xs)",
          }}
        >
          <h3 style={{ fontSize: "15px", fontWeight: "600", color: "#30283A", margin: "0 0 14px" }}>
            Select Document
          </h3>

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.png,.jpg,.jpeg"
            onChange={handleFileChange}
            style={{ display: "none" }}
            disabled={isUploading}
          />

          <div
            onDragEnter={handleDragEnter}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => {
              if (!isUploading) fileInputRef.current?.click();
            }}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                fileInputRef.current?.click();
              }
            }}
            style={{
              border: isDragging
                ? "2px dashed #967BAF"
                : file
                ? "1px solid #C6B2D9"
                : "2px dashed #D8CBE6",
              borderRadius: "10px",
              backgroundColor: isDragging ? "#F5F0FA" : "#FCFBFE",
              padding: "32px 20px",
              textAlign: "center",
              cursor: isUploading ? "not-allowed" : "pointer",
              outline: "none",
            }}
          >
            <div
              style={{
                width: "48px",
                height: "48px",
                borderRadius: "10px",
                backgroundColor: "#EEE7F5",
                color: "#967BAF",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                margin: "0 auto 14px",
              }}
            >
              <UploadCloud size={24} />
            </div>

            <div style={{ fontSize: "14.5px", fontWeight: "600", color: "#30283A", marginBottom: "4px" }}>
              {isDragging ? "Drop your document here" : "Drag and drop a file, or click to browse"}
            </div>

            <p style={{ fontSize: "12.5px", color: "#6F6878", margin: "0 auto 14px", maxWidth: "340px" }}>
              Supported formats: PDF, PNG, JPG, JPEG up to {MAX_UPLOAD_MB} MB.
            </p>

            <button
              type="button"
              disabled={isUploading}
              onClick={(e) => {
                e.stopPropagation();
                fileInputRef.current?.click();
              }}
              style={{
                padding: "7px 16px",
                backgroundColor: "#FFFFFF",
                color: "#967BAF",
                border: "1px solid #D8CBE6",
                borderRadius: "7px",
                fontWeight: "600",
                fontSize: "13px",
              }}
            >
              Browse Files
            </button>
          </div>

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "8px",
              marginTop: "12px",
              padding: "9px 12px",
              backgroundColor: "#FCFBFE",
              borderRadius: "8px",
              border: "1px solid #EAE5EF",
              fontSize: "12px",
              color: "#6F6878",
            }}
          >
            <div>
              <strong style={{ color: "#30283A" }}>Formats: </strong>
              PDF, PNG, JPG, JPEG
            </div>
            <div>
              <strong style={{ color: "#30283A" }}>Max size: </strong>
              {MAX_UPLOAD_MB} MB
            </div>
          </div>

          {validationError && (
            <div
              style={{
                marginTop: "14px",
                padding: "11px 14px",
                backgroundColor: "#FDF1F3",
                border: "1px solid #F4CCD2",
                borderRadius: "8px",
                color: "#B43C4E",
                fontSize: "13px",
                display: "flex",
                alignItems: "flex-start",
                gap: "8px",
              }}
            >
              <AlertCircle size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
              <span>{validationError}</span>
            </div>
          )}

          {duplicateNotice && !validationError && (
            <div
              style={{
                marginTop: "14px",
                padding: "11px 14px",
                backgroundColor: "#FDF7ED",
                border: "1px solid #F2DCB8",
                borderRadius: "8px",
                color: "#9A5B13",
                fontSize: "13px",
                display: "flex",
                alignItems: "flex-start",
                gap: "8px",
              }}
            >
              <AlertCircle size={16} style={{ flexShrink: 0, marginTop: "2px" }} />
              <span>{duplicateNotice}</span>
            </div>
          )}

          {file && (
            <div
              style={{
                marginTop: "16px",
                padding: "12px 14px",
                backgroundColor: "#FFFFFF",
                borderRadius: "8px",
                border: "1px solid #EAE5EF",
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "12px",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "10px", minWidth: 0 }}>
                <div
                  style={{
                    width: "36px",
                    height: "36px",
                    borderRadius: "8px",
                    backgroundColor: "#EEE7F5",
                    color: "#967BAF",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    flexShrink: 0,
                  }}
                >
                  {isPDF ? <FileText size={18} /> : <ImageIcon size={18} />}
                </div>

                <div style={{ minWidth: 0 }}>
                  <div
                    style={{
                      fontSize: "13px",
                      fontWeight: "600",
                      color: "#30283A",
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                  >
                    {file.name}
                  </div>
                  <div style={{ fontSize: "11.5px", color: "#6F6878", marginTop: "1px" }}>
                    {formatFileSize(file.size)} • {file.type || "Document"}
                  </div>
                </div>
              </div>

              {!isUploading && (
                <button
                  type="button"
                  onClick={handleRemoveFile}
                  title="Remove file"
                  style={{
                    border: "none",
                    backgroundColor: "transparent",
                    color: "#6F6878",
                    padding: "6px",
                    borderRadius: "6px",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                  }}
                >
                  <Trash2 size={16} />
                </button>
              )}
            </div>
          )}

          <div style={{ marginTop: "16px" }}>
            <button
              type="button"
              onClick={handleUpload}
              disabled={isUploading || !file}
              style={{
                width: "100%",
                padding: "11px 18px",
                backgroundColor: isUploading || !file ? "#D8CBE6" : "#967BAF",
                color: "#FFFFFF",
                border: "none",
                borderRadius: "8px",
                fontSize: "13.5px",
                fontWeight: "600",
                cursor: isUploading || !file ? "not-allowed" : "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                gap: "8px",
              }}
            >
              {isUploading ? (
                <>
                  <Loader2 size={16} style={{ animation: "spin 1s linear infinite" }} />
                  Processing Document...
                </>
              ) : (
                <>
                  <UploadCloud size={16} />
                  Upload & Process Document
                </>
              )}
            </button>
          </div>

          {apiError && (
            <div
              style={{
                marginTop: "14px",
                padding: "12px 14px",
                backgroundColor: "#FDF1F3",
                border: "1px solid #F4CCD2",
                borderRadius: "8px",
                color: "#B43C4E",
                fontSize: "13px",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "7px", fontWeight: "600", marginBottom: "4px" }}>
                <AlertCircle size={15} />
                Upload Failed
              </div>
              <p style={{ margin: 0, fontSize: "12.5px" }}>{apiError}</p>
            </div>
          )}
        </div>

        {/* Right: Pipeline Stages */}
        <div
          style={{
            backgroundColor: "#FFFFFF",
            borderRadius: "10px",
            border: "1px solid #EAE5EF",
            padding: "22px",
            boxShadow: "var(--shadow-xs)",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
          }}
        >
          <div>
            <h3 style={{ fontSize: "15px", fontWeight: "600", color: "#30283A", margin: "0 0 3px" }}>
              Processing Pipeline Stages
            </h3>
            <p style={{ fontSize: "12.5px", color: "#6F6878", margin: "0 0 16px" }}>
              Live stage progression synced with backend responses
            </p>

            <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
              <WorkflowStage
                number="01"
                title="Document Upload & Validation"
                description={
                  uploadStage === "completed"
                    ? `Saved as ${result?.filename || file?.name}`
                    : uploadStage === "uploading"
                    ? "Validating file header and saving to uploads..."
                    : "Checks format (.pdf, .png, .jpg) and 20 MB limit"
                }
                status={
                  uploadStage === "completed"
                    ? "confirmed"
                    : uploadStage === "uploading"
                    ? "active"
                    : uploadStage === "failed"
                    ? "failed"
                    : "pending"
                }
              />

              <WorkflowStage
                number="02"
                title="PyMuPDF / OpenCV + EasyOCR"
                description={
                  uploadStage === "completed"
                    ? `Extracted via ${result?.text_source === "pymupdf" ? "PyMuPDF (Digital PDF)" : result?.text_source === "easyocr" ? "OpenCV + EasyOCR" : result?.text_source || "OCR"} (${result?.pages_processed ?? 1} page${(result?.pages_processed ?? 1) > 1 ? "s" : ""})`
                    : uploadStage === "uploading"
                    ? "Extracting text with PyMuPDF or OpenCV + EasyOCR..."
                    : "Digital PDFs use PyMuPDF; scanned PDFs & images use OpenCV + EasyOCR"
                }
                status={
                  uploadStage === "completed"
                    ? "confirmed"
                    : uploadStage === "uploading"
                    ? "active"
                    : "pending"
                }
              />

              <WorkflowStage
                number="03"
                title="Keyword Classification & Regex"
                description={
                  uploadStage === "completed"
                    ? `Classified as ${result?.document_type || "Unknown"} (${result?.coverage_score ?? result?.confidence_score ?? 0}% field coverage)`
                    : uploadStage === "uploading"
                    ? "Classifying document type and extracting fields..."
                    : "Classifies Invoice / Form / Unknown and parses fields via regex"
                }
                status={
                  uploadStage === "completed"
                    ? "confirmed"
                    : uploadStage === "uploading"
                    ? "active"
                    : "pending"
                }
              />

              <WorkflowStage
                number="04"
                title="Rule Validation & SQLite Storage"
                description={
                  uploadStage === "completed"
                    ? `Validation: ${result?.validation_results?.status || "Pending"} • Saved to SQLite for review`
                    : "Runs financial & date rules, stores record in SQLite"
                }
                status={uploadStage === "completed" ? "confirmed" : "pending"}
              />
            </div>
          </div>

          <div
            style={{
              marginTop: "18px",
              padding: "10px 12px",
              backgroundColor: "#FCFBFE",
              borderRadius: "8px",
              border: "1px solid #EAE5EF",
              fontSize: "12px",
              color: "#6F6878",
            }}
          >
            <strong style={{ color: "#30283A" }}>Live Backend Sync: </strong>
            Stages update strictly from FastAPI processing responses.
          </div>
        </div>
      </div>

      {/* Success Result Card */}
      {uploadStage === "completed" && result && (
        <div
          style={{
            backgroundColor: "#FFFFFF",
            borderRadius: "10px",
            border: "1px solid #D8CBE6",
            padding: "22px",
            boxShadow: "var(--shadow-xs)",
          }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "12px",
              marginBottom: "18px",
              paddingBottom: "14px",
              borderBottom: "1px solid #EAE5EF",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
              <div
                style={{
                  width: "38px",
                  height: "38px",
                  borderRadius: "8px",
                  backgroundColor: "#EEF7F3",
                  color: "#2E6F56",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                <CheckCircle2 size={20} />
              </div>
              <div>
                <h3 style={{ fontSize: "16px", fontWeight: "600", color: "#30283A", margin: "0 0 2px" }}>
                  Document Ingested Successfully
                </h3>
                <p style={{ fontSize: "13px", color: "#6F6878", margin: 0 }}>
                  <strong style={{ color: "#30283A" }}>{result.filename}</strong> has been saved and parsed.
                </p>
              </div>
            </div>

            <span
              style={{
                padding: "4px 10px",
                borderRadius: "9999px",
                backgroundColor: "#EEF7F3",
                color: "#2E6F56",
                border: "1px solid #CBE3D7",
                fontSize: "12px",
                fontWeight: "600",
              }}
            >
              Processed
            </span>
          </div>

          <div style={{ display: "flex", gap: "10px", flexWrap: "wrap", marginBottom: "18px", fontSize: "12px" }}>
            <MetaChip label="Type" value={result.document_type || "Invoice"} />
            <MetaChip label="Engine" value={result.text_source || "OCR"} />
            <MetaChip label="Pages" value={`${result.pages_processed ?? 1} / ${result.page_count ?? 1}`} />
            <MetaChip
              label="Validation Status"
              value={result.validation_results?.status || `${result.coverage_score ?? result.confidence_score ?? 0}%`}
              accent
            />
          </div>

          <div style={{ marginBottom: "18px" }}>
            <h4 style={{ fontSize: "13px", fontWeight: "600", color: "#30283A", margin: "0 0 10px" }}>
              Extracted Fields Preview
            </h4>
            {result.document_type === "Form" ? (
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
                  gap: "10px",
                }}
              >
                <ExtractedFieldCard
                  label="Form Type"
                  value={result.extracted_fields?.form_type}
                />
                {(result.extracted_fields?.fields || []).slice(0, 7).map((pair, i) => (
                  <ExtractedFieldCard
                    key={i}
                    label={pair.label}
                    value={pair.value}
                  />
                ))}
              </div>
            ) : (
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
                  gap: "10px",
                }}
              >
                <ExtractedFieldCard
                  label="Vendor"
                  value={result.invoice_fields?.vendor_name || result.invoice_fields?.company_name}
                />
                <ExtractedFieldCard
                  label="Customer"
                  value={result.invoice_fields?.customer_name}
                />
                <ExtractedFieldCard
                  label="Invoice Number"
                  value={result.invoice_fields?.invoice_number}
                />
                <ExtractedFieldCard
                  label="Invoice Date"
                  value={result.invoice_fields?.invoice_date}
                />
                <ExtractedFieldCard
                  label="Due Date"
                  value={result.invoice_fields?.due_date}
                />
                <ExtractedFieldCard
                  label="Subtotal"
                  value={result.invoice_fields?.subtotal}
                />
                <ExtractedFieldCard
                  label="Tax Amount"
                  value={result.invoice_fields?.tax_amount}
                />
                <ExtractedFieldCard
                  label="Discount"
                  value={result.invoice_fields?.discount}
                />
                <ExtractedFieldCard
                  label="Total Amount"
                  value={
                    result.invoice_fields?.total_amount && result.invoice_fields.total_amount !== "Not found"
                      ? `${result.invoice_fields?.currency && result.invoice_fields.currency !== "Not found" ? result.invoice_fields.currency + " " : ""}${result.invoice_fields.total_amount}`
                      : null
                  }
                />
              </div>
            )}
          </div>

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "10px",
              borderTop: "1px solid #EAE5EF",
              paddingTop: "16px",
            }}
          >
            <button
              type="button"
              onClick={handleRemoveFile}
              style={{
                padding: "8px 14px",
                backgroundColor: "#FFFFFF",
                color: "#30283A",
                border: "1px solid #EAE5EF",
                borderRadius: "7px",
                fontWeight: "600",
                fontSize: "13px",
                display: "inline-flex",
                alignItems: "center",
                gap: "6px",
              }}
            >
              <UploadCloud size={14} />
              Upload Another
            </button>

            <div style={{ display: "flex", gap: "10px", flexWrap: "wrap" }}>
              <button
                type="button"
                onClick={() => navigate(`/review/${result.id}`)}
                style={{
                  padding: "8px 16px",
                  backgroundColor: "#967BAF",
                  color: "#FFFFFF",
                  border: "none",
                  borderRadius: "7px",
                  fontWeight: "600",
                  fontSize: "13px",
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "6px",
                }}
              >
                Open Verification
                <ArrowRight size={14} />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function MetaChip({ label, value, accent = false }) {
  return (
    <div
      style={{
        padding: "5px 10px",
        backgroundColor: "#FCFBFE",
        borderRadius: "6px",
        border: "1px solid #EAE5EF",
      }}
    >
      <span style={{ color: "#6F6878" }}>{label}: </span>
      <strong style={{ color: accent ? "#967BAF" : "#30283A" }}>{value}</strong>
    </div>
  );
}

function WorkflowStage({ number, title, description, status }) {
  const isConfirmed = status === "confirmed";
  const isActive = status === "active";
  const isFailed = status === "failed";

  return (
    <div
      style={{
        display: "flex",
        alignItems: "flex-start",
        gap: "11px",
        padding: "11px 12px",
        borderRadius: "8px",
        backgroundColor: isConfirmed
          ? "#EEF7F3"
          : isActive
          ? "#F5F0FA"
          : isFailed
          ? "#FDF1F3"
          : "#FCFBFE",
        border: `1px solid ${
          isConfirmed
            ? "#CBE3D7"
            : isActive
            ? "#C6B2D9"
            : isFailed
            ? "#F4CCD2"
            : "#EAE5EF"
        }`,
      }}
    >
      <div
        style={{
          width: "26px",
          height: "26px",
          borderRadius: "50%",
          backgroundColor: isConfirmed
            ? "#2E6F56"
            : isActive
            ? "#967BAF"
            : isFailed
            ? "#B43C4E"
            : "#EAE5EF",
          color: isConfirmed || isActive || isFailed ? "#FFFFFF" : "#6F6878",
          fontSize: "11px",
          fontWeight: "600",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          flexShrink: 0,
        }}
      >
        {isConfirmed ? (
          <Check size={14} />
        ) : isActive ? (
          <Loader2 size={14} style={{ animation: "spin 1s linear infinite" }} />
        ) : (
          number
        )}
      </div>

      <div style={{ minWidth: 0, flex: 1 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "2px", gap: "8px" }}>
          <h4 style={{ fontSize: "13px", fontWeight: "600", color: "#30283A", margin: 0 }}>
            {title}
          </h4>
          <span
            style={{
              fontSize: "10.5px",
              fontWeight: "600",
              padding: "1px 6px",
              borderRadius: "4px",
              textTransform: "uppercase",
              backgroundColor: isConfirmed
                ? "#DDEFE6"
                : isActive
                ? "#EEE7F5"
                : isFailed
                ? "#F9DCE1"
                : "#EFEAF5",
              color: isConfirmed
                ? "#2E6F56"
                : isActive
                ? "#40334F"
                : isFailed
                ? "#B43C4E"
                : "#6F6878",
            }}
          >
            {isConfirmed ? "Done" : isActive ? "Running" : isFailed ? "Failed" : "Pending"}
          </span>
        </div>
        <p style={{ fontSize: "12px", color: "#6F6878", margin: 0, lineHeight: 1.4 }}>
          {description}
        </p>
      </div>
    </div>
  );
}

function ExtractedFieldCard({ label, value }) {
  const displayVal = value && value !== "Not found" ? value : "Not detected";
  const isDetected = displayVal !== "Not detected";

  return (
    <div
      style={{
        padding: "10px 12px",
        backgroundColor: "#FCFBFE",
        borderRadius: "8px",
        border: "1px solid #EAE5EF",
      }}
    >
      <div style={{ fontSize: "11px", fontWeight: "500", color: "#6F6878", marginBottom: "3px" }}>
        {label}
      </div>
      <div
        style={{
          fontSize: "13px",
          fontWeight: isDetected ? "600" : "400",
          color: isDetected ? "#30283A" : "#9B93A4",
          whiteSpace: "nowrap",
          overflow: "hidden",
          textOverflow: "ellipsis",
        }}
        title={displayVal}
      >
        {displayVal}
      </div>
    </div>
  );
}
