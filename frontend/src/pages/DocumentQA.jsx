import { useEffect, useState, useRef, useMemo, useCallback } from "react";
import { Link } from "react-router-dom";
import {
  MessageSquareText,
  User,
  Send,
  FileText,
  Trash2,
  Copy,
  Check,
  AlertTriangle,
  ExternalLink,
  HelpCircle,
  Loader2,
  ArrowRight,
} from "lucide-react";
import { getDocuments, getDocument, askQuestion, getDocumentFileUrl } from "../services/api";

const SUGGESTED_QUESTIONS = [
  "What is the invoice number?",
  "Who is the vendor?",
  "What is the invoice date?",
  "What is the total invoice amount?",
  "What are the CGST and SGST amounts?",
  "What products are listed in this invoice?",
  "What is the customer name?",
  "What is the vendor GSTIN?",
];

export default function DocumentQA() {
  const [documents, setDocuments] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState("");
  const [selectedDoc, setSelectedDoc] = useState(null);
  const [question, setQuestion] = useState("");
  const [loadingDocs, setLoadingDocs] = useState(true);
  const [asking, setAsking] = useState(false);
  const [chatHistories, setChatHistories] = useState({});
  const [error, setError] = useState("");
  const [activeTab, setActiveTab] = useState("chat");
  const [copiedAnswerId, setCopiedAnswerId] = useState(null);

  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  const currentChatHistory = useMemo(() => {
    return selectedDocId ? chatHistories[selectedDocId] || [] : [];
  }, [chatHistories, selectedDocId]);

  useEffect(() => {
    let active = true;

    async function fetchDocuments() {
      try {
        const res = await getDocuments({ limit: 100 });
        const docs = res.documents || [];
        if (active) {
          setDocuments(docs);
          if (docs.length > 0) {
            setSelectedDocId(docs[0].id);
          }
        }
      } catch {
        if (active) {
          setError("Failed to load documents from backend. Verify the server is running.");
        }
      } finally {
        if (active) {
          setLoadingDocs(false);
        }
      }
    }

    fetchDocuments();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedDocId) return;
    let active = true;

    async function fetchDocDetails() {
      try {
        const docData = await getDocument(selectedDocId);
        if (active) {
          setSelectedDoc(docData);
        }
      } catch {
        // fallback if individual lookup fails
      }
    }

    fetchDocDetails();
    return () => {
      active = false;
    };
  }, [selectedDocId]);

  useEffect(() => {
    if (activeTab === "chat") {
      messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [currentChatHistory, asking, activeTab]);

  const handleAsk = useCallback(
    async (queryText) => {
      const q = (queryText || question).trim();
      if (!q || !selectedDocId || asking) return;

      setAsking(true);
      setError("");

      const turnId = Date.now();
      const userTimestamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

      const userTurn = {
        id: turnId,
        sender: "user",
        text: q,
        timestamp: userTimestamp,
      };

      setChatHistories((prev) => ({
        ...prev,
        [selectedDocId]: [...(prev[selectedDocId] || []), userTurn],
      }));

      setQuestion("");

      try {
        const response = await askQuestion(selectedDocId, q);

        const aiTurn = {
          id: turnId + 1,
          sender: "ai",
          question: q,
          answer: response.answer,
          confidence: response.confidence,
          confidence_level: response.confidence_level,
          source_text: response.source_text,
          explanation: response.explanation,
          model: response.model || "impira/layoutlm-document-qa",
          source_type: response.source_type || null,
          field_name: response.field_name || null,
          page_number: response.page_number != null ? response.page_number : null,
          pages_searched: response.pages_searched != null ? response.pages_searched : null,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          isError: false,
        };

        setChatHistories((prev) => ({
          ...prev,
          [selectedDocId]: [...(prev[selectedDocId] || []), aiTurn],
        }));
      } catch (err) {
        const errorTurn = {
          id: turnId + 1,
          sender: "ai",
          question: q,
          answer: null,
          error: err.message || "Failed to retrieve answer from Document QA model.",
          confidence: 0,
          confidence_level: "LOW",
          model: "impira/layoutlm-document-qa",
          page_number: null,
          pages_searched: null,
          timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          isError: true,
        };

        setChatHistories((prev) => ({
          ...prev,
          [selectedDocId]: [...(prev[selectedDocId] || []), errorTurn],
        }));
      } finally {
        setAsking(false);
        setTimeout(() => inputRef.current?.focus(), 100);
      }
    },
    [question, selectedDocId, asking]
  );

  const handleClearChat = () => {
    if (!selectedDocId) return;
    setChatHistories((prev) => ({
      ...prev,
      [selectedDocId]: [],
    }));
  };

  const handleCopyAnswer = (answerText, turnId) => {
    if (!navigator.clipboard || !answerText) return;
    navigator.clipboard.writeText(answerText);
    setCopiedAnswerId(turnId);
    setTimeout(() => setCopiedAnswerId(null), 2000);
  };

  if (loadingDocs) {
    return (
      <div style={{ padding: "72px 20px", textAlign: "center", color: "#6F6878" }}>
        <Loader2 size={28} color="#967BAF" style={{ animation: "spin 1s linear infinite", marginBottom: "10px" }} />
        <h2 style={{ fontSize: "16px", color: "#30283A", margin: "0 0 4px" }}>Loading Document Assistant...</h2>
        <p style={{ color: "#6F6878", fontSize: "13px", margin: 0 }}>Fetching ingested documents</p>
      </div>
    );
  }

  if (documents.length === 0) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: "20px" }}>
        <div>
          <h2 style={{ fontSize: "20px", fontWeight: "600", color: "#30283A", margin: "0 0 4px" }}>
            Document Assistant
          </h2>
          <p style={{ color: "#6F6878", fontSize: "13.5px", margin: 0 }}>
            Ask natural language questions grounded in your uploaded documents.
          </p>
        </div>

        <div
          style={{
            backgroundColor: "#FFFFFF",
            borderRadius: "10px",
            border: "1px solid #EAE5EF",
            padding: "48px 24px",
            textAlign: "center",
          }}
        >
          <div
            style={{
              width: "48px",
              height: "48px",
              borderRadius: "10px",
              backgroundColor: "#EEE7F5",
              color: "#967BAF",
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              marginBottom: "14px",
            }}
          >
            <MessageSquareText size={22} />
          </div>
          <h3 style={{ fontSize: "16px", fontWeight: "600", color: "#30283A", margin: "0 0 6px" }}>
            No Documents Available
          </h3>
          <p style={{ color: "#6F6878", fontSize: "13px", margin: "0 0 20px", maxWidth: "420px", marginInline: "auto" }}>
            Upload an invoice, receipt, or form to start asking questions across its pages.
          </p>
          <Link
            to="/upload"
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "6px",
              padding: "9px 18px",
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
        </div>
      </div>
    );
  }

  const isLayoutLM =
    selectedDoc?.extraction_method === "layoutlm" ||
    Boolean(selectedDoc?.layoutlm_fields && Object.keys(selectedDoc?.layoutlm_fields).length > 0);

  const activeFields =
    isLayoutLM && selectedDoc?.layoutlm_fields && Object.keys(selectedDoc?.layoutlm_fields).length > 0
      ? selectedDoc.layoutlm_fields
      : selectedDoc?.invoice_fields || selectedDoc?.extracted_fields || {};

  const vendorName = activeFields.vendor_name || activeFields.company_name || null;
  const invoiceNumber = activeFields.invoice_number || null;
  const invoiceDate = activeFields.invoice_date || null;
  const rawTotal = activeFields.total_amount || activeFields.subtotal || null;
  const currency =
    activeFields.currency && activeFields.currency !== "Not found"
      ? activeFields.currency
      : rawTotal
      ? "₹"
      : "";
  const totalAmountFormatted = rawTotal && rawTotal !== "Not found" ? `${currency} ${rawTotal}` : null;
  const gstinNumber = activeFields.vendor_gstin || activeFields.gst_number || null;

  const isPdf = selectedDoc?.filename?.toLowerCase().endsWith(".pdf");
  const fileUrl = selectedDocId ? getDocumentFileUrl(selectedDocId) : null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "18px", paddingBottom: "32px" }}>
      {/* Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-end",
          flexWrap: "wrap",
          gap: "12px",
        }}
      >
        <div>
          <h2 style={{ fontSize: "20px", fontWeight: "600", color: "#30283A", margin: "0 0 4px" }}>
            Document Assistant (Q&A)
          </h2>
          <p style={{ color: "#6F6878", fontSize: "13.5px", margin: 0 }}>
            Query extracted fields, line items, and multi-page document content with page attribution.
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <Link
            to="/history"
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "6px",
              padding: "7px 12px",
              backgroundColor: "#FFFFFF",
              color: "#30283A",
              border: "1px solid #EAE5EF",
              borderRadius: "7px",
              fontSize: "12.5px",
              fontWeight: "600",
              textDecoration: "none",
            }}
          >
            <FileText size={14} color="#6F6878" />
            Archive
          </Link>
          <Link
            to={selectedDocId ? `/review/${selectedDocId}` : "/review"}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "5px",
              padding: "7px 14px",
              backgroundColor: "#967BAF",
              color: "#FFFFFF",
              borderRadius: "7px",
              fontSize: "12.5px",
              fontWeight: "600",
              textDecoration: "none",
            }}
          >
            Verification
            <ArrowRight size={13} />
          </Link>
        </div>
      </div>

      {error && (
        <div
          style={{
            backgroundColor: "#FDF1F3",
            border: "1px solid #F4CCD2",
            color: "#B43C4E",
            padding: "11px 14px",
            borderRadius: "8px",
            fontSize: "13px",
            display: "flex",
            alignItems: "center",
            gap: "8px",
          }}
        >
          <AlertTriangle size={15} />
          <span>{error}</span>
        </div>
      )}

      {/* Document Selector Bar */}
      <div
        style={{
          backgroundColor: "#FFFFFF",
          padding: "14px 18px",
          borderRadius: "10px",
          border: "1px solid #EAE5EF",
          boxShadow: "var(--shadow-xs)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          flexWrap: "wrap",
          gap: "12px",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "10px", flex: "1 1 320px" }}>
          <label
            htmlFor="target-doc-select"
            style={{
              fontSize: "12px",
              fontWeight: "600",
              color: "#6F6878",
              whiteSpace: "nowrap",
              textTransform: "uppercase",
              letterSpacing: "0.04em",
            }}
          >
            Document:
          </label>
          <select
            id="target-doc-select"
            value={selectedDocId}
            onChange={(e) => setSelectedDocId(e.target.value)}
            style={{
              flex: 1,
              padding: "8px 12px",
              border: "1px solid #EAE5EF",
              borderRadius: "7px",
              fontSize: "13px",
              color: "#30283A",
              backgroundColor: "#FFFFFF",
              fontWeight: "500",
              outline: "none",
              cursor: "pointer",
            }}
          >
            {documents.map((d) => (
              <option key={d.id} value={d.id}>
                {d.filename} — ({d.document_type || "Invoice"} • {d.coverage_score ?? d.confidence_score ?? 0}% score)
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: "flex", gap: "6px" }}>
          <button
            type="button"
            onClick={() => setActiveTab("chat")}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "6px",
              padding: "7px 13px",
              borderRadius: "7px",
              fontSize: "12.5px",
              fontWeight: "600",
              border: "1px solid",
              borderColor: activeTab === "chat" ? "#967BAF" : "#EAE5EF",
              backgroundColor: activeTab === "chat" ? "#EEE7F5" : "#FFFFFF",
              color: activeTab === "chat" ? "#40334F" : "#6F6878",
            }}
          >
            <MessageSquareText size={14} />
            Q&A Chat
          </button>

          <button
            type="button"
            onClick={() => setActiveTab("preview")}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: "6px",
              padding: "7px 13px",
              borderRadius: "7px",
              fontSize: "12.5px",
              fontWeight: "600",
              border: "1px solid",
              borderColor: activeTab === "preview" ? "#967BAF" : "#EAE5EF",
              backgroundColor: activeTab === "preview" ? "#EEE7F5" : "#FFFFFF",
              color: activeTab === "preview" ? "#40334F" : "#6F6878",
            }}
          >
            <FileText size={14} />
            Document Preview
          </button>
        </div>
      </div>

      {/* Workspace */}
      <div className={activeTab === "preview" ? "" : "qa-workspace-grid"}>
        {activeTab === "chat" && (
          <div style={{ display: "flex", flexDirection: "column", gap: "14px" }}>
            <div
              style={{
                backgroundColor: "#FFFFFF",
                borderRadius: "10px",
                border: "1px solid #EAE5EF",
                boxShadow: "var(--shadow-xs)",
                padding: "16px 18px",
              }}
            >
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "flex-start",
                  marginBottom: "12px",
                  paddingBottom: "10px",
                  borderBottom: "1px solid #EAE5EF",
                  gap: "8px",
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <span style={{ fontSize: "11px", fontWeight: "600", color: "#6F6878", textTransform: "uppercase" }}>
                    Active Context
                  </span>
                  <h3 style={{ fontSize: "14px", fontWeight: "600", color: "#30283A", margin: "3px 0 0", wordBreak: "break-word" }}>
                    {selectedDoc?.filename}
                  </h3>
                </div>
                <span
                  style={{
                    padding: "2px 8px",
                    fontSize: "11px",
                    fontWeight: "600",
                    borderRadius: "9999px",
                    backgroundColor: isLayoutLM ? "#EEE7F5" : "#F8F7FB",
                    color: isLayoutLM ? "#40334F" : "#6F6878",
                    border: `1px solid ${isLayoutLM ? "#D8CBE6" : "#EAE5EF"}`,
                    whiteSpace: "nowrap",
                  }}
                >
                  {isLayoutLM ? "LayoutLMv3" : "Baseline"}
                </span>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: "8px", fontSize: "12.5px" }}>
                <ContextFieldRow label="Type" value={selectedDoc?.document_type || "Invoice"} />
                <ContextFieldRow label="Vendor" value={vendorName} highlight={Boolean(vendorName)} />
                <ContextFieldRow label="Invoice #" value={invoiceNumber} isMono={Boolean(invoiceNumber)} />
                <ContextFieldRow label="Date" value={invoiceDate} />
                <ContextFieldRow label="Total" value={totalAmountFormatted} highlight={Boolean(totalAmountFormatted)} />
                <ContextFieldRow label="GSTIN" value={gstinNumber} isMono={Boolean(gstinNumber)} />
                <ContextFieldRow
                  label="Verification"
                  value={selectedDoc?.verified ? "Verified" : "Pending Review"}
                  textColor={selectedDoc?.verified ? "#2E6F56" : "#9A5B13"}
                />
                <ContextFieldRow
                  label="Pages"
                  value={selectedDoc?.page_count ? `${selectedDoc.page_count}` : "1"}
                />
              </div>

              <div
                style={{
                  marginTop: "14px",
                  paddingTop: "12px",
                  borderTop: "1px solid #EAE5EF",
                  display: "flex",
                  gap: "8px",
                }}
              >
                <a
                  href={fileUrl}
                  target="_blank"
                  rel="noreferrer"
                  style={{
                    flex: 1,
                    display: "inline-flex",
                    alignItems: "center",
                    justifyContent: "center",
                    gap: "4px",
                    padding: "7px 10px",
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
                <Link
                  to={`/review/${selectedDocId}`}
                  style={{
                    flex: 1,
                    display: "inline-flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: "7px 10px",
                    fontSize: "12px",
                    fontWeight: "600",
                    color: "#40334F",
                    backgroundColor: "#EEE7F5",
                    border: "1px solid #D8CBE6",
                    borderRadius: "6px",
                    textDecoration: "none",
                  }}
                >
                  Verify Fields
                </Link>
              </div>
            </div>

            <div
              style={{
                backgroundColor: "#FFFFFF",
                borderRadius: "10px",
                border: "1px solid #EAE5EF",
                padding: "14px 16px",
                fontSize: "12px",
                color: "#6F6878",
                lineHeight: 1.5,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "6px", color: "#30283A", fontWeight: "600", marginBottom: "4px" }}>
                <HelpCircle size={14} color="#967BAF" />
                <span>Extractive QA (O3)</span>
              </div>
              <p style={{ margin: "0 0 6px" }}>
                Searches structured fields, line items, and every document page to extract grounded answers.
              </p>
              <div style={{ fontSize: "11px", color: "#6F6878" }}>
                Model: <code>impira/layoutlm-document-qa</code>
              </div>
            </div>
          </div>
        )}

        {activeTab === "preview" && (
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
                padding: "12px 18px",
                borderBottom: "1px solid #EAE5EF",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                backgroundColor: "#FCFBFE",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <FileText size={15} color="#967BAF" />
                <span style={{ fontWeight: "600", color: "#30283A", fontSize: "13.5px" }}>
                  {selectedDoc?.filename}
                </span>
              </div>
              <a
                href={fileUrl}
                target="_blank"
                rel="noreferrer"
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "4px",
                  fontSize: "12px",
                  color: "#967BAF",
                  fontWeight: "600",
                  textDecoration: "none",
                }}
              >
                Open in Tab
                <ExternalLink size={12} />
              </a>
            </div>
            <div style={{ minHeight: "580px", backgroundColor: "#F8F7FB", display: "flex", alignItems: "center", justifyContent: "center", padding: "16px" }}>
              {isPdf ? (
                <iframe
                  src={fileUrl}
                  title="Document Preview"
                  style={{ width: "100%", height: "620px", border: "1px solid #EAE5EF", borderRadius: "8px", backgroundColor: "#FFFFFF" }}
                />
              ) : (
                <img
                  src={fileUrl}
                  alt="Document Preview"
                  style={{ maxWidth: "100%", maxHeight: "620px", objectFit: "contain", borderRadius: "8px", border: "1px solid #EAE5EF" }}
                />
              )}
            </div>
          </div>
        )}

        {activeTab === "chat" && (
          <div
            style={{
              backgroundColor: "#FFFFFF",
              borderRadius: "10px",
              border: "1px solid #EAE5EF",
              boxShadow: "var(--shadow-xs)",
              display: "flex",
              flexDirection: "column",
              height: "min(680px, calc(100vh - 220px))",
              minHeight: "500px",
              overflow: "hidden",
            }}
          >
            <div
              style={{
                padding: "12px 18px",
                borderBottom: "1px solid #EAE5EF",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                backgroundColor: "#FCFBFE",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                <span
                  style={{
                    width: "30px",
                    height: "30px",
                    borderRadius: "7px",
                    backgroundColor: "#EEE7F5",
                    color: "#967BAF",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                  }}
                >
                  <MessageSquareText size={15} />
                </span>
                <div>
                  <div style={{ fontWeight: "600", color: "#30283A", fontSize: "13.5px" }}>
                    Document Q&A Session
                  </div>
                  <div style={{ fontSize: "11.5px", color: "#6F6878" }}>
                    {currentChatHistory.length / 2} {currentChatHistory.length / 2 === 1 ? "question" : "questions"} asked
                  </div>
                </div>
              </div>

              {currentChatHistory.length > 0 && (
                <button
                  type="button"
                  onClick={handleClearChat}
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "5px",
                    padding: "5px 10px",
                    borderRadius: "6px",
                    backgroundColor: "#FFFFFF",
                    border: "1px solid #EAE5EF",
                    color: "#6F6878",
                    fontSize: "12px",
                    fontWeight: "500",
                  }}
                >
                  <Trash2 size={12} />
                  Clear
                </button>
              )}
            </div>

            <div
              style={{
                flex: 1,
                overflowY: "auto",
                padding: "18px",
                display: "flex",
                flexDirection: "column",
                gap: "16px",
                backgroundColor: "#F8F7FB",
              }}
            >
              {currentChatHistory.length === 0 ? (
                <div style={{ padding: "8px 4px" }}>
                  <div
                    style={{
                      backgroundColor: "#FFFFFF",
                      borderRadius: "10px",
                      border: "1px solid #EAE5EF",
                      padding: "20px",
                      marginBottom: "16px",
                      textAlign: "center",
                    }}
                  >
                    <h3 style={{ fontSize: "15.5px", fontWeight: "600", color: "#30283A", margin: "0 0 4px" }}>
                      Ask a Question About This Document
                    </h3>
                    <p style={{ fontSize: "13px", color: "#6F6878", margin: "0 auto", maxWidth: "480px" }}>
                      Choose a suggested prompt below or enter your own question. Answers include confidence scores and source page attribution.
                    </p>
                  </div>

                  <div style={{ fontSize: "11.5px", fontWeight: "600", color: "#6F6878", textTransform: "uppercase", letterSpacing: "0.04em", marginBottom: "8px" }}>
                    Suggested Questions
                  </div>
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))",
                      gap: "8px",
                    }}
                  >
                    {SUGGESTED_QUESTIONS.map((sq, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => handleAsk(sq)}
                        disabled={asking}
                        style={{
                          textAlign: "left",
                          padding: "10px 12px",
                          borderRadius: "8px",
                          backgroundColor: "#FFFFFF",
                          border: "1px solid #EAE5EF",
                          color: "#30283A",
                          fontSize: "12.5px",
                          fontWeight: "500",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "space-between",
                          gap: "8px",
                        }}
                        onMouseEnter={(e) => {
                          e.currentTarget.style.borderColor = "#C6B2D9";
                          e.currentTarget.style.backgroundColor = "#F5F0FA";
                        }}
                        onMouseLeave={(e) => {
                          e.currentTarget.style.borderColor = "#EAE5EF";
                          e.currentTarget.style.backgroundColor = "#FFFFFF";
                        }}
                      >
                        <span>{sq}</span>
                        <ArrowRight size={13} color="#967BAF" />
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                currentChatHistory.map((item) => {
                  if (item.sender === "user") {
                    return (
                      <div key={item.id} style={{ display: "flex", justifyContent: "flex-end", alignItems: "flex-start", gap: "8px" }}>
                        <div
                          style={{
                            maxWidth: "75%",
                            backgroundColor: "#EEE7F5",
                            border: "1px solid #D8CBE6",
                            color: "#40334F",
                            padding: "10px 14px",
                            borderRadius: "10px 10px 2px 10px",
                          }}
                        >
                          <div style={{ fontSize: "13.5px", lineHeight: 1.45 }}>{item.text}</div>
                          <div style={{ fontSize: "10px", color: "#6F6878", textAlign: "right", marginTop: "3px" }}>
                            {item.timestamp}
                          </div>
                        </div>
                        <span
                          style={{
                            width: "28px",
                            height: "28px",
                            borderRadius: "50%",
                            backgroundColor: "#EEE7F5",
                            color: "#40334F",
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "center",
                            flexShrink: 0,
                          }}
                        >
                          <User size={14} />
                        </span>
                      </div>
                    );
                  }

                  return (
                    <div key={item.id} style={{ display: "flex", justifyContent: "flex-start", alignItems: "flex-start", gap: "8px" }}>
                      <span
                        style={{
                          width: "28px",
                          height: "28px",
                          borderRadius: "50%",
                          backgroundColor: item.isError ? "#FDF1F3" : "#EEE7F5",
                          color: item.isError ? "#B43C4E" : "#967BAF",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          flexShrink: 0,
                        }}
                      >
                        {item.isError ? <AlertTriangle size={14} /> : <MessageSquareText size={14} />}
                      </span>

                      <div
                        style={{
                          maxWidth: "85%",
                          backgroundColor: "#FFFFFF",
                          borderRadius: "10px 10px 10px 2px",
                          border: item.isError ? "1px solid #F4CCD2" : "1px solid #EAE5EF",
                          overflow: "hidden",
                        }}
                      >
                        <div
                          style={{
                            padding: "8px 12px",
                            backgroundColor: item.isError ? "#FDF1F3" : "#FCFBFE",
                            borderBottom: item.isError ? "1px solid #F4CCD2" : "1px solid #EAE5EF",
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            flexWrap: "wrap",
                            gap: "8px",
                            fontSize: "11px",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
                            <span style={{ fontWeight: "600", color: item.isError ? "#B43C4E" : "#40334F" }}>
                              {item.isError ? "Notice" : "Extracted Answer"}
                            </span>

                            {!item.isError && item.source_type && (
                              <span
                                style={{
                                  padding: "2px 7px",
                                  borderRadius: "9999px",
                                  fontSize: "11px",
                                  fontWeight: "600",
                                  backgroundColor: "#EEF7F3",
                                  color: "#2E6F56",
                                  border: "1px solid #CBE3D7",
                                }}
                              >
                                {item.source_type === "structured_field"
                                  ? `Field: ${item.field_name || "Canonical"}`
                                  : item.source_type === "line_items"
                                  ? "Line Items"
                                  : item.source_type === "document_text"
                                  ? "Document Text"
                                  : item.source_type === "unanswerable"
                                  ? "Not Found"
                                  : "LayoutLM QA"}
                              </span>
                            )}

                            {!item.isError && item.page_number != null && (
                              <span
                                style={{
                                  display: "inline-flex",
                                  alignItems: "center",
                                  gap: "4px",
                                  padding: "2px 7px",
                                  borderRadius: "9999px",
                                  fontSize: "11px",
                                  fontWeight: "600",
                                  backgroundColor: "#EEE7F5",
                                  color: "#40334F",
                                }}
                              >
                                <FileText size={11} />
                                {item.pages_searched != null
                                  ? `Page ${item.page_number} of ${item.pages_searched}`
                                  : `Page ${item.page_number}`}
                              </span>
                            )}
                          </div>

                          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                            {item.confidence !== undefined && (
                              <ConfidenceBadge score={item.confidence} level={item.confidence_level} />
                            )}
                            <span style={{ color: "#6F6878" }}>{item.timestamp}</span>
                          </div>
                        </div>

                        <div style={{ padding: "12px 14px" }}>
                          {item.answer ? (
                            <div>
                              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "6px" }}>
                                <span style={{ fontSize: "11.5px", color: "#6F6878", fontWeight: "600" }}>Answer</span>
                                <button
                                  type="button"
                                  onClick={() => handleCopyAnswer(item.answer, item.id)}
                                  style={{
                                    background: "none",
                                    border: "none",
                                    padding: "2px 4px",
                                    color: "#967BAF",
                                    fontSize: "11px",
                                    fontWeight: "600",
                                    display: "inline-flex",
                                    alignItems: "center",
                                    gap: "3px",
                                  }}
                                >
                                  {copiedAnswerId === item.id ? <Check size={12} /> : <Copy size={12} />}
                                  {copiedAnswerId === item.id ? "Copied" : "Copy"}
                                </button>
                              </div>
                              <div
                                style={{
                                  fontSize: "14.5px",
                                  fontWeight: "600",
                                  color: "#30283A",
                                  backgroundColor: "#FCFBFE",
                                  padding: "10px 12px",
                                  borderRadius: "7px",
                                  border: "1px solid #EAE5EF",
                                  whiteSpace: "pre-line",
                                  wordBreak: "break-word",
                                }}
                              >
                                {item.answer}
                              </div>
                            </div>
                          ) : (
                            <div style={{ fontSize: "13px", color: "#6F6878" }}>
                              {item.error || item.explanation || "No matching information found in this document."}
                            </div>
                          )}

                          {item.source_text && (
                            <div
                              style={{
                                marginTop: "10px",
                                padding: "8px 10px",
                                backgroundColor: "#FCFBFE",
                                borderRadius: "6px",
                                border: "1px dashed #D8CBE6",
                                fontSize: "12px",
                                color: "#6F6878",
                              }}
                            >
                              <strong style={{ color: "#30283A", fontSize: "11px" }}>Evidence: </strong>
                              <span style={{ fontStyle: "italic" }}>&ldquo;...{item.source_text}...&rdquo;</span>
                            </div>
                          )}

                          <div
                            style={{
                              marginTop: "8px",
                              fontSize: "11px",
                              color: "#6F6878",
                              display: "flex",
                              justifyContent: "space-between",
                              flexWrap: "wrap",
                              gap: "8px",
                            }}
                          >
                            {item.model && (
                              <span>
                                Model: <code style={{ fontFamily: "var(--font-mono)" }}>{item.model}</code>
                              </span>
                            )}
                            {!item.isError && item.page_number != null && (
                              <span>
                                Source: <strong style={{ color: "#30283A" }}>Page {item.page_number}</strong>
                                {item.pages_searched != null
                                  ? ` (${item.pages_searched} page${item.pages_searched === 1 ? "" : "s"} searched)`
                                  : ""}
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })
              )}

              {asking && (
                <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                  <span
                    style={{
                      width: "28px",
                      height: "28px",
                      borderRadius: "50%",
                      backgroundColor: "#EEE7F5",
                      color: "#967BAF",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                    }}
                  >
                    <Loader2 size={14} style={{ animation: "spin 1s linear infinite" }} />
                  </span>
                  <div
                    style={{
                      backgroundColor: "#FFFFFF",
                      borderRadius: "10px",
                      border: "1px solid #EAE5EF",
                      padding: "10px 14px",
                      fontSize: "13px",
                      color: "#6F6878",
                    }}
                  >
                    Searching document pages...
                  </div>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>

            {currentChatHistory.length > 0 && (
              <div
                style={{
                  padding: "8px 14px",
                  backgroundColor: "#FCFBFE",
                  borderTop: "1px solid #EAE5EF",
                  display: "flex",
                  alignItems: "center",
                  gap: "6px",
                  overflowX: "auto",
                  whiteSpace: "nowrap",
                }}
              >
                <span style={{ fontSize: "11px", color: "#6F6878", fontWeight: "600" }}>Follow up:</span>
                {SUGGESTED_QUESTIONS.slice(0, 4).map((sq, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => handleAsk(sq)}
                    disabled={asking}
                    style={{
                      padding: "4px 10px",
                      borderRadius: "9999px",
                      backgroundColor: "#FFFFFF",
                      border: "1px solid #EAE5EF",
                      fontSize: "11.5px",
                      color: "#30283A",
                    }}
                  >
                    {sq}
                  </button>
                ))}
              </div>
            )}

            <div style={{ padding: "12px 16px", borderTop: "1px solid #EAE5EF", backgroundColor: "#FFFFFF" }}>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  handleAsk();
                }}
                style={{ display: "flex", gap: "8px", alignItems: "center" }}
              >
                <input
                  ref={inputRef}
                  type="text"
                  placeholder="Ask a question about this document..."
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  disabled={asking}
                  style={{
                    flex: 1,
                    padding: "10px 14px",
                    borderRadius: "8px",
                    border: "1px solid #EAE5EF",
                    fontSize: "13.5px",
                    color: "#30283A",
                    backgroundColor: "#FFFFFF",
                    outline: "none",
                  }}
                />
                <button
                  type="submit"
                  disabled={asking || !question.trim()}
                  aria-label="Send Question"
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "6px",
                    padding: "10px 18px",
                    borderRadius: "8px",
                    backgroundColor: asking || !question.trim() ? "#D8CBE6" : "#967BAF",
                    color: "#FFFFFF",
                    border: "none",
                    fontWeight: "600",
                    fontSize: "13.5px",
                    cursor: asking || !question.trim() ? "not-allowed" : "pointer",
                  }}
                >
                  <Send size={14} />
                  <span>{asking ? "Asking..." : "Ask"}</span>
                </button>
              </form>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function ContextFieldRow({ label, value, highlight = false, isMono = false, textColor }) {
  const displayVal = value && value !== "Not found" ? value : "—";
  const isAvailable = displayVal !== "—";

  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: "8px" }}>
      <span style={{ color: "#6F6878", fontWeight: "500", whiteSpace: "nowrap" }}>{label}:</span>
      <span
        style={{
          fontWeight: highlight ? "600" : isAvailable ? "500" : "400",
          color: textColor || (isAvailable ? "#30283A" : "#9B93A4"),
          fontFamily: isMono ? "var(--font-mono)" : "inherit",
          textAlign: "right",
          wordBreak: "break-word",
        }}
      >
        {displayVal}
      </span>
    </div>
  );
}

function ConfidenceBadge({ score, level }) {
  const percentage = (score * 100).toFixed(1);
  const isHigh = score >= 0.8 || level === "VERY_HIGH" || level === "HIGH";
  const isMedium = (score >= 0.5 && score < 0.8) || level === "MEDIUM";

  let bg = "#FDF1F3";
  let text = "#B43C4E";
  let border = "#F4CCD2";

  if (isHigh) {
    bg = "#EEF7F3";
    text = "#2E6F56";
    border = "#CBE3D7";
  } else if (isMedium) {
    bg = "#FDF7ED";
    text = "#9A5B13";
    border = "#F2DCB8";
  }

  return (
    <span
      style={{
        padding: "2px 7px",
        borderRadius: "9999px",
        fontWeight: "600",
        fontSize: "11px",
        backgroundColor: bg,
        color: text,
        border: `1px solid ${border}`,
      }}
    >
      {percentage}% ({level || (isHigh ? "HIGH" : isMedium ? "MED" : "LOW")})
    </span>
  );
}
