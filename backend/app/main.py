import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import (
    CONTENT_TYPES,
    MAX_UPLOAD_BYTES,
    SUPPORTED_EXTENSIONS,
    UPLOAD_DIR,
)
from app.database import (
    dashboard_stats,
    delete_document,
    get_audit_log,
    get_document,
    init_db,
    insert_audit_entry,
    insert_document,
    labeled_documents,
    list_documents,
    set_ground_truth,
    set_verified,
    update_fields,
)
from app.logging_config import setup_logging
from app.processing import (
    CONFIDENCE_METHOD,
    INVOICE_FIELD_KEYS,
    NOT_FOUND,
    coverage_score,
    empty_invoice_fields,
    process_file,
    value_present,
)
from app.schemas import (
    FieldUpdate,
    GroundTruthRequest,
    VerifyRequest,
)
from app.validation import validate_document

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Intelligent Document Processing API",
    description="Intelligent Document Processing for Forms and Invoices using PyMuPDF, OpenCV, EasyOCR, and rule-based extraction & validation.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _safe_filename(filename):
    base = os.path.basename(filename or "document")
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    return (cleaned or "document")[:180]


def _calculate_field_coverage(
    fields: dict | None,
    document_type: str = "Invoice",
    extracted_fields: dict | None = None,
) -> float:
    """Calculate heuristic field coverage percentage without fabricating missing fields."""
    if document_type == "Form":
        pairs = (extracted_fields or {}).get("fields") or []
        if not pairs:
            return 0.0
        found = sum(1 for pair in pairs if isinstance(pair, dict) and value_present(pair.get("value")))
        return round((found / max(len(pairs), 1)) * 100.0, 1)

    if not fields:
        return 0.0
    values = [fields.get(key) for key in INVOICE_FIELD_KEYS]
    return coverage_score(values)


def _public_document(document, include_text=True):
    baseline_extracted = dict(document.get("extracted_fields") or {})
    baseline_invoice = dict(document.get("invoice_fields") or {})
    active_fields = dict(baseline_invoice or baseline_extracted)

    if "company_name" not in active_fields and "vendor_name" in active_fields:
        active_fields["company_name"] = active_fields["vendor_name"]
    if "vendor_name" not in active_fields and "company_name" in active_fields:
        active_fields["vendor_name"] = active_fields["company_name"]

    doc_type = document.get("document_type") or "Unknown"
    line_items = document.get("line_items") or []
    cov_score = document.get("confidence_score")
    if cov_score is None:
        cov_score = _calculate_field_coverage(active_fields, doc_type, baseline_extracted)

    val_results = document.get("validation_results")
    if not val_results:
        val_results = validate_document(
            fields=active_fields,
            document_type=doc_type,
            extracted_fields=baseline_extracted,
            line_items=line_items,
        )

    payload = {
        "id": document["id"],
        "filename": document["filename"],
        "document_type": doc_type,
        "uploaded_at": document["uploaded_at"],
        "processing_status": document["processing_status"],
        "invoice_fields": active_fields,
        "extracted_fields": baseline_extracted,
        "extraction_method": "rule_based",
        "line_items": line_items,
        "validation_results": val_results,
        "confidence_score": cov_score,
        "coverage_score": cov_score,
        "confidence_method": document.get("confidence_method") or CONFIDENCE_METHOD,
        "verified": document["verified"],
        "verified_at": document["verified_at"],
        "processing_error": document["processing_error"],
        "page_count": document["page_count"],
        "pages_processed": document["pages_processed"],
        "text_source": document["text_source"],
        "message": document["message"],
        "ground_truth": document["ground_truth"],
    }
    if include_text:
        payload["extracted_text"] = document.get("extracted_text", "")
    else:
        payload["extracted_text_preview"] = document.get(
            "extracted_text_preview",
            (document.get("extracted_text") or "")[:240],
        )
    return payload


def _upload_response(document):
    payload = _public_document(document, include_text=True)
    return {
        "message": payload["message"],
        "filename": payload["filename"],
        "document_type": payload["document_type"],
        "extracted_text": payload["extracted_text"],
        "invoice_fields": payload["invoice_fields"],
        **payload,
    }


def _require_document(document_id):
    document, file_path = get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return document, file_path


def _recalculate(document_type, invoice_fields, extracted_fields):
    if document_type == "Form":
        pairs = extracted_fields.get("fields") or []
        found = sum(
            1
            for pair in pairs
            if isinstance(pair, dict) and value_present(pair.get("value"))
        )
        expected = max(len(pairs), 1)
        score = round((found / expected) * 100, 2)
        invoice_fields["confidence_score"] = score
        invoice_fields["confidence_method"] = CONFIDENCE_METHOD
        return score

    values = [invoice_fields.get(key) for key in INVOICE_FIELD_KEYS]
    score = coverage_score(values)
    invoice_fields["confidence_score"] = score
    invoice_fields["confidence_method"] = CONFIDENCE_METHOD
    return score


def _sync_structured_fields(document_type, invoice_fields, extracted_fields):
    if "vendor_name" in invoice_fields and "company_name" not in invoice_fields:
        invoice_fields["company_name"] = invoice_fields["vendor_name"]
    elif "company_name" in invoice_fields and "vendor_name" not in invoice_fields:
        invoice_fields["vendor_name"] = invoice_fields["company_name"]

    mapping = {
        "company_name": "vendor_name",
        "vendor_name": "vendor_name",
        "customer_name": "customer_name",
        "invoice_number": "invoice_number",
        "invoice_date": "invoice_date",
        "due_date": "due_date",
        "gst_number": "gst_number",
        "subtotal": "subtotal",
        "tax_amount": "tax_amount",
        "discount": "discount",
        "total_amount": "total_amount",
        "currency": "currency",
    }

    for key, structured_key in mapping.items():
        if key not in invoice_fields:
            continue
        value = invoice_fields.get(key)
        extracted_fields[structured_key] = (
            None if not value_present(value) or value == NOT_FOUND else value
        )


def _normalize(value):
    if not value_present(value):
        return ""
    text = str(value).strip().upper()
    text = text.replace(",", "")
    text = re.sub(r"\s+", " ", text)
    return text


def _flatten_prediction(document):
    predicted = {}
    extracted = document["extracted_fields"] or {}
    for key, value in extracted.items():
        if key == "fields" and isinstance(value, list):
            for pair in value:
                if isinstance(pair, dict) and pair.get("label"):
                    predicted[str(pair["label"])] = pair.get("value")
        else:
            predicted[key] = value

    aliases = {
        "vendor_name": "company_name",
        "merchant_name": "company_name",
        "receipt_number": "invoice_number",
        "date": "invoice_date",
    }
    for source_key, alias in aliases.items():
        if source_key in predicted and alias not in predicted:
            predicted[alias] = predicted[source_key]

    for key, value in (document["invoice_fields"] or {}).items():
        predicted.setdefault(key, value)
    return predicted


def _evaluate():
    documents = labeled_documents()
    compared = 0
    exact_matches = 0
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    per_document = []

    for document in documents:
        ground_truth = document["ground_truth"]
        fields = ground_truth.get("fields", ground_truth)
        if not isinstance(fields, dict):
            continue

        predicted = _flatten_prediction(document)
        document_compared = 0
        document_matches = 0

        for key, expected in fields.items():
            if not value_present(expected):
                continue
            document_compared += 1
            actual = predicted.get(key)
            if _normalize(actual) == _normalize(expected):
                exact_matches += 1
                true_positives += 1
                document_matches += 1
            elif value_present(actual):
                false_positives += 1
                false_negatives += 1
            else:
                false_negatives += 1

        compared += document_compared
        if document_compared:
            per_document.append(
                {
                    "id": document["id"],
                    "filename": document["filename"],
                    "compared_fields": document_compared,
                    "exact_matches": document_matches,
                }
            )

    if compared == 0:
        return {
            "labeled_documents": len(documents),
            "metrics_available": False,
            "message": (
                "Evaluation cannot be calculated because no labeled "
                "ground-truth field values are available."
            ),
            "compared_fields": 0,
            "exact_matches": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "documents": per_document,
        }

    accuracy = round(exact_matches / compared, 4)
    precision = (
        round(true_positives / (true_positives + false_positives), 4)
        if true_positives + false_positives
        else None
    )
    recall = (
        round(true_positives / (true_positives + false_negatives), 4)
        if true_positives + false_negatives
        else None
    )
    if precision is None or recall is None or precision + recall == 0:
        f1 = 0.0 if precision == 0 and recall == 0 else None
    else:
        f1 = round(2 * precision * recall / (precision + recall), 4)

    return {
        "labeled_documents": len(per_document),
        "metrics_available": True,
        "message": "Metrics are exact-match scores against saved ground truth.",
        "compared_fields": compared,
        "exact_matches": exact_matches,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "documents": per_document,
    }


# ── Core Endpoints ────────────────────────────────────────────────────

@app.get("/")
def home():
    return {
        "message": "Document Processing API is running",
        "version": "2.0.0",
        "pipeline": {
            "digital_pdf": "PyMuPDF",
            "image_preprocessing": "OpenCV",
            "scanned_ocr": "EasyOCR",
            "classification": "Keyword-based (Invoice, Form, Unknown)",
            "extraction": "Regular expressions & predefined rules",
            "validation": "Rule-based financial & field validation",
        },
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "intelligent-document-processing-api",
        "version": "2.0.0",
    }


def ingest_document(filename: str, contents: bytes) -> dict:
    """Ingest, process, and persist an uploaded document (core logic for /upload)."""
    original_name = _safe_filename(filename)
    extension = Path(original_name).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Unsupported file type",
                "filename": original_name,
            },
        )

    if not contents:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Uploaded file is empty",
                "filename": original_name,
            },
        )
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "message": f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
                "filename": original_name,
            },
        )

    document_id = uuid.uuid4().hex
    stored_filename = f"{document_id}_{original_name}"
    file_path = UPLOAD_DIR / stored_filename
    file_path.write_bytes(contents)

    processed = process_file(str(file_path), extension)
    validation_results = validate_document(
        fields=processed.get("invoice_fields"),
        document_type=processed.get("document_type", "Unknown"),
        extracted_fields=processed.get("extracted_fields"),
        line_items=processed.get("line_items"),
    )
    record = {
        "id": document_id,
        "filename": original_name,
        "stored_filename": stored_filename,
        "file_path": str(file_path),
        "content_type": CONTENT_TYPES.get(extension),
        "uploaded_at": _now(),
        "verified": False,
        "verified_at": None,
        "ground_truth": None,
        "extraction_method": "rule_based",
        "validation_results": validation_results,
        **processed,
    }
    insert_document(record)

    document, _ = get_document(document_id)
    return _upload_response(document)


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    contents = await file.read()
    return ingest_document(file.filename or "document", contents)


@app.get("/documents")
def get_documents(
    q: str | None = Query(default=None),
    document_type: str | None = Query(default=None),
    verified: bool | None = Query(default=None),
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    if hasattr(status, "default"):
        status = status.default
    if hasattr(q, "default"):
        q = q.default
    if hasattr(document_type, "default"):
        document_type = document_type.default
    if hasattr(verified, "default"):
        verified = verified.default
    if hasattr(limit, "default"):
        limit = limit.default
    if hasattr(offset, "default"):
        offset = offset.default

    if status and status not in {"processed", "failed"}:
        raise HTTPException(
            status_code=400,
            detail="status must be 'processed' or 'failed'",
        )

    result = list_documents(
        query=q,
        document_type=document_type,
        verified=verified,
        status=status,
        limit=limit,
        offset=offset,
    )
    result["documents"] = [
        _public_document(document, include_text=False)
        for document in result["documents"]
    ]
    return result


@app.get("/documents/{document_id}")
def get_document_by_id(document_id: str):
    document, _ = _require_document(document_id)
    return _public_document(document, include_text=True)


@app.patch("/documents/{document_id}")
def update_document_fields(document_id: str, update: FieldUpdate):
    if update.invoice_fields is None and update.extracted_fields is None:
        raise HTTPException(
            status_code=400,
            detail="Provide invoice_fields or extracted_fields",
        )

    document, _ = _require_document(document_id)
    invoice_fields = dict(document["invoice_fields"] or empty_invoice_fields())
    extracted_fields = dict(document["extracted_fields"] or {})

    # Audit logging for human corrections
    now_ts = _now()
    if update.invoice_fields:
        for field_name, new_val in update.invoice_fields.items():
            old_val = invoice_fields.get(field_name)
            if str(old_val) != str(new_val):
                insert_audit_entry(
                    document_id=document_id,
                    field_name=field_name,
                    old_value=str(old_val) if old_val is not None else None,
                    new_value=str(new_val) if new_val is not None else None,
                    confidence=invoice_fields.get("confidence_score"),
                    action="edit",
                    timestamp=now_ts,
                )
        invoice_fields.update(update.invoice_fields)
        _sync_structured_fields(
            document["document_type"],
            invoice_fields,
            extracted_fields,
        )

    if update.extracted_fields:
        for field_name, new_val in update.extracted_fields.items():
            old_val = extracted_fields.get(field_name)
            if str(old_val) != str(new_val):
                insert_audit_entry(
                    document_id=document_id,
                    field_name=f"structured.{field_name}",
                    old_value=str(old_val) if old_val is not None else None,
                    new_value=str(new_val) if new_val is not None else None,
                    confidence=None,
                    action="edit",
                    timestamp=now_ts,
                )
        extracted_fields.update(update.extracted_fields)

    score = _recalculate(
        document["document_type"],
        invoice_fields,
        extracted_fields,
    )
    validation_results = validate_document(
        fields=invoice_fields,
        document_type=document["document_type"],
        extracted_fields=extracted_fields,
        line_items=document.get("line_items"),
    )
    update_fields(
        document_id,
        invoice_fields,
        extracted_fields,
        score,
        validation_results=validation_results,
    )
    updated, _ = get_document(document_id)
    return _public_document(updated, include_text=True)


@app.post("/documents/{document_id}/verify")
def verify_document(
    document_id: str,
    request: VerifyRequest | None = Body(default=None),
):
    document, _ = _require_document(document_id)
    verified = True if request is None else request.verified
    now_ts = _now()
    set_verified(document_id, verified, now_ts if verified else None)

    insert_audit_entry(
        document_id=document_id,
        field_name="__all__",
        old_value="unverified" if not document["verified"] else "verified",
        new_value="verified" if verified else "unverified",
        confidence=document.get("confidence_score"),
        action="approve" if verified else "reject",
        timestamp=now_ts,
    )

    updated, _ = get_document(document_id)
    return _public_document(updated, include_text=True)


@app.put("/documents/{document_id}/ground-truth")
def save_ground_truth(document_id: str, request: GroundTruthRequest):
    _require_document(document_id)
    if not request.fields:
        raise HTTPException(
            status_code=400,
            detail="Ground truth must include at least one field",
        )
    set_ground_truth(document_id, {"fields": request.fields})
    document, _ = get_document(document_id)
    return _public_document(document, include_text=False)


@app.get("/documents/{document_id}/file")
def download_document(document_id: str):
    document, file_path = _require_document(document_id)
    path = Path(file_path)
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Original file is no longer available",
        )
    return FileResponse(
        path,
        media_type=document["content_type"] or "application/octet-stream",
        content_disposition_type="inline",
        filename=document["filename"],
    )


@app.delete("/documents/{document_id}")
def remove_document(document_id: str):
    file_path = delete_document(document_id)
    if file_path is None:
        raise HTTPException(status_code=404, detail="Document not found")

    path = Path(file_path)
    if path.is_file():
        path.unlink()

    return {
        "message": "Document deleted",
        "id": document_id,
    }


@app.get("/stats")
def get_stats():
    return dashboard_stats()


@app.get("/evaluation")
def get_evaluation():
    return _evaluate()


# ── Audit Trail Endpoint ──────────────────────────────────────────────

@app.get("/documents/{document_id}/audit-log")
def get_document_audit_log(document_id: str):
    """Retrieve the human-in-the-loop audit history for a document."""
    _require_document(document_id)
    return get_audit_log(document_id)
