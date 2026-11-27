"""Document ingestion, OpenCV preprocessing, EasyOCR recognition, and rule-based extraction.

Technology alignment:
- Digital PDF text extraction: PyMuPDF (skipped OCR when embedded text exists)
- Image preprocessing: OpenCV (grayscale, upscaling, denoising, CLAHE contrast enhancement)
- Scanned PDF & image OCR: EasyOCR with reading-order line reconstruction
- Classification: Keyword-based classification (Invoice, Form, Unknown)
- Extraction: Regular expressions and predefined rules (including line items)
"""

import logging
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
from PIL import Image

from app.config import EASYOCR_GPU, EASYOCR_LANGUAGES, EASYOCR_MODEL_DIR

logger = logging.getLogger(__name__)

NOT_FOUND = "Not found"
MAX_PDF_PAGES = 10
CONFIDENCE_METHOD = "heuristic_field_coverage"

INVOICE_FIELD_KEYS = [
    "vendor_name",
    "invoice_number",
    "invoice_date",
    "due_date",
    "customer_name",
    "subtotal",
    "tax_amount",
    "discount",
    "total_amount",
    "currency",
]

_easyocr_reader = None


def get_easyocr_reader():
    """Lazy-load a singleton EasyOCR reader."""
    global _easyocr_reader
    if _easyocr_reader is None:
        import easyocr

        kwargs: dict[str, Any] = {
            "gpu": EASYOCR_GPU,
            "verbose": False,
        }
        if EASYOCR_MODEL_DIR:
            kwargs["model_storage_directory"] = EASYOCR_MODEL_DIR
        _easyocr_reader = easyocr.Reader(EASYOCR_LANGUAGES, **kwargs)
    return _easyocr_reader


def empty_invoice_fields():
    fields = {key: NOT_FOUND for key in INVOICE_FIELD_KEYS}
    fields["company_name"] = NOT_FOUND
    fields["gst_number"] = NOT_FOUND
    fields["customer_gstin"] = NOT_FOUND
    fields["confidence_score"] = 0.0
    fields["confidence_method"] = CONFIDENCE_METHOD
    return fields


def coverage_score(values):
    if not values:
        return 0.0
    found = sum(1 for value in values if value_present(value))
    return round((found / len(values)) * 100, 2)


def value_present(value):
    if value is None:
        return False
    if isinstance(value, str) and value.strip().lower() in {
        "",
        "not found",
        "none",
        "null",
        "n/a",
    }:
        return False
    return True


def _display(value):
    return value if value_present(value) else NOT_FOUND


def _null_if_missing(value):
    return value if value_present(value) else None


def _to_cv2_bgr(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image, (str, Path)):
        loaded = cv2.imread(str(image))
        if loaded is not None:
            return loaded
        with Image.open(str(image)) as pil_img:
            return _to_cv2_bgr(pil_img)
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        return image
    rgb = image.convert("RGB")
    arr = np.array(rgb)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def preprocess_image(image: Image.Image | np.ndarray | str | Path) -> np.ndarray:
    """Preprocess image with OpenCV (grayscale, upscale, denoise, CLAHE contrast) for EasyOCR."""
    bgr = _to_cv2_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape[:2]
    if width < 1200:
        scale = 2 if width < 800 else 1.5
        gray = cv2.resize(
            gray,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    # Light denoising while preserving character strokes
    denoised = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)

    # Local contrast enhancement (CLAHE) for faded scans and receipts
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return enhanced


def _reconstruct_lines_from_easyocr(detections: list) -> str:
    """Group EasyOCR bounding-box detections into ordered horizontal text lines."""
    if not detections:
        return ""

    items = []
    for det in detections:
        if not isinstance(det, (list, tuple)) or len(det) < 2:
            continue
        box, text = det[0], str(det[1]).strip()
        if not text:
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        y_center = (y_min + y_max) / 2.0
        height = max(y_max - y_min, 1.0)
        items.append((y_center, x_min, x_max, height, text))

    if not items:
        return ""

    items.sort(key=lambda it: (it[0], it[1]))
    lines: list[list[tuple[float, float, float, float, str]]] = []

    for item in items:
        y_center, _, _, height, _ = item
        placed = False
        for line in lines:
            ref_y = sum(x[0] for x in line) / len(line)
            ref_h = sum(x[3] for x in line) / len(line)
            if abs(y_center - ref_y) <= max(height, ref_h) * 0.55:
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])

    output_lines = []
    for line in lines:
        line.sort(key=lambda x: x[1])
        output_lines.append(" ".join(x[4] for x in line))

    return "\n".join(output_lines)


def ocr_image(image: Image.Image | np.ndarray) -> tuple[str, str | None]:
    """Preprocess with OpenCV and recognize text using EasyOCR."""
    prepared = preprocess_image(image)
    try:
        reader = get_easyocr_reader()
        detections = reader.readtext(prepared, detail=1, paragraph=False)
        text = _reconstruct_lines_from_easyocr(detections)
        return text, None
    except Exception as exc:
        logger.warning("EasyOCR failed: %s", exc)
        return "", str(exc)


def _page_image(page) -> Image.Image:
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
    return Image.frombytes(
        "RGB",
        [pixmap.width, pixmap.height],
        pixmap.samples,
    )


def extract_pdf(file_path: str) -> dict[str, Any]:
    """Extract text from PDF: PyMuPDF for digital pages, OpenCV + EasyOCR for scanned pages."""
    document = pymupdf.open(file_path)
    try:
        page_count = document.page_count
        if page_count == 0:
            return {
                "text": "",
                "page_count": 0,
                "pages_processed": 0,
                "text_source": "none",
                "error": "PDF does not contain any pages",
            }

        pages_processed = min(page_count, MAX_PDF_PAGES)
        parts: list[str] = []
        sources: set[str] = set()
        errors: list[str] = []

        for index in range(pages_processed):
            page = document.load_page(index)
            embedded = page.get_text("text") or ""
            # Digital PDF check: skip OCR if embedded text is already extractable
            if len(embedded.strip()) >= 40:
                parts.append(embedded)
                sources.add("pymupdf")
                continue

            try:
                text, error = ocr_image(_page_image(page))
            except Exception as exc:
                text, error = "", str(exc)

            if error:
                errors.append(f"Page {index + 1}: {error}")
            if text.strip():
                parts.append(text)
                sources.add("easyocr")

        if not sources:
            text_source = "none"
        elif sources == {"pymupdf"}:
            text_source = "pymupdf"
        elif sources == {"easyocr"}:
            text_source = "easyocr"
        else:
            text_source = "pymupdf+easyocr"

        notes = list(errors)
        if page_count > pages_processed:
            notes.append(
                f"Processed the first {pages_processed} of {page_count} pages"
            )

        return {
            "text": "\n\n".join(parts),
            "page_count": page_count,
            "pages_processed": pages_processed,
            "text_source": text_source,
            "error": "; ".join(notes) or None,
        }
    finally:
        document.close()


def extract_image(file_path: str) -> dict[str, Any]:
    """Load an image file, preprocess with OpenCV, and run EasyOCR."""
    with Image.open(file_path) as image:
        image.load()
        text, error = ocr_image(image.copy())
    return {
        "text": text,
        "page_count": 1,
        "pages_processed": 1,
        "text_source": "easyocr" if text.strip() else "none",
        "error": error,
    }


def detect_document_type(text: str) -> str:
    """Classify document into Invoice, Form, or Unknown using predefined keywords."""
    upper_text = (text or "").upper()

    invoice_keywords = [
        "TAX INVOICE",
        "INVOICE",
        "INVOICE NO",
        "INVOICE NUMBER",
        "BILL TO",
        "DUE DATE",
        "SUBTOTAL",
        "SUB TOTAL",
        "GRAND TOTAL",
        "GSTIN",
        "GST",
        "UNIT PRICE",
        "AMOUNT DUE",
        "BALANCE DUE",
    ]
    form_keywords = [
        "APPLICATION FORM",
        "REGISTRATION FORM",
        "FORM",
        "APPLICATION",
        "DECLARATION",
        "REGISTRATION",
        "APPLICANT",
        "DATE OF BIRTH",
        "SIGNATURE",
        "FULL NAME",
        "DEPARTMENT",
        "ENROLLMENT",
    ]

    invoice_score = sum(1 for kw in invoice_keywords if kw in upper_text)
    form_score = sum(1 for kw in form_keywords if kw in upper_text)

    if "TAX INVOICE" in upper_text or (
        "INVOICE" in upper_text and invoice_score >= form_score
    ):
        return "Invoice"

    if invoice_score >= 2 and invoice_score > form_score:
        return "Invoice"

    if form_score >= 2 or (
        any(k in upper_text for k in ("APPLICATION FORM", "REGISTRATION FORM"))
        and form_score >= invoice_score
    ):
        return "Form"

    if invoice_score >= 2:
        return "Invoice"

    return "Unknown"


def _search_amount(upper_text: str, labels: list[str]) -> str | None:
    amount = r"(?:RS\.?|INR|USD|EUR|GBP|₹|\$|€|£)?\s*([\d,]+(?:\.\d{1,2})?)"
    for label in labels:
        match = re.search(
            rf"{label}\s*[:.\-]?\s*{amount}",
            upper_text,
        )
        if match:
            return match.group(1)
    return None


def _search_date_by_labels(text: str, labels: list[str], fallback_any: bool = False) -> str | None:
    date_pat = (
        r"(\d{1,2}[-/\s](?:[A-Za-z]{3,9}|\d{1,2})[-/\s]\d{2,4}"
        r"|\d{4}[-/]\d{1,2}[-/]\d{1,2}"
        r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})"
    )
    for label in labels:
        labeled = re.search(
            rf"(?:{label})\s*[:.\-]?\s*\n?\s*{date_pat}",
            text,
            re.IGNORECASE,
        )
        if labeled:
            return re.sub(r"\s+", " ", labeled.group(1)).strip()

    if not fallback_any:
        return None

    for m in re.finditer(
        r"\b(\d{1,2}[-/](?:[A-Za-z]{3}|\d{1,2})[-/]\d{4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b",
        text,
    ):
        cand = m.group(1).strip()
        parts = re.split(r"[-/]", cand)
        if len(parts) == 3:
            try:
                if len(parts[0]) == 4:
                    if 1990 <= int(parts[0]) <= 2040 and 1 <= int(parts[1]) <= 12:
                        return cand
                else:
                    if int(parts[0]) <= 31 and 1990 <= int(parts[2]) <= 2040:
                        return cand
            except ValueError:
                return cand
    return None


def _party_name(text: str) -> str | None:
    skip = re.compile(
        r"^(?:TAX\s+)?INVOICE\b|^(?:CASH\s+)?RECEIPT\b|^CASH\s+MEMO\b|"
        r"^ORIGINAL\b|^DUPLICATE\b|^PAGE\b|^GSTIN\b|^GST\s*NO\b|^GST:\b|"
        r"^EMAIL\b|^CELL\b|^PHONE\b|^TEL\b|^D\.NO\b|^PLOT\b|^ADDRESS\b|"
        r"^20B\b|^21B\b|^WLF\b|^PAN\s*NO\b|^STATE\s*CODE\b|^STATE\s*NAME\b|"
        r"^\(|^DISTRIBUTOR\b|^MANUFACTURER\b|^DEALERS?\b|^BILL\s*TO\b|^CUSTOMER\b",
        re.IGNORECASE,
    )
    lines = text.splitlines()

    # Check explicit vendor label first
    m_vendor = re.search(
        r"\b(?:Vendor|Supplier|Seller|Company|From)\s*(?:Name)?\s*[:.\-]\s*([A-Za-z0-9\s&.,'()-]+)",
        text,
        re.IGNORECASE,
    )
    if m_vendor:
        cand = m_vendor.group(1).splitlines()[0].strip(" :.-#")
        if len(cand) >= 3 and not skip.match(cand):
            return cand

    for line in lines[:15]:
        clean = re.sub(r"\s+", " ", line).strip()
        if len(clean) < 3 or skip.match(clean) or clean.startswith("(") or clean.endswith(")"):
            continue
        if re.fullmatch(r"[\d\W_]+", clean):
            continue
        cleaned_vendor = re.sub(r"^(?:FOR|M/S\.?|MESSRS)\s+", "", clean, flags=re.IGNORECASE).strip()
        if any(c.isalpha() for c in cleaned_vendor) and len(cleaned_vendor) >= 3:
            return cleaned_vendor

    for line in lines:
        m_for = re.match(r"^\s*FOR\s+([A-Za-z0-9\s&.,'()-]+)$", line, re.IGNORECASE)
        if m_for:
            name = m_for.group(1).strip(" :.-#")
            if len(name) >= 3 and not any(k in name.upper() for k in ["SIGNATURE", "AUTHORISED", "CUSTOMER", "RECEIVER"]):
                return name
    return None


def _customer_name(text: str) -> str | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    strict_addr_indicators = [
        "ADDRESS", "GSTIN", "DATE", "INVOICE", "20B", "21B", "SIGNATURE", "SIGN", "SEAL", "RECEIVER",
        "GROUND", "FLOOR", "D.NO", "H.NO", "PLOT", "FLAT", "APARTMENT", "RESIDENCY", "NEAR", "OPP", "BEHIND", "BESIDE",
    ]
    locality_indicators = [
        "ROAD", "STREET", "NAGAR", "COLONY", "TEMPLE", "MARG", "LANE", "CROSS", "ENCLAVE",
        "AVENUE", "LAYOUT", "SECTOR", "VILLAGE", "DISTRICT",
    ]
    comp_suffix_pattern = re.compile(
        r"\b(?:HEALTH\s*CARE|HEALTHCARE|PHARMA(?:CY|CEUTICALS?)?|MEDICALS?|CLINIC|HOSPITAL|SURGICALS?|"
        r"LABS?|DIAGNOSTICS?|ENTERPRISES?|LTD|PVT|LIMITED|CORP|INC|INDUSTRIES|AGENC(?:Y|IES)|SOLUTIONS|"
        r"SYSTEMS|SERVICES|COMPANY|CO\b|LLP|PLC|GMBH|BROTHERS?|PARTNERS?|STORE|STORES|TECHNOLOGIES)\b",
        re.IGNORECASE,
    )

    def _is_invalid_candidate(cand_str: str) -> bool:
        if len(cand_str) < 3 or re.match(r"^\d+[-/]\d+", cand_str):
            return True
        c_up = cand_str.upper()
        if any(k in c_up for k in ["CELL", "PHONE", "EMAIL", "DISTRIBUTOR", "PRODUCTS", "GSTIN", "20B", "21B", "SIGN"]):
            return True
        if any(k in c_up for k in strict_addr_indicators):
            return True
        if not comp_suffix_pattern.search(cand_str) and any(k in c_up for k in locality_indicators):
            return True
        return False

    m_cust = re.search(
        r"\b(?:Client\s*Name|Bill\s*To|Billed\s*To|Customer(?!\s*['’]s?\s*Sign)|Buyer|Messrs|M/s)\b\s*[:.\-]?\s*([A-Za-z0-9\s&.,'()-]+)",
        text,
        re.IGNORECASE,
    )
    if m_cust:
        cand = m_cust.group(1).splitlines()[0].strip(" :.-#")
        cand_clean = re.sub(r"^(?:Name\s*[:.\-]?\s*|Mr\.?|Ms\.?|Mrs\.?|M/s\.?)\s*", "", cand, flags=re.IGNORECASE).strip()
        if not _is_invalid_candidate(cand_clean):
            return cand_clean

    for idx, line in enumerate(lines):
        if line.lower() in ("to", "to:") and idx + 1 < len(lines):
            cand = lines[idx + 1].strip(" :.-#")
            cand_clean = re.sub(r"^(?:Mr\.?|Ms\.?|Mrs\.?|M/s\.?)\s+", "", cand, flags=re.IGNORECASE).strip()
            if not _is_invalid_candidate(cand_clean):
                return cand_clean

    return None


def _gst_numbers(text: str) -> tuple[str | None, str | None]:
    upper_text = text.upper()
    vendor_gst = None
    customer_gst = None

    split_m = re.search(r"\b(?:Client\s*Name|Bill\s*To|Billed\s*To|Buyer|Customer|Consignee|To\b)\b", text, re.IGNORECASE)
    if split_m:
        vendor_block = text[:split_m.start()]
        customer_block = text[split_m.start():]
    else:
        vendor_block = text
        customer_block = ""

    m_v = re.search(r"\b(?:GSTIN|GST\s*NO|GSTIN\s*NO|GST)\s*[:.\-]?\s*([0-9A-Z]{10,15})\b", vendor_block, re.IGNORECASE)
    if m_v:
        vendor_gst = m_v.group(1).strip()
    else:
        v_gstins = re.findall(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1})\b", vendor_block.upper())
        if v_gstins:
            vendor_gst = v_gstins[0]

    if customer_block:
        m_c = re.search(r"\b(?:GSTIN|GST\s*NO|GSTIN\s*NO|GST)\s*[:.\-]?\s*([0-9A-Z]{10,15})\b", customer_block, re.IGNORECASE)
        if m_c:
            customer_gst = m_c.group(1).strip()
        else:
            c_gstins = re.findall(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1})\b", customer_block.upper())
            if c_gstins:
                customer_gst = c_gstins[0]

    all_gstins = re.findall(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1})\b", upper_text)
    if not vendor_gst and all_gstins:
        vendor_gst = all_gstins[0]
    if not customer_gst:
        if len(all_gstins) > 1:
            customer_gst = all_gstins[1]
        elif all_gstins and vendor_gst and all_gstins[0] != vendor_gst:
            customer_gst = all_gstins[0]

    return vendor_gst, customer_gst


def _reference_number(upper_text: str, labels: list[str]) -> str | None:
    bad_pat = re.compile(
        r"\b(?:AP/\d{2}/\d{2}/\d{4}-\d+|WLF\d{2}[A-Z]\d+|20B|21B|D\.?\s*NO|DOOR\s*NO|H\.?\s*NO|PLOT\s*NO)\b",
        re.IGNORECASE,
    )
    for label in labels:
        match = re.search(
            rf"{label}\s*[:.#]?\s*([A-Z0-9][A-Z0-9/-]{{1,30}})",
            upper_text,
        )
        if match:
            cand = match.group(1).strip()
            if not bad_pat.search(cand) and not re.match(r"^[A-Z]{5}\d{4}[A-Z]$", cand):
                if not re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$", cand):
                    return cand

        match_nl = re.search(
            rf"{label}\s*[:.#]?\s*\n\s*([A-Z0-9][A-Z0-9/-]{{1,30}})",
            upper_text,
        )
        if match_nl:
            cand = match_nl.group(1).strip()
            if not bad_pat.search(cand) and not re.match(r"^[A-Z]{5}\d{4}[A-Z]$", cand):
                if not re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$", cand):
                    return cand
    return None


def _currency(text: str) -> str | None:
    upper_text = text.upper()
    if "₹" in text or re.search(r"\bINR\b|\bRS\.?\b", upper_text):
        return "INR"
    if "$" in text or re.search(r"\bUSD\b", upper_text):
        return "USD"
    if "€" in text or re.search(r"\bEUR\b", upper_text):
        return "EUR"
    if "£" in text or re.search(r"\bGBP\b", upper_text):
        return "GBP"
    return None


def _parse_num_str(raw: str | None) -> float | None:
    if not raw:
        return None
    cleaned = re.sub(r"[$€£₹,\s]", "", str(raw)).strip()
    try:
        return round(float(cleaned), 2)
    except ValueError:
        return None


def extract_line_items(text: str) -> list[dict[str, Any]]:
    """Extract structured invoice line items using regex and line-table rules.

    Supports both single-line rows (e.g. 'Office Paper A4  10  450.00  4,500.00')
    and multi-line PDF text extraction where each cell lands on a consecutive line.
    """
    if not text or not text.strip():
        return []

    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    items: list[dict[str, Any]] = []

    stop_pat = re.compile(
        r"^(?:SUB\s*TOTAL|TAXABLE\s*VALUE|CGST|SGST|IGST|TOTAL\s*TAX|DISCOUNT|GRAND\s*TOTAL|NET\s*AMOUNT|TOTAL\s*AMOUNT|AMOUNT\s*PAYABLE|PAYMENT\s*TERMS|NOTES?)\b",
        re.IGNORECASE,
    )
    header_pat = re.compile(
        r"\b(?:DESCRIPTION|ITEM|PRODUCT|PARTICULARS)\b.*\b(?:QTY|QUANTITY|UNIT\s*PRICE|RATE|PRICE|TOTAL|AMOUNT)\b",
        re.IGNORECASE,
    )

    # Pass 1: Single-line row matching: "<desc> <qty> <unit_price> <item_total>"
    row_regex = re.compile(
        r"^(?:(?:\d{1,2})[.)\s]+)?([A-Za-z][A-Za-z0-9\s,&./()\-]{2,80}?)\s+"
        r"(\d+(?:\.\d+)?)\s*(?:pcs|pc|units?|nos?|ea|boxes|kg)?\s+"
        r"(?:[$€£₹]|INR|USD|RS\.?)?\s*(\d[\d,]*(?:\.\d{1,2})?)\s+"
        r"(?:[$€£₹]|INR|USD|RS\.?)?\s*(\d[\d,]*(?:\.\d{1,2})?)$",
        re.IGNORECASE,
    )

    in_table = False
    for ln in lines:
        if header_pat.search(ln):
            in_table = True
            continue
        if in_table and stop_pat.match(ln):
            in_table = False
            continue
        if stop_pat.match(ln):
            continue

        m = row_regex.match(ln)
        if m:
            desc = m.group(1).strip(" -|")
            qty = _parse_num_str(m.group(2))
            unit_price = _parse_num_str(m.group(3))
            item_total = _parse_num_str(m.group(4))
            if desc and qty is not None and unit_price is not None and item_total is not None:
                calc = round(qty * unit_price, 2)
                diff = abs(calc - item_total)
                is_valid = diff <= max(0.05, round(item_total * 0.01, 2))
                items.append(
                    {
                        "row_index": len(items) + 1,
                        "page": 1,
                        "description": desc,
                        "quantity": qty,
                        "unit_price": unit_price,
                        "item_total": item_total,
                        "calculated_total": calc,
                        "is_valid": is_valid,
                        "suspicious": not is_valid,
                        "validation_error": (
                            None
                            if is_valid
                            else f"Quantity ({qty}) × Unit Price ({unit_price:.2f}) = {calc:.2f}, differs from line total ({item_total:.2f})"
                        ),
                    }
                )

    if items:
        return items

    # Pass 2: Multi-line PyMuPDF layout where Description / Qty / Unit Price / Total appear on consecutive lines
    num_only = re.compile(r"^(?:[$€£₹]|INR|USD|RS\.?)?\s*(\d[\d,]*(?:\.\d{1,2})?)$", re.IGNORECASE)
    header_tokens = {"DESCRIPTION", "ITEM", "ITEMS", "QTY", "QUANTITY", "UNIT PRICE", "PRICE", "RATE", "AMOUNT", "TOTAL", "LINE TOTAL"}

    start_idx = 0
    for idx, ln in enumerate(lines):
        if ln.upper() in header_tokens or header_pat.search(ln):
            start_idx = idx + 1

    idx = start_idx
    while idx + 3 < len(lines):
        ln = lines[idx]
        if stop_pat.match(ln):
            break
        if ln.upper() in header_tokens:
            idx += 1
            continue

        if any(c.isalpha() for c in ln) and not num_only.match(ln):
            m_q = num_only.match(lines[idx + 1])
            m_p = num_only.match(lines[idx + 2])
            m_t = num_only.match(lines[idx + 3])
            if m_q and m_p and m_t:
                qty = _parse_num_str(m_q.group(1))
                unit_price = _parse_num_str(m_p.group(1))
                item_total = _parse_num_str(m_t.group(1))
                if qty is not None and unit_price is not None and item_total is not None:
                    calc = round(qty * unit_price, 2)
                    diff = abs(calc - item_total)
                    is_valid = diff <= max(0.05, round(item_total * 0.01, 2))
                    items.append(
                        {
                            "row_index": len(items) + 1,
                            "page": 1,
                            "description": ln,
                            "quantity": qty,
                            "unit_price": unit_price,
                            "item_total": item_total,
                            "calculated_total": calc,
                            "is_valid": is_valid,
                            "suspicious": not is_valid,
                            "validation_error": (
                                None
                                if is_valid
                                else f"Quantity ({qty}) × Unit Price ({unit_price:.2f}) = {calc:.2f}, differs from line total ({item_total:.2f})"
                            ),
                        }
                    )
                    idx += 4
                    continue
        idx += 1

    return items


def extract_invoice_fields(text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    upper_text = text.upper()
    vendor = _party_name(text)
    customer = _customer_name(text)
    invoice_number = _reference_number(
        upper_text,
        [
            r"INVOICE\s*(?:NO|NUMBER|#)",
            r"INV\s*(?:NO|NUMBER|#)",
            r"BILL\s*(?:NO|NUMBER|#)",
        ],
    )
    invoice_date = _search_date_by_labels(
        text,
        [r"INVOICE\s*DATE", r"BILL\s*DATE", r"DATE\s*OF\s*ISSUE", r"DATED", r"(?<!DUE\s)DATE"],
        fallback_any=True,
    )
    due_date = _search_date_by_labels(
        text,
        [r"DUE\s*DATE", r"PAYMENT\s*DUE", r"DUE\s*ON"],
        fallback_any=False,
    )
    vendor_gst, customer_gst = _gst_numbers(text)

    subtotal = _search_amount(
        upper_text,
        [
            r"SUB\s*TOTAL",
            r"SUBTOTAL",
            r"TAXABLE\s*VALUE",
            r"TAXABLE\s*AMOUNT",
            r"TAXABLE\s*AMT",
            r"GROSS\s*AMOUNT",
            r"TOTAL\s*VALUE",
        ],
    )

    discount = _search_amount(
        upper_text,
        [
            r"LESS\s*DISCOUNT",
            r"TOTAL\s*DISCOUNT",
            r"DISCOUNT\s*AMOUNT",
            r"\bDISCOUNT\b",
            r"\bREBATE\b",
        ],
    )

    cgst_amount = None
    sgst_amount = None
    igst_amount = None

    m_cgst = re.search(r"\bCGST\b[^\n\d]{0,40}?([0-9,]+\.[0-9]{2})", text, re.IGNORECASE)
    if m_cgst:
        cgst_amount = m_cgst.group(1).replace(",", "")
    m_sgst = re.search(r"\bSGST\b[^\n\d]{0,40}?([0-9,]+\.[0-9]{2})", text, re.IGNORECASE)
    if m_sgst:
        sgst_amount = m_sgst.group(1).replace(",", "")
    m_igst = re.search(r"\bIGST\b[^\n\d]{0,40}?([0-9,]+\.[0-9]{2})", text, re.IGNORECASE)
    if m_igst:
        igst_amount = m_igst.group(1).replace(",", "")

    cgst_rate = None
    sgst_rate = None
    igst_rate = None
    m_cgst_r = re.search(r"\bCGST\b[^\n\d]*?(\d+(?:\.\d+)?)\s*%", text, re.IGNORECASE)
    if m_cgst_r:
        cgst_rate = f"{m_cgst_r.group(1)}%"
    m_sgst_r = re.search(r"\bSGST\b[^\n\d]*?(\d+(?:\.\d+)?)\s*%", text, re.IGNORECASE)
    if m_sgst_r:
        sgst_rate = f"{m_sgst_r.group(1)}%"
    m_igst_r = re.search(r"\bIGST\b[^\n\d]*?(\d+(?:\.\d+)?)\s*%", text, re.IGNORECASE)
    if m_igst_r:
        igst_rate = f"{m_igst_r.group(1)}%"

    tax_amount = None
    if cgst_amount and sgst_amount:
        try:
            tax_amount = f"{float(cgst_amount) + float(sgst_amount):.2f}"
        except ValueError:
            pass
    if not tax_amount and igst_amount:
        tax_amount = igst_amount

    if not tax_amount:
        tax_amount = _search_amount(
            upper_text,
            [
                r"TOTAL\s*TAX",
                r"TAX\s*AMOUNT",
                r"GST\s*AMOUNT",
                r"\bGST\b(?:\s*\([^)]+\))?",
                r"\bTAX\b(?:\s*\([^)]+\))?",
                r"\bVAT\b",
            ],
        )

    total_amount = _search_amount(
        upper_text,
        [
            r"GRAND\s*TOTAL",
            r"NET\s*AMOUNT",
            r"TOTAL\s*AMOUNT",
            r"AMOUNT\s*PAYABLE",
            r"AMOUNT\s*DUE",
            r"BALANCE\s*DUE",
            r"NET\s*PAYABLE",
            r"(?<!SUB)(?<!SUB\s)(?<!GRAND\s)\bTOTAL\b",
        ],
    )
    if not total_amount:
        m_net = re.search(
            r"\b(?:NET\s*AMOUNT|TOTAL\s*AMOUNT|GRAND\s*TOTAL|AMOUNT\s*PAYABLE|NET\s*PAYABLE)\b\s*[:.\-]?\s*(?:[^\n\d]*\n)*?[^\n\d]*?([0-9,]+(?:\.[0-9]{2})?)",
            upper_text,
        )
        if m_net:
            total_amount = m_net.group(1).replace(",", "")

    currency = _currency(text)

    structured = {
        "vendor_name": _null_if_missing(vendor),
        "customer_name": _null_if_missing(customer),
        "invoice_number": _null_if_missing(invoice_number),
        "invoice_date": _null_if_missing(invoice_date),
        "due_date": _null_if_missing(due_date),
        "gst_number": _null_if_missing(vendor_gst),
        "customer_gstin": _null_if_missing(customer_gst),
        "subtotal": _null_if_missing(subtotal),
        "tax_amount": _null_if_missing(tax_amount),
        "discount": _null_if_missing(discount),
        "cgst_amount": _null_if_missing(cgst_amount),
        "sgst_amount": _null_if_missing(sgst_amount),
        "igst_amount": _null_if_missing(igst_amount),
        "total_amount": _null_if_missing(total_amount),
        "currency": _null_if_missing(currency),
        "cgst_rate": _null_if_missing(cgst_rate),
        "sgst_rate": _null_if_missing(sgst_rate),
        "igst_rate": _null_if_missing(igst_rate),
    }

    invoice_fields = {
        "vendor_name": _display(vendor),
        "company_name": _display(vendor),
        "customer_name": _display(customer),
        "gst_number": _display(vendor_gst),
        "customer_gstin": _display(customer_gst),
        "invoice_number": _display(invoice_number),
        "invoice_date": _display(invoice_date),
        "due_date": _display(due_date),
        "subtotal": _display(subtotal),
        "tax_amount": _display(tax_amount),
        "discount": _display(discount),
        "cgst_amount": _display(cgst_amount),
        "sgst_amount": _display(sgst_amount),
        "igst_amount": _display(igst_amount),
        "cgst_rate": _display(cgst_rate),
        "sgst_rate": _display(sgst_rate),
        "igst_rate": _display(igst_rate),
        "total_amount": _display(total_amount),
        "currency": _display(currency),
    }
    invoice_fields["confidence_score"] = coverage_score(
        [invoice_fields[key] for key in INVOICE_FIELD_KEYS if key in invoice_fields]
    )
    invoice_fields["confidence_method"] = CONFIDENCE_METHOD
    return invoice_fields, structured


def extract_form_fields(text: str) -> tuple[dict[str, Any], dict[str, Any]]:
    upper_text = text.upper()
    form_type = None
    typed = re.search(
        r"\b([A-Z][A-Z0-9 /-]{0,40}\bFORM|FORM\s*[:#-]?\s*[A-Z0-9-]{1,20})\b",
        upper_text,
    )
    if typed:
        form_type = re.sub(r"\s+", " ", typed.group(1)).strip()

    pairs: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for line in text.splitlines():
        if ":" not in line:
            continue
        label, value = line.split(":", 1)
        label = re.sub(r"\s+", " ", label).strip(" -\t")
        value = re.sub(r"\s+", " ", value).strip()
        if not label or len(label) > 80:
            continue
        norm_label = label.lower()
        if norm_label in seen_labels:
            continue
        seen_labels.add(norm_label)
        pairs.append(
            {
                "label": label,
                "value": value or None,
            }
        )

    # Predefined keyword patterns if colon formatting wasn't preserved
    keyword_patterns = [
        ("Applicant Name", ("applicant name", "full name", "name of applicant"), r"\b(?:Applicant|Full\s*Name|Name\s*of\s*Applicant)\b\s*[:.\-]?\s*([A-Za-z][A-Za-z\s.'-]{2,60})"),
        ("Date of Birth", ("date of birth", "dob", "d.o.b."), r"\b(?:Date\s*of\s*Birth|D\.?O\.?B\.?)\b\s*[:.\-]?\s*(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})"),
        ("Email", ("email", "e-mail", "email address"), r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"),
        ("Phone", ("phone", "mobile", "contact", "tel", "telephone"), r"\b(?:Phone|Mobile|Contact|Tel)\b\s*[:.\-]?\s*(\+?\d[\d\s\-]{7,15}\d)"),
        ("Application Number", ("application number", "application no", "registration number"), r"\b(?:Application|Registration|Reference)\s*(?:No|Number|ID|#)\b\s*[:.\-]?\s*([A-Z0-9/-]{3,30})"),
    ]
    for label, aliases, pattern in keyword_patterns:
        if any(alias in seen_labels for alias in aliases):
            continue
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            val = m.group(1).splitlines()[0].strip()
            if val:
                seen_labels.add(label.lower())
                pairs.append({"label": label, "value": val})

    field_map = {p["label"]: p["value"] for p in pairs}
    structured = {
        "form_type": form_type,
        "fields": pairs,
        **{k: v for k, v in field_map.items() if v is not None},
    }

    invoice_fields = empty_invoice_fields()
    found_values = sum(1 for pair in pairs if value_present(pair["value"]))
    expected = max(len(pairs), 1)
    type_found = 1 if form_type else 0
    invoice_fields["confidence_score"] = round(
        ((found_values + type_found) / (expected + 1)) * 100,
        2,
    )
    if pairs:
        first_val = next((p["value"] for p in pairs if value_present(p["value"])), None)
        if first_val:
            invoice_fields["company_name"] = _display(first_val)
            invoice_fields["vendor_name"] = _display(first_val)
    return invoice_fields, structured


def extract_fields(text: str, document_type: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if document_type == "Invoice":
        return extract_invoice_fields(text)
    if document_type == "Form":
        return extract_form_fields(text)

    invoice_fields, structured = extract_invoice_fields(text)
    invoice_fields["confidence_score"] = coverage_score(
        [
            invoice_fields["vendor_name"],
            invoice_fields["invoice_number"],
            invoice_fields["invoice_date"],
            invoice_fields["total_amount"],
        ]
    )
    return invoice_fields, structured


def process_file(file_path: str, extension: str) -> dict[str, Any]:
    try:
        if extension == ".pdf":
            extracted = extract_pdf(file_path)
        else:
            extracted = extract_image(file_path)
    except Exception as exc:
        invoice_fields = empty_invoice_fields()
        return {
            "document_type": "Unknown",
            "extracted_text": "",
            "invoice_fields": invoice_fields,
            "extracted_fields": {},
            "line_items": [],
            "page_count": None,
            "pages_processed": 0,
            "text_source": "none",
            "processing_status": "failed",
            "processing_error": str(exc),
            "message": "Document stored, but it could not be read",
            "confidence_score": 0.0,
            "confidence_method": CONFIDENCE_METHOD,
        }

    text = extracted["text"] or ""
    if not text.strip():
        invoice_fields = empty_invoice_fields()
        error = extracted["error"] or "No readable text was extracted"
        return {
            "document_type": "Unknown",
            "extracted_text": "",
            "invoice_fields": invoice_fields,
            "extracted_fields": {},
            "line_items": [],
            "page_count": extracted["page_count"],
            "pages_processed": extracted["pages_processed"],
            "text_source": extracted["text_source"],
            "processing_status": "failed",
            "processing_error": error,
            "message": "Document stored, but no readable text was extracted",
            "confidence_score": 0.0,
            "confidence_method": CONFIDENCE_METHOD,
        }

    document_type = detect_document_type(text)
    invoice_fields, structured = extract_fields(text, document_type)
    line_items = extract_line_items(text) if document_type in {"Invoice", "Unknown"} else []
    warning = extracted["error"]

    return {
        "document_type": document_type,
        "extracted_text": text,
        "invoice_fields": invoice_fields,
        "extracted_fields": structured,
        "line_items": line_items,
        "page_count": extracted["page_count"],
        "pages_processed": extracted["pages_processed"],
        "text_source": extracted["text_source"],
        "processing_status": "processed",
        "processing_error": warning,
        "message": "Document uploaded and processed successfully",
        "confidence_score": invoice_fields.get("confidence_score", 0.0),
        "confidence_method": CONFIDENCE_METHOD,
    }
