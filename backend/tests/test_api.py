"""Automated unit and integration tests for Intelligent Document Processing
for Forms and Invoices.

Aligned strictly with the implemented technology stack:
- FastAPI + SQLite
- PyMuPDF (digital PDF text extraction, skipping OCR when text exists)
- OpenCV (image preprocessing)
- EasyOCR (scanned PDF & image OCR)
- Keyword-based classification (Invoice, Form, Unknown)
- Regular expressions & predefined rules (field & line-item extraction)
- Rule-based validation (Valid, Warning, Error without overwriting extracted values)
"""

from __future__ import annotations

import os
import shutil
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

TEST_DIR = Path(__file__).resolve().parent
TEST_DB = TEST_DIR / "test_documents.db"
TEST_UPLOADS = TEST_DIR / "test_uploads"
os.environ["IDP_DATABASE_PATH"] = str(TEST_DB)
os.environ["IDP_UPLOAD_DIR"] = str(TEST_UPLOADS)

import cv2
import numpy as np
import pymupdf
from fastapi import HTTPException

from app import database, main, processing
from app.schemas import FieldUpdate, VerifyRequest
from app.validation import normalize_date, validate_document, validate_financials


def _create_digital_invoice_pdf(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    lines = [
        "ACME SUPPLIES PRIVATE LIMITED",
        "TAX INVOICE",
        "GSTIN: 29ABCDE1234F1Z5",
        "Bill To: NORTHSTAR RETAILERS PVT LTD",
        "INVOICE NO: INV-2026-999",
        "INVOICE DATE: 15/11/2026",
        "DUE DATE: 30/11/2026",
        "Description   Qty   Unit Price   Total",
        "Laser Toner Cartridge   2   1500.00   3000.00",
        "A4 Copy Paper Box   4   500.00   2000.00",
        "SUBTOTAL: 5000.00",
        "TAX AMOUNT: 900.00",
        "DISCOUNT: 100.00",
        "GRAND TOTAL: 5800.00",
    ]
    y = 60
    for line in lines:
        page.insert_text((50, y), line, fontsize=11)
        y += 22
    doc.save(str(path))
    doc.close()


def _create_digital_form_pdf(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    lines = [
        "EMPLOYEE ONBOARDING FORM",
        "Application Number: APP-2026-441",
        "Full Name: Priya Sharma",
        "Date of Birth: 14/08/1996",
        "Email: priya.sharma@example.com",
        "Phone: +91 9876543210",
        "Applicant Signature: Priya Sharma",
    ]
    y = 60
    for line in lines:
        page.insert_text((50, y), line, fontsize=11)
        y += 22
    doc.save(str(path))
    doc.close()


class TestIDPAlignedSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TEST_UPLOADS.mkdir(parents=True, exist_ok=True)
        database.init_db()

    @classmethod
    def tearDownClass(cls):
        if TEST_DB.exists():
            try:
                TEST_DB.unlink()
            except Exception:
                pass
        if TEST_UPLOADS.exists():
            try:
                shutil.rmtree(TEST_UPLOADS, ignore_errors=True)
            except Exception:
                pass

    # ── 1. Health & Pipeline Metadata ────────────────────────────────

    def test_01_health_and_root(self):
        health_body = main.health()
        self.assertEqual(health_body["status"], "healthy")
        self.assertEqual(health_body["service"], "intelligent-document-processing-api")

        body = main.home()
        self.assertIn("pipeline", body)
        self.assertEqual(body["pipeline"]["digital_pdf"], "PyMuPDF")
        self.assertEqual(body["pipeline"]["image_preprocessing"], "OpenCV")
        self.assertEqual(body["pipeline"]["scanned_ocr"], "EasyOCR")

    # ── 2. Classification & Extraction ───────────────────────────────

    def test_02_keyword_classification(self):
        invoice_text = "TAX INVOICE\nGSTIN: 27AAAAA0000A1Z5\nGRAND TOTAL: $500.00"
        self.assertEqual(processing.detect_document_type(invoice_text), "Invoice")

        form_text = "REGISTRATION FORM\nAPPLICANT SIGNATURE\nDATE OF BIRTH: 01/01/1990"
        self.assertEqual(processing.detect_document_type(form_text), "Form")

        unknown_text = "Random plain unstructured note"
        self.assertEqual(processing.detect_document_type(unknown_text), "Unknown")

    def test_03_invoice_regex_extraction_no_fabrication(self):
        text = (
            "ACME SUPPLIES INC\n"
            "TAX INVOICE\n"
            "Bill To: BETA CORP\n"
            "INVOICE NO: INV-2026-999\n"
            "INVOICE DATE: 15/11/2026\n"
            "DUE DATE: 30/11/2026\n"
            "GSTIN: 29ABCDE1234F1Z5\n"
            "SUBTOTAL: 1,000.00\n"
            "DISCOUNT: 50.00\n"
            "TOTAL TAX: 180.00\n"
            "GRAND TOTAL: $1,130.00\n"
        )
        invoice_fields, structured = processing.extract_invoice_fields(text)
        self.assertEqual(invoice_fields.get("invoice_number"), "INV-2026-999")
        self.assertEqual(invoice_fields.get("invoice_date"), "15/11/2026")
        self.assertEqual(invoice_fields.get("due_date"), "30/11/2026")
        self.assertEqual(invoice_fields.get("discount"), "50.00")
        self.assertEqual(invoice_fields.get("subtotal"), "1,000.00")
        self.assertEqual(invoice_fields.get("tax_amount"), "180.00")
        self.assertEqual(invoice_fields.get("total_amount"), "1,130.00")
        self.assertEqual(structured.get("customer_name"), "BETA CORP")

        # Missing fields must remain 'Not found' / None rather than fabricated
        sparse_text = "TAX INVOICE\nINVOICE NO: INV-ONLY-1\n"
        sparse_fields, sparse_struct = processing.extract_invoice_fields(sparse_text)
        self.assertEqual(sparse_fields.get("invoice_number"), "INV-ONLY-1")
        self.assertEqual(sparse_fields.get("total_amount"), processing.NOT_FOUND)
        self.assertEqual(sparse_fields.get("due_date"), processing.NOT_FOUND)
        self.assertIsNone(sparse_struct.get("total_amount"))

    def test_04_form_extraction(self):
        text = (
            "APPLICATION FORM\n"
            "Full Name: Jane Doe\n"
            "Date of Birth: 18/05/1992\n"
            "Email: jane@example.com\n"
            "Phone: 9876543210\n"
        )
        _, structured = processing.extract_form_fields(text)
        self.assertEqual(structured.get("form_type"), "APPLICATION FORM")
        fields = structured.get("fields", [])
        self.assertEqual(len(fields), 4)
        self.assertEqual(structured.get("Email"), "jane@example.com")

    def test_05_line_items_extraction(self):
        text = (
            "Description Qty Unit Price Total\n"
            "Cloud Hosting 2 250.00 500.00\n"
            "Support Package 1 100.00 100.00\n"
            "SUBTOTAL: 600.00\n"
        )
        items = processing.extract_line_items(text)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["description"], "Cloud Hosting")
        self.assertEqual(items[0]["quantity"], 2.0)
        self.assertEqual(items[0]["unit_price"], 250.0)
        self.assertEqual(items[0]["item_total"], 500.0)
        self.assertTrue(items[0]["is_valid"])

    # ── 3. OpenCV Preprocessing ──────────────────────────────────────

    def test_06_opencv_preprocessing_and_line_reconstruction(self):
        img = np.full((120, 300, 3), 240, dtype=np.uint8)
        cv2.putText(img, "INVOICE 123", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
        img_path = TEST_UPLOADS / "sample_preprocess.png"
        cv2.imwrite(str(img_path), img)

        processed = processing.preprocess_image(str(img_path))
        self.assertEqual(processed.shape, (240, 600))

        # Verify EasyOCR bounding-box line reconstruction groups horizontal tokens cleanly
        mock_detections = [
            ([[10, 10], [80, 10], [80, 30], [10, 30]], "INVOICE", 0.99),
            ([[90, 12], [180, 12], [180, 30], [90, 30]], "NO:", 0.98),
            ([[190, 11], [290, 11], [290, 31], [190, 31]], "INV-77", 0.99),
            ([[10, 50], [120, 50], [120, 70], [10, 70]], "TOTAL: 500.00", 0.99),
        ]
        reconstructed = processing._reconstruct_lines_from_easyocr(mock_detections)
        self.assertEqual(reconstructed.splitlines(), ["INVOICE NO: INV-77", "TOTAL: 500.00"])

    # ── 4. Rule-Based Validation & Date Normalization ────────────────

    def test_07_date_normalization_rules(self):
        self.assertEqual(normalize_date("18/11/2026").normalized, "2026-11-18")
        self.assertEqual(normalize_date("2026-11-18").normalized, "2026-11-18")
        self.assertEqual(normalize_date("Nov 18, 2026").normalized, "2026-11-18")

        ambig = normalize_date("03/04/2026")
        self.assertTrue(ambig.is_ambiguous)
        self.assertFalse(ambig.is_valid)
        self.assertIn("2026-04-03", ambig.possible_dates)
        self.assertIn("2026-03-04", ambig.possible_dates)

        bad = normalize_date("31/02/2026")
        self.assertFalse(bad.is_valid)
        self.assertFalse(bad.is_ambiguous)

    def test_08_validate_document_statuses_without_mutation(self):
        valid_fields = {
            "invoice_number": "INV-100",
            "invoice_date": "18/11/2026",
            "due_date": "30/11/2026",
            "vendor_name": "ACME CORP",
            "subtotal": "5000.00",
            "tax_amount": "900.00",
            "discount": "100.00",
            "total_amount": "5800.00",
        }
        items = [{"description": "Item A", "quantity": 2, "unit_price": 2500.0, "item_total": 5000.0}]
        v_ok = validate_document(valid_fields, "Invoice", line_items=items)
        self.assertEqual(v_ok["status"], "Valid")
        self.assertTrue(v_ok["is_valid"])

        warn_fields = dict(valid_fields, invoice_date="03/04/2026", due_date="Not found")
        v_warn = validate_document(warn_fields, "Invoice", line_items=items)
        self.assertEqual(v_warn["status"], "Warning")

        err_fields = {
            "invoice_number": "Not found",
            "invoice_date": "31/02/2026",
            "vendor_name": "ACME CORP",
            "subtotal": "100.00",
            "tax_amount": "10.00",
            "total_amount": "999.00",
        }
        snapshot = dict(err_fields)
        v_err = validate_document(err_fields, "Invoice")
        self.assertEqual(v_err["status"], "Error")
        self.assertFalse(v_err["is_valid"])
        self.assertIn("invoice_number", v_err["missing_mandatory_fields"])
        self.assertEqual(err_fields, snapshot)

        fin = validate_financials({"subtotal": "100", "tax_amount": "18", "discount": "8", "total_amount": "110"})
        self.assertTrue(fin.is_valid)
        self.assertEqual(fin.calculated_total, 110.0)

    # ── 5. Upload Validation & End-to-End Digital PDF Flow ───────────

    def test_09_upload_validation_rejects_bad_files(self):
        with self.assertRaises(HTTPException) as ctx1:
            main.ingest_document("notes.txt", b"hello world")
        self.assertEqual(ctx1.exception.status_code, 400)

        with self.assertRaises(HTTPException) as ctx2:
            main.ingest_document("empty.pdf", b"")
        self.assertEqual(ctx2.exception.status_code, 400)

        with self.assertRaises(HTTPException) as ctx3:
            main.ingest_document("huge.pdf", b"x" * (21 * 1024 * 1024))
        self.assertEqual(ctx3.exception.status_code, 413)

    def test_10_digital_pdf_invoice_upload_edit_verify_delete(self):
        pdf_path = TEST_UPLOADS / "digital_invoice.pdf"
        _create_digital_invoice_pdf(pdf_path)

        doc = main.ingest_document("digital_invoice.pdf", pdf_path.read_bytes())
        doc_id = doc["id"]

        # Digital PDF must use PyMuPDF and NOT EasyOCR
        self.assertEqual(doc["text_source"], "pymupdf")
        self.assertEqual(doc["document_type"], "Invoice")
        self.assertEqual(doc["processing_status"], "processed")
        self.assertEqual(doc["invoice_fields"].get("customer_name"), "NORTHSTAR RETAILERS PVT LTD")
        self.assertEqual(doc["invoice_fields"].get("invoice_number"), "INV-2026-999")
        self.assertEqual(doc["invoice_fields"].get("due_date"), "30/11/2026")
        self.assertEqual(doc["invoice_fields"].get("discount"), "100.00")
        self.assertEqual(doc["validation_results"]["status"], "Valid")

        # Edit field -> re-validate -> check audit log
        patched = main.update_document_fields(
            doc_id,
            FieldUpdate(invoice_fields={"total_amount": "6500.00"}),
        )
        self.assertEqual(patched["invoice_fields"]["total_amount"], "6500.00")
        self.assertEqual(patched["validation_results"]["status"], "Error")

        audit = main.get_document_audit_log(doc_id)
        self.assertGreaterEqual(len(audit), 1)
        self.assertIn("total_amount", [e["field_name"] for e in audit])

        # Verify
        verified = main.verify_document(doc_id, VerifyRequest(verified=True))
        self.assertTrue(verified["verified"])

        # Stats
        stats = main.get_stats()
        self.assertGreaterEqual(stats["total_documents"], 1)
        self.assertIn("by_type", stats)
        self.assertIn("by_text_source", stats)
        self.assertIn("by_validation_status", stats)
        self.assertIn("recent_activity", stats)

        # List & Search
        listed = main.get_documents(q="INV-2026-999", document_type="Invoice", status="processed")
        self.assertGreaterEqual(listed["total"], 1)

        # Delete
        del_res = main.remove_document(doc_id)
        self.assertEqual(del_res["message"], "Document deleted")
        with self.assertRaises(HTTPException) as not_found:
            main.get_document_by_id(doc_id)
        self.assertEqual(not_found.exception.status_code, 404)

    def test_11_digital_form_pdf_lifecycle(self):
        form_path = TEST_UPLOADS / "onboarding_form.pdf"
        _create_digital_form_pdf(form_path)

        doc = main.ingest_document("onboarding_form.pdf", form_path.read_bytes())
        doc_id = doc["id"]

        self.assertEqual(doc["document_type"], "Form")
        self.assertEqual(doc["text_source"], "pymupdf")
        self.assertEqual(doc["validation_results"]["status"], "Valid")

        patched = main.update_document_fields(
            doc_id,
            FieldUpdate(
                extracted_fields={
                    "fields": [
                        {"label": "Full Name", "value": "Priya R. Sharma"},
                        {"label": "Email", "value": "priya.sharma@example.com"},
                    ]
                }
            ),
        )
        self.assertEqual(
            patched["extracted_fields"]["fields"][0]["value"],
            "Priya R. Sharma",
        )

        file_resp = main.download_document(doc_id)
        self.assertIn("inline", file_resp.headers.get("content-disposition", ""))

        main.remove_document(doc_id)


if __name__ == "__main__":
    unittest.main()
