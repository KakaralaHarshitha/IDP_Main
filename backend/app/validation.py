"""Validation utilities for invoice dates and financial fields.

Provides:
- DateNormalizer: Converts diverse invoice date formats into ISO-8601 (YYYY-MM-DD),
  flags ambiguous dates without guessing, rejects impossible calendar dates, and
  preserves raw text for traceability.
- FinancialValidator: Validates mathematical consistency between subtotal, tax,
  discount, additional charges, and total amount, cross-checking line-item sums
  with configurable rounding tolerance.
"""

from __future__ import annotations

import calendar
import datetime
import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

MONTH_NAMES = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


@dataclass
class DateNormalizationResult:
    """Result of normalizing an extracted date string."""

    raw: str | None
    normalized: str | None = None  # ISO-8601 format: YYYY-MM-DD
    is_valid: bool = True
    is_ambiguous: bool = False
    error: str | None = None
    possible_dates: list[str] = field(default_factory=list)
    format_detected: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DateNormalizer:
    """Normalize invoice date strings into ISO-8601 dates with ambiguity detection."""

    @classmethod
    def _is_leap_year(cls, year: int) -> bool:
        return calendar.isleap(year)

    @classmethod
    def _validate_calendar_date(cls, year: int, month: int, day: int) -> tuple[bool, str | None]:
        """Verify that year, month, and day form a valid calendar date."""
        if not (1 <= month <= 12):
            return False, f"Month {month} out of range (1..12)"
        try:
            datetime.date(year, month, day)
            return True, None
        except ValueError as exc:
            return False, f"Invalid calendar date: {exc}"

    @classmethod
    def normalize(
        cls,
        date_str: str | None,
        format_preference: str | None = None,
    ) -> DateNormalizationResult:
        """Normalize an extracted date string into ISO-8601 format.

        Parameters
        ----------
        date_str : str | None
            Raw date text extracted from invoice.
        format_preference : str | None
            Optional disambiguation format: 'DMY' or 'MDY'. If None and the date
            is ambiguous (e.g. 03/04/2026), it is flagged as ambiguous without guessing.

        Returns
        -------
        DateNormalizationResult
        """
        if date_str is None:
            return DateNormalizationResult(raw=None, normalized=None, is_valid=True)

        s = str(date_str).strip()
        if not s or s.lower() in {"not found", "none", "null", "n/a", "-"}:
            return DateNormalizationResult(raw=date_str, normalized=None, is_valid=True)

        # 1. Clean ordinal suffixes (e.g. '18th Nov', '1st January') and trailing punctuation
        cleaned = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", s, flags=re.IGNORECASE).strip(" ,.-")

        # 2. ISO-8601 Format: YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD
        m_iso = re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$", cleaned)
        if m_iso:
            y, m, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            valid, err = cls._validate_calendar_date(y, m, d)
            if not valid:
                return DateNormalizationResult(raw=date_str, normalized=None, is_valid=False, error=err)
            return DateNormalizationResult(
                raw=date_str,
                normalized=f"{y:04d}-{m:02d}-{d:02d}",
                is_valid=True,
                is_ambiguous=False,
                format_detected="YYYY-MM-DD",
            )

        # 3. Textual Month Formats (unambiguous month identification)
        # 3a. '18 Nov 2026', '18 November 2026', '18-Nov-2026', '18/Nov/2026'
        m_dmy_text = re.match(
            r"^(\d{1,2})[-/\s.]+([A-Za-z]+)[-/\s,.]+(\d{2,4})$",
            cleaned,
        )
        if m_dmy_text:
            d_part, m_name, y_part = m_dmy_text.group(1), m_dmy_text.group(2).lower(), m_dmy_text.group(3)
            if m_name in MONTH_NAMES:
                m = MONTH_NAMES[m_name]
                d = int(d_part)
                y = int(y_part)
                if y < 100:
                    y += 2000 if y < 50 else 1900
                valid, err = cls._validate_calendar_date(y, m, d)
                if not valid:
                    return DateNormalizationResult(raw=date_str, normalized=None, is_valid=False, error=err)
                return DateNormalizationResult(
                    raw=date_str,
                    normalized=f"{y:04d}-{m:02d}-{d:02d}",
                    is_valid=True,
                    is_ambiguous=False,
                    format_detected="DD Mon YYYY",
                )

        # 3b. 'Nov 18, 2026', 'November 18 2026', 'Nov. 18, 2026'
        m_mdy_text = re.match(
            r"^([A-Za-z]+)[-/\s.]+(\d{1,2})[-/\s,.]+(\d{2,4})$",
            cleaned,
        )
        if m_mdy_text:
            m_name, d_part, y_part = m_mdy_text.group(1).lower(), m_mdy_text.group(2), m_mdy_text.group(3)
            if m_name in MONTH_NAMES:
                m = MONTH_NAMES[m_name]
                d = int(d_part)
                y = int(y_part)
                if y < 100:
                    y += 2000 if y < 50 else 1900
                valid, err = cls._validate_calendar_date(y, m, d)
                if not valid:
                    return DateNormalizationResult(raw=date_str, normalized=None, is_valid=False, error=err)
                return DateNormalizationResult(
                    raw=date_str,
                    normalized=f"{y:04d}-{m:02d}-{d:02d}",
                    is_valid=True,
                    is_ambiguous=False,
                    format_detected="Mon DD, YYYY",
                )

        # 3c. '2026 Nov 18', '2026-Nov-18'
        m_ymd_text = re.match(
            r"^(\d{4})[-/\s.]+([A-Za-z]+)[-/\s.]+(\d{1,2})$",
            cleaned,
        )
        if m_ymd_text:
            y_part, m_name, d_part = m_ymd_text.group(1), m_ymd_text.group(2).lower(), m_ymd_text.group(3)
            if m_name in MONTH_NAMES:
                m = MONTH_NAMES[m_name]
                d = int(d_part)
                y = int(y_part)
                valid, err = cls._validate_calendar_date(y, m, d)
                if not valid:
                    return DateNormalizationResult(raw=date_str, normalized=None, is_valid=False, error=err)
                return DateNormalizationResult(
                    raw=date_str,
                    normalized=f"{y:04d}-{m:02d}-{d:02d}",
                    is_valid=True,
                    is_ambiguous=False,
                    format_detected="YYYY Mon DD",
                )

        # 4. Numeric Delimited Formats: DD/MM/YYYY, MM/DD/YYYY, DD-MM-YYYY, DD.MM.YYYY
        m_num = re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$", cleaned)
        if m_num:
            part1, part2, y_part = int(m_num.group(1)), int(m_num.group(2)), int(m_num.group(3))
            year = y_part
            if year < 100:
                year += 2000 if year < 50 else 1900

            # Case A: part1 > 12 -> must be Day (DD/MM/YYYY)
            if part1 > 12 and part2 <= 12:
                day, month = part1, part2
                valid, err = cls._validate_calendar_date(year, month, day)
                if not valid:
                    return DateNormalizationResult(raw=date_str, normalized=None, is_valid=False, error=err)
                return DateNormalizationResult(
                    raw=date_str,
                    normalized=f"{year:04d}-{month:02d}-{day:02d}",
                    is_valid=True,
                    is_ambiguous=False,
                    format_detected="DD/MM/YYYY",
                )

            # Case B: part2 > 12 -> must be Day (MM/DD/YYYY)
            if part2 > 12 and part1 <= 12:
                month, day = part1, part2
                valid, err = cls._validate_calendar_date(year, month, day)
                if not valid:
                    return DateNormalizationResult(raw=date_str, normalized=None, is_valid=False, error=err)
                return DateNormalizationResult(
                    raw=date_str,
                    normalized=f"{year:04d}-{month:02d}-{day:02d}",
                    is_valid=True,
                    is_ambiguous=False,
                    format_detected="MM/DD/YYYY",
                )

            # Case C: part1 == part2 <= 12 -> Day and Month are identical (e.g. 05/05/2026)
            if part1 == part2 and 1 <= part1 <= 12:
                month, day = part1, part2
                valid, err = cls._validate_calendar_date(year, month, day)
                if not valid:
                    return DateNormalizationResult(raw=date_str, normalized=None, is_valid=False, error=err)
                return DateNormalizationResult(
                    raw=date_str,
                    normalized=f"{year:04d}-{month:02d}-{day:02d}",
                    is_valid=True,
                    is_ambiguous=False,
                    format_detected="DD/MM/YYYY",
                )

            # Case D: Both part1 <= 12 and part2 <= 12 and part1 != part2 -> AMBIGUOUS
            if 1 <= part1 <= 12 and 1 <= part2 <= 12:
                cand_dmy = f"{year:04d}-{part2:02d}-{part1:02d}"
                cand_mdy = f"{year:04d}-{part1:02d}-{part2:02d}"
                possible = [cand_dmy, cand_mdy]

                pref = (format_preference or "").upper()
                if pref == "DMY":
                    return DateNormalizationResult(
                        raw=date_str,
                        normalized=cand_dmy,
                        is_valid=True,
                        is_ambiguous=True,
                        possible_dates=possible,
                        format_detected="DD/MM/YYYY (resolved by preference)",
                    )
                elif pref == "MDY":
                    return DateNormalizationResult(
                        raw=date_str,
                        normalized=cand_mdy,
                        is_valid=True,
                        is_ambiguous=True,
                        possible_dates=possible,
                        format_detected="MM/DD/YYYY (resolved by preference)",
                    )
                else:
                    return DateNormalizationResult(
                        raw=date_str,
                        normalized=None,
                        is_valid=False,
                        is_ambiguous=True,
                        possible_dates=possible,
                        error=f"Date '{date_str}' is ambiguous between DD/MM/YYYY and MM/DD/YYYY",
                        format_detected="Ambiguous numeric date",
                    )

            # Case E: Both > 12 or <= 0 -> Invalid calendar numbers
            return DateNormalizationResult(
                raw=date_str,
                normalized=None,
                is_valid=False,
                is_ambiguous=False,
                error=f"Invalid calendar date components: {part1}, {part2}, {year}",
            )

        # 5. Unrecognized Format
        return DateNormalizationResult(
            raw=date_str,
            normalized=None,
            is_valid=False,
            is_ambiguous=False,
            error=f"Unrecognized date format: '{date_str}'",
        )


def parse_numeric(val: Any) -> float | None:
    """Parse a clean floating point number from currency or text amounts."""
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"not found", "none", "null", "n/a", "-"}:
        return None

    # Strip currency symbols and noise
    s = re.sub(r"[$€£₹¥]", "", s).strip()
    s = re.sub(r"(?i)\b(?:pcs|pc|units?|hrs?|hours?|items?|ea|boxes|box|kg|m|g)\b", "", s).strip()
    s = re.sub(r"(?i)\s*x\s*$", "", s).strip()

    # Reject non-unit alphabetic noise (e.g. SKU-123)
    if re.search(r"[A-Za-z]", s):
        return None

    # Format 1,234.56
    if re.search(r"^\s*[-+]?\d{1,3}(?:,\d{3})*\.\d+\s*$", s):
        s = s.replace(",", "")
    # Format 1.234,56
    elif re.search(r"^\s*[-+]?\d{1,3}(?:\.\d{3})*,\d+\s*$", s):
        s = s.replace(".", "").replace(",", ".")
    # Format 12,50
    elif re.search(r"^\s*[-+]?\d+,\d{1,2}\s*$", s):
        s = s.replace(",", ".")
    # Format 1,250
    elif re.search(r"^\s*[-+]?\d{1,3}(?:,\d{3})+\s*$", s):
        s = s.replace(",", "")

    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if m:
        try:
            return round(float(m.group(0)), 2)
        except ValueError:
            return None
    return None


@dataclass
class FinancialValidationResult:
    """Detailed result of invoice-level financial validation."""

    is_valid: bool = True
    suspicious: bool = False
    validation_errors: list[str] = field(default_factory=list)
    calculated_total: float | None = None
    extracted_total: float | None = None
    difference: float | None = None
    tolerance: float = 0.05
    subtotal: float | None = None
    tax_amount: float | None = None
    discount: float | None = None
    shipping_amount: float | None = None
    line_items_sum: float | None = None
    line_items_difference: float | None = None
    line_items_consistent: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FinancialValidator:
    """Validate mathematical consistency across invoice financial fields and line items."""

    @classmethod
    def validate(
        cls,
        fields: dict[str, Any],
        line_items: list[dict[str, Any]] | None = None,
        tolerance: float = 0.05,
    ) -> FinancialValidationResult:
        """Validate mathematical consistency of invoice fields.

        Parameters
        ----------
        fields : dict
            Invoice fields dictionary containing keys like 'subtotal', 'tax_amount',
            'discount', 'shipping_amount', 'total_amount'.
        line_items : list[dict] | None
            Optional list of extracted table row line items.
        tolerance : float
            Permissible rounding difference (default 0.05).

        Returns
        -------
        FinancialValidationResult
        """
        errors: list[str] = []
        is_valid = True
        suspicious = False

        # Parse amounts cleanly
        subtotal = parse_numeric(fields.get("subtotal"))
        tax_amount = parse_numeric(fields.get("tax_amount") or fields.get("tax"))
        discount = parse_numeric(fields.get("discount"))
        shipping_amount = parse_numeric(
            fields.get("shipping_amount")
            or fields.get("shipping")
            or fields.get("additional_charges")
        )
        total_amount = parse_numeric(fields.get("total_amount") or fields.get("total"))

        # Check for unparseable raw values
        for raw_key, parsed_val in [
            ("subtotal", subtotal),
            ("tax_amount", tax_amount),
            ("discount", discount),
            ("shipping_amount", shipping_amount),
            ("total_amount", total_amount),
        ]:
            raw_str = fields.get(raw_key)
            if raw_str is not None and str(raw_str).strip() and str(raw_str).lower() not in {"not found", "none", "null"}:
                if parsed_val is None:
                    is_valid = False
                    suspicious = True
                    errors.append(f"Invalid numeric format for {raw_key}: '{raw_str}'")

        # Check statutory CGST + SGST vs total tax consistency
        cgst = parse_numeric(fields.get("cgst_amount"))
        sgst = parse_numeric(fields.get("sgst_amount"))
        if cgst is not None and sgst is not None and tax_amount is not None:
            cgst_sgst_sum = round(cgst + sgst, 2)
            effective_tax_tol = max(tolerance, 0.1)
            if abs(cgst_sgst_sum - tax_amount) > effective_tax_tol:
                is_valid = False
                suspicious = True
                errors.append(
                    f"Tax consistency mismatch: CGST ({cgst:.2f}) + SGST ({sgst:.2f}) = {cgst_sgst_sum:.2f} "
                    f"does not match total tax amount ({tax_amount:.2f})"
                )

        # Check subtotal vs total sanity
        if subtotal is not None and total_amount is not None and (discount or 0) == 0:
            if subtotal > total_amount + tolerance:
                is_valid = False
                suspicious = True
                errors.append(f"Subtotal ({subtotal:.2f}) cannot exceed total ({total_amount:.2f}) without discount")

        # Check tax amount sanity vs total
        if tax_amount is not None and total_amount is not None and total_amount > 0:
            if tax_amount >= total_amount:
                is_valid = False
                suspicious = True
                errors.append(f"Tax amount ({tax_amount:.2f}) cannot equal or exceed total ({total_amount:.2f})")

        # 1. Calculate expected total if subtotal is available
        calc_total = None
        diff = None
        if subtotal is not None:
            calc = subtotal
            if tax_amount is not None:
                calc += tax_amount
            if discount is not None:
                calc -= discount
            if shipping_amount is not None:
                calc += shipping_amount
            calc_total = round(calc, 2)

            if total_amount is not None:
                diff = round(abs(calc_total - total_amount), 2)
                effective_tol = max(tolerance, 1.0, round(total_amount * 0.01, 2))
                if diff > effective_tol:
                    is_valid = False
                    suspicious = True
                    errors.append(
                        f"Financial arithmetic mismatch: calculated total ({calc_total:.2f}) "
                        f"does not match extracted total ({total_amount:.2f}) (diff: {diff:.2f})"
                    )

        # 2. Validate line items sum against subtotal (or total if no subtotal/tax)
        line_items_sum = None
        line_items_diff = None
        line_items_consistent = None

        if line_items:
            valid_totals = [
                it["item_total"] for it in line_items
                if it.get("item_total") is not None and isinstance(it.get("item_total"), (int, float))
            ]
            if valid_totals:
                line_items_sum = round(sum(valid_totals), 2)
                target_amount = subtotal if subtotal is not None else (
                    total_amount if tax_amount is None and discount is None and shipping_amount is None else None
                )

                if target_amount is not None:
                    line_items_diff = round(abs(line_items_sum - target_amount), 2)
                    effective_tol = max(tolerance, 1.0, round(target_amount * 0.01, 2))
                    if line_items_diff <= effective_tol:
                        line_items_consistent = True
                    else:
                        line_items_consistent = False
                        is_valid = False
                        suspicious = True
                        target_label = "subtotal" if subtotal is not None else "total"
                        errors.append(
                            f"Line items sum ({line_items_sum:.2f}) does not match invoice "
                            f"{target_label} ({target_amount:.2f}) (diff: {line_items_diff:.2f})"
                        )

        return FinancialValidationResult(
            is_valid=is_valid,
            suspicious=suspicious,
            validation_errors=errors,
            calculated_total=calc_total,
            extracted_total=total_amount,
            difference=diff,
            tolerance=tolerance,
            subtotal=subtotal,
            tax_amount=tax_amount,
            discount=discount,
            shipping_amount=shipping_amount,
            line_items_sum=line_items_sum,
            line_items_difference=line_items_diff,
            line_items_consistent=line_items_consistent,
        )


def normalize_date(date_str: str | None, format_preference: str | None = None) -> DateNormalizationResult:
    """Convenience helper for date normalization."""
    return DateNormalizer.normalize(date_str, format_preference=format_preference)


def validate_financials(
    fields: dict[str, Any],
    line_items: list[dict[str, Any]] | None = None,
    tolerance: float = 0.05,
) -> FinancialValidationResult:
    """Convenience helper for invoice financial validation."""
    return FinancialValidator.validate(fields, line_items=line_items, tolerance=tolerance)


_MISSING_TOKENS = {"", "not found", "none", "null", "n/a", "-"}
MANDATORY_INVOICE_FIELDS = ("invoice_number", "invoice_date", "vendor_name", "total_amount")
INVOICE_NUMERIC_FIELDS = ("subtotal", "tax_amount", "discount", "total_amount")


def _is_present(value: Any) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() not in _MISSING_TOKENS


def _make_check(
    rule: str,
    label: str,
    status: str,
    message: str,
    field: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "rule": rule,
        "label": label,
        "status": status,
        "message": message,
    }
    if field:
        item["field"] = field
    return item


def validate_document(
    fields: dict[str, Any] | None,
    document_type: str = "Unknown",
    extracted_fields: dict[str, Any] | None = None,
    line_items: list[dict[str, Any]] | None = None,
    tolerance: float = 0.05,
) -> dict[str, Any]:
    """Run deterministic rule-based validation on extracted document fields.

    Produces structured check statuses ('Valid', 'Warning', 'Error') covering:
    - Mandatory field completeness
    - Date format & ambiguous date checks
    - Numeric format checks
    - Line-item quantity * unit price calculations
    - Subtotal, tax, discount, and final total consistency

    Never mutates or overwrites original extracted values.
    """
    doc_fields = dict(fields or {})
    form_fields = dict(extracted_fields or {})
    items = list(line_items or [])
    checks: list[dict[str, Any]] = []
    missing_mandatory: list[str] = []
    date_details: dict[str, Any] = {}
    line_item_checks: list[dict[str, Any]] = []
    fin_result = FinancialValidationResult()

    if document_type == "Invoice":
        # 1. Mandatory fields check
        for key in MANDATORY_INVOICE_FIELDS:
            if not _is_present(doc_fields.get(key)):
                missing_mandatory.append(key)

        if missing_mandatory:
            checks.append(
                _make_check(
                    "mandatory_fields",
                    "Mandatory Fields",
                    "Error",
                    f"Missing mandatory invoice fields: {', '.join(missing_mandatory)}",
                    field=missing_mandatory[0],
                )
            )
        else:
            checks.append(
                _make_check(
                    "mandatory_fields",
                    "Mandatory Fields",
                    "Valid",
                    "All mandatory invoice fields are present.",
                )
            )

        # 2. Date format & ambiguity validation
        parsed_iso_dates: dict[str, str] = {}
        for date_key in ("invoice_date", "due_date"):
            raw_date = doc_fields.get(date_key)
            if not _is_present(raw_date):
                if date_key == "invoice_date":
                    date_details[date_key] = {"status": "missing"}
                continue
            d_res = DateNormalizer.normalize(str(raw_date))
            date_details[date_key] = d_res.to_dict()
            if d_res.is_ambiguous:
                checks.append(
                    _make_check(
                        f"date_ambiguous_{date_key}",
                        f"Ambiguous {date_key.replace('_', ' ').title()}",
                        "Warning",
                        f"Date '{raw_date}' is ambiguous (DD/MM vs MM/DD; candidates: {', '.join(d_res.possible_dates)}).",
                        field=date_key,
                    )
                )
            elif not d_res.is_valid:
                checks.append(
                    _make_check(
                        f"date_format_{date_key}",
                        f"{date_key.replace('_', ' ').title()} Format",
                        "Error",
                        d_res.error or f"Invalid date format for {date_key}: '{raw_date}'",
                        field=date_key,
                    )
                )
            else:
                checks.append(
                    _make_check(
                        f"date_format_{date_key}",
                        f"{date_key.replace('_', ' ').title()} Format",
                        "Valid",
                        f"Valid date '{raw_date}' ({d_res.normalized}).",
                        field=date_key,
                    )
                )
            if d_res.is_valid and d_res.normalized:
                parsed_iso_dates[date_key] = d_res.normalized

        if "invoice_date" in parsed_iso_dates and "due_date" in parsed_iso_dates:
            if parsed_iso_dates["due_date"] < parsed_iso_dates["invoice_date"]:
                checks.append(
                    _make_check(
                        "date_order",
                        "Invoice & Due Date Order",
                        "Warning",
                        f"Due date ({parsed_iso_dates['due_date']}) precedes invoice date ({parsed_iso_dates['invoice_date']}).",
                        field="due_date",
                    )
                )

        # 3. Numeric field validation
        numeric_errors: list[str] = []
        for num_key in INVOICE_NUMERIC_FIELDS:
            raw_num = doc_fields.get(num_key)
            if not _is_present(raw_num):
                continue
            parsed_num = parse_numeric(raw_num)
            if parsed_num is None:
                numeric_errors.append(f"{num_key} ('{raw_num}') is not a valid number")
            elif parsed_num < 0:
                numeric_errors.append(f"{num_key} ({parsed_num:.2f}) cannot be negative")

        if numeric_errors:
            checks.append(
                _make_check(
                    "numeric_fields",
                    "Numeric Field Format",
                    "Error",
                    "; ".join(numeric_errors),
                )
            )
        else:
            checks.append(
                _make_check(
                    "numeric_fields",
                    "Numeric Field Format",
                    "Valid",
                    "All extracted monetary fields have valid numeric formats.",
                )
            )

        # 4. Line-item quantity * unit_price = item_total validation
        normalized_items: list[dict[str, Any]] = []
        item_mismatches: list[str] = []
        for idx, item in enumerate(items, start=1):
            qty = parse_numeric(item.get("quantity"))
            unit_price = parse_numeric(item.get("unit_price"))
            item_total = parse_numeric(item.get("item_total") or item.get("line_total"))
            normalized_items.append({
                "description": item.get("description"),
                "quantity": qty,
                "unit_price": unit_price,
                "item_total": item_total,
            })
            if qty is not None and unit_price is not None and item_total is not None:
                expected_item_total = round(qty * unit_price, 2)
                diff = round(abs(expected_item_total - item_total), 2)
                item_tol = max(tolerance, 0.05)
                ok = diff <= item_tol
                line_item_checks.append({
                    "row": idx,
                    "description": item.get("description") or f"Row {idx}",
                    "expected_total": expected_item_total,
                    "extracted_total": item_total,
                    "difference": diff,
                    "status": "Valid" if ok else "Error",
                })
                if not ok:
                    item_mismatches.append(
                        f"Row {idx}: {qty:g} x {unit_price:.2f} = {expected_item_total:.2f}, extracted {item_total:.2f}"
                    )

        if line_item_checks:
            if item_mismatches:
                checks.append(
                    _make_check(
                        "line_item_math",
                        "Quantity & Unit Price Calculation",
                        "Error",
                        "; ".join(item_mismatches),
                    )
                )
            else:
                checks.append(
                    _make_check(
                        "line_item_math",
                        "Quantity & Unit Price Calculation",
                        "Valid",
                        f"Verified {len(line_item_checks)} line-item calculation(s) (qty x unit price).",
                    )
                )

        # 5. Subtotal, tax, discount, and final total consistency
        fin_result = FinancialValidator.validate(
            doc_fields,
            line_items=normalized_items if normalized_items else None,
            tolerance=tolerance,
        )

        # Subtotal consistency check (line items sum vs subtotal)
        if fin_result.line_items_consistent is True:
            checks.append(
                _make_check(
                    "subtotal_consistency",
                    "Subtotal Calculation",
                    "Valid",
                    f"Line items sum ({fin_result.line_items_sum:.2f}) matches extracted subtotal/total.",
                    field="subtotal",
                )
            )
        elif fin_result.line_items_consistent is False:
            checks.append(
                _make_check(
                    "subtotal_consistency",
                    "Subtotal Calculation",
                    "Error",
                    f"Line items sum ({fin_result.line_items_sum:.2f}) differs from target amount by {fin_result.line_items_difference:.2f}.",
                    field="subtotal",
                )
            )

        # Tax, discount, and final total consistency check
        fin_total_errors = [
            err for err in fin_result.validation_errors
            if "Line items sum" not in err and "Invalid numeric format" not in err
        ]
        if fin_total_errors:
            checks.append(
                _make_check(
                    "total_consistency",
                    "Tax, Discount & Final Total Consistency",
                    "Error",
                    "; ".join(fin_total_errors),
                    field="total_amount",
                )
            )
        elif fin_result.calculated_total is not None and fin_result.extracted_total is not None:
            checks.append(
                _make_check(
                    "total_consistency",
                    "Tax, Discount & Final Total Consistency",
                    "Valid",
                    f"Calculated total ({fin_result.calculated_total:.2f}) matches extracted total ({fin_result.extracted_total:.2f}).",
                    field="total_amount",
                )
            )
        elif _is_present(doc_fields.get("total_amount")) and not _is_present(doc_fields.get("subtotal")):
            checks.append(
                _make_check(
                    "total_consistency",
                    "Tax, Discount & Final Total Consistency",
                    "Warning",
                    "Subtotal not extracted; tax/discount arithmetic could not be cross-checked against total.",
                    field="subtotal",
                )
            )

    elif document_type == "Form":
        pairs = form_fields.get("fields") if isinstance(form_fields.get("fields"), list) else []
        meaningful: dict[str, Any] = {}
        for pair in pairs:
            if isinstance(pair, dict) and pair.get("label") and _is_present(pair.get("value")):
                meaningful[str(pair["label"])] = pair["value"]
        for k, v in form_fields.items():
            if k not in {"document_type", "fields", "form_type"} and _is_present(v):
                meaningful.setdefault(k, v)
        if not meaningful:
            checks.append(
                _make_check(
                    "form_completeness",
                    "Form Field Completeness",
                    "Error",
                    "No structured fields could be extracted from the form.",
                )
            )
        elif len(meaningful) < 2:
            checks.append(
                _make_check(
                    "form_completeness",
                    "Form Field Completeness",
                    "Warning",
                    f"Only {len(meaningful)} form field extracted; manual review recommended.",
                )
            )
        else:
            checks.append(
                _make_check(
                    "form_completeness",
                    "Form Field Completeness",
                    "Valid",
                    f"Extracted {len(meaningful)} structured form field(s).",
                )
            )

        for key, value in meaningful.items():
            key_lower = key.lower()
            if "date" in key_lower or key_lower == "dob":
                d_res = DateNormalizer.normalize(str(value))
                date_details[key] = d_res.to_dict()
                if d_res.is_ambiguous:
                    checks.append(
                        _make_check(
                            f"date_ambiguous_{key}",
                            f"Ambiguous {key.replace('_', ' ').title()}",
                            "Warning",
                            f"Date '{value}' is ambiguous (DD/MM vs MM/DD; candidates: {', '.join(d_res.possible_dates)}).",
                            field=key,
                        )
                    )
                elif not d_res.is_valid:
                    checks.append(
                        _make_check(
                            f"date_format_{key}",
                            f"{key.replace('_', ' ').title()} Format",
                            "Error",
                            d_res.error or f"Invalid date format for {key}: '{value}'",
                            field=key,
                        )
                    )
                else:
                    checks.append(
                        _make_check(
                            f"date_format_{key}",
                            f"{key.replace('_', ' ').title()} Format",
                            "Valid",
                            f"Valid date '{value}' ({d_res.normalized}).",
                            field=key,
                        )
                    )
            elif "email" in key_lower:
                email_val = str(value).strip()
                if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email_val):
                    checks.append(
                        _make_check(
                            f"email_format_{key}",
                            "Email Format",
                            "Warning",
                            f"Extracted email '{email_val}' may be incomplete.",
                            field=key,
                        )
                    )
                else:
                    checks.append(
                        _make_check(
                            f"email_format_{key}",
                            "Email Format",
                            "Valid",
                            f"Valid email format '{email_val}'.",
                            field=key,
                        )
                    )
    else:
        checks.append(
            _make_check(
                "document_classification",
                "Document Classification",
                "Warning",
                "Document classified as Unknown; neither Invoice nor Form keywords matched strongly.",
                field="document_type",
            )
        )

    errors_count = sum(1 for c in checks if c["status"] == "Error")
    warnings_count = sum(1 for c in checks if c["status"] == "Warning")
    passed_count = sum(1 for c in checks if c["status"] == "Valid")

    if errors_count > 0:
        overall_status = "Error"
    elif warnings_count > 0:
        overall_status = "Warning"
    else:
        overall_status = "Valid"

    return {
        "status": overall_status,
        "is_valid": overall_status != "Error",
        "document_type": document_type,
        "summary": {
            "passed": passed_count,
            "warnings": warnings_count,
            "errors": errors_count,
            "total_checks": len(checks),
        },
        "checks": checks,
        "missing_mandatory_fields": missing_mandatory,
        "dates": date_details,
        "financial": fin_result.to_dict(),
        "line_item_checks": line_item_checks,
    }
