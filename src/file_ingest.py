import csv
import io
import json
import re
from typing import Any, Dict, List, Optional, Tuple

from fastapi import UploadFile

# PDF text extraction
import pymupdf  # PyMuPDF

# DOCX text extraction
from docx import Document

ALLOWED_EXT = {".pdf", ".docx", ".txt", ".json", ".csv"}


def _ext(filename: str) -> str:
    filename = (filename or "").lower().strip()
    dot = filename.rfind(".")
    return filename[dot:] if dot >= 0 else ""


def _safe_decode(data: bytes) -> str:
    return data.decode("utf-8", errors="ignore")


def _to_number(s: str) -> float:
    s = (s or "").strip()
    s = s.replace("EUR", "").replace("€", "").strip()
    s = s.replace(",", "")
    return float(re.sub(r"[^\d.]", "", s))


def _to_int_from_any(s: str) -> int:
    s = (s or "").strip()
    s = re.sub(r"[^\d.]", "", s)
    return int(float(s)) if s else 0


async def extract_text_from_file(file: UploadFile) -> str:
    """
    Extract plain text from TXT/PDF/DOCX.
    For JSON/CSV returns empty string (those are structured and parsed elsewhere).
    """
    ext = _ext(file.filename)
    data = await file.read()

    if ext == ".txt":
        return _safe_decode(data)

    if ext == ".pdf":
        doc = pymupdf.open(stream=data, filetype="pdf")
        return "\n".join(page.get_text("text") for page in doc)

    if ext == ".docx":
        bio = io.BytesIO(data)
        doc = Document(bio)
        return "\n".join(p.text for p in doc.paragraphs if p.text)

    return ""


def try_parse_json_bytes(data: bytes) -> Any:
    return json.loads(_safe_decode(data))


async def parse_structured_inputs(files: List[UploadFile]) -> Tuple[Dict[str, Any] | None, List[Dict[str, Any]] | None]:
    """
    Find policy/offers in uploaded JSON files.
    Accepted JSON shapes:
    - request.json style: { "policy": {...}, "offers": [...] }
    - policy.json style: { ...policy fields... }
    - offers.json style: [ ...offers... ]
    """
    policy = None
    offers = None

    for f in files:
        ext = _ext(f.filename)
        if ext != ".json":
            continue

        data = await f.read()
        obj = try_parse_json_bytes(data)

        if isinstance(obj, dict) and "policy" in obj and "offers" in obj:
            policy = obj["policy"]
            offers = obj["offers"]
            continue

        if isinstance(obj, dict) and ("max_budget" in obj or "pass_threshold" in obj):
            policy = obj
            continue

        if isinstance(obj, list) and (len(obj) == 0 or isinstance(obj[0], dict)):
            offers = obj
            continue

    return policy, offers


def parse_offers_from_text(text: str) -> List[dict]:
    """
    Extract offers from text blocks like:
      Offer ID: offer_A
      Price: ...
      Lead time: ...
    Fields (case-insensitive):
      Price, Lead Time, Supplier Rating, Defect Rate, ESG Score, Past Delivery Delay
    """
    if not text or not text.strip():
        return []

    t = text.replace("\r\n", "\n").replace("\r", "\n")

    header_pat = re.compile(r"(?im)^\s*(?:offer\s*id|offer)\s*:\s*([A-Za-z0-9_\-]+)\s*$")
    matches = list(header_pat.finditer(t))

    if not matches:
        header_inline = re.compile(r"(?i)(?:Offer\s*ID|OFFER)\s*:\s*([A-Za-z0-9_\-]+)")
        matches = list(header_inline.finditer(t))

    if not matches:
        return []

    def find_in(section: str, pattern: str) -> Optional[str]:
        m = re.search(pattern, section, flags=re.IGNORECASE | re.MULTILINE)
        return m.group(1).strip() if m else None

    offers: List[dict] = []
    for i, m in enumerate(matches):
        offer_id = (m.group(1) or "").strip()
        if not offer_id:
            continue

        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(t)
        section = t[start:end]

        price_raw = find_in(section, r"price\s*:\s*([^\n\r]+)")
        lead_raw = find_in(section, r"lead\s*time\s*:\s*([^\n\r]+)")
        rating_raw = find_in(section, r"supplier\s*rating\s*:\s*([0-9]+(?:\.[0-9]+)?)")
        defect_raw = find_in(section, r"defect\s*rate\s*:\s*([0-9]+(?:\.[0-9]+)?)")
        esg_raw = find_in(section, r"esg\s*score\s*:\s*([0-9]+)")
        delay_raw = find_in(section, r"past\s*delivery\s*delay\s*:\s*([^\n\r]+)")

        offer = {"offer_id": offer_id}
        if price_raw:
            offer["price"] = _to_number(price_raw)
        if lead_raw:
            offer["lead_time"] = _to_int_from_any(lead_raw)
        if rating_raw:
            offer["supplier_rating"] = float(rating_raw)
        if defect_raw:
            offer["defect_rate"] = float(defect_raw)
        if esg_raw:
            offer["ESG_score"] = int(esg_raw)
        if delay_raw:
            offer["past_delivery_delay"] = _to_int_from_any(delay_raw)

        key_count = sum(k in offer for k in ["price", "lead_time", "supplier_rating", "defect_rate"])
        if key_count >= 2:
            offers.append(offer)

    return offers


def parse_offers_from_csv_bytes(data: bytes) -> List[Dict[str, Any]]:
    """
    CSV must have columns:
      offer_id (optional), price, lead_time, supplier_rating, defect_rate, ESG_score, past_delivery_delay
    """
    txt = _safe_decode(data)
    reader = csv.DictReader(io.StringIO(txt))
    offers = []
    i = 0
    for row in reader:
        i += 1
        offers.append(
            {
                "offer_id": (row.get("offer_id") or f"offer_{i}").strip(),
                "price": float(row["price"]),
                "lead_time": int(float(row["lead_time"])),
                "supplier_rating": float(row["supplier_rating"]),
                "defect_rate": float(row["defect_rate"]),
                "ESG_score": int(float(row["ESG_score"])),
                "past_delivery_delay": int(float(row["past_delivery_delay"])),
            }
        )
    return offers


async def convert_files_to_request_json(files: List[UploadFile]) -> Dict[str, Any]:
    """
    Master converter:
    - Reads all files
    - Extracts policy/offers from JSON if present
    - Otherwise tries CSV->offers and PDF/DOCX/TXT->text->offers

    Returns:
      { "policy": policy|None, "offers": [...], "source_evidence": {...} }
    """
    policy: Dict[str, Any] | None = None
    offers: List[Dict[str, Any]] = []
    evidence: Dict[str, Any] = {"files_used": [], "notes": []}

    for f in files:
        ext = _ext(f.filename)
        evidence["files_used"].append({"filename": f.filename, "ext": ext, "content_type": f.content_type})
        data = await f.read()

        # JSON
        if ext == ".json":
            try:
                obj = try_parse_json_bytes(data)
            except Exception as e:
                evidence["notes"].append(f"JSON parse failed for {f.filename}: {e}")
                continue

            if isinstance(obj, dict) and "policy" in obj and "offers" in obj:
                policy = obj["policy"]
                if isinstance(obj["offers"], list):
                    offers.extend(obj["offers"])
                continue

            if isinstance(obj, dict) and ("max_budget" in obj or "pass_threshold" in obj):
                policy = obj
                continue

            if isinstance(obj, list):
                offers.extend(obj)
                continue

            evidence["notes"].append(f"JSON file {f.filename} had unknown structure.")
            continue

        # CSV -> offers
        if ext == ".csv":
            try:
                offers.extend(parse_offers_from_csv_bytes(data))
            except Exception as e:
                evidence["notes"].append(f"CSV parse failed for {f.filename}: {e}")
            continue

        # TXT/PDF/DOCX -> text -> offers
        text = ""
        try:
            if ext == ".txt":
                text = _safe_decode(data)
            elif ext == ".pdf":
                doc = pymupdf.open(stream=data, filetype="pdf")
                text = "\n".join(page.get_text("text") for page in doc)
            elif ext == ".docx":
                doc = Document(io.BytesIO(data))
                text = "\n".join(p.text for p in doc.paragraphs if p.text)
        except Exception as e:
            evidence["notes"].append(f"Text extraction failed for {f.filename}: {e}")
            text = ""

        if text.strip():
            extracted = parse_offers_from_text(text)
            if extracted:
                offers.extend(extracted)
            else:
                evidence["notes"].append(f"No offers detected in text of {f.filename}.")

    # De-dup by offer_id
    dedup = {}
    for o in offers:
        oid = o.get("offer_id")
        if oid:
            dedup[oid] = o
    offers = list(dedup.values())

    return {"policy": policy, "offers": offers, "source_evidence": evidence}
