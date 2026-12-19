import csv
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLAIMS_PATH = ROOT / "data" / "claims.csv"
SUBMISSIONS_PATH = ROOT / "runtime" / "submissions.jsonl"
FIELDS = ["claim_id", "category", "amount", "receipt_present", "days_since_expense"]
CATEGORIES = {"meal", "hotel", "transport", "alcohol"}


class ToolDataError(ValueError):
    """A malformed local record that the graph can catch and escalate."""


def lookup_claim(claim_id, *, claims_path=None):
    """Read a claim without changing the CSV; return a typed dict or None."""
    path = Path(claims_path) if claims_path is not None else CLAIMS_PATH
    claims = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != FIELDS:
            raise ToolDataError("Invalid claim CSV columns.")
        for row in reader:
            try:
                if None in row or any(row[key] is None for key in FIELDS):
                    raise ValueError("Missing or extra fields")
                record_id = row["claim_id"]
                category = row["category"]
                amount = float(row["amount"])
                receipt = row["receipt_present"].strip().lower()
                days = int(row["days_since_expense"])
                if (
                    not re.fullmatch(r"EXP[0-9]{3}", record_id)
                    or record_id in claims
                    or category not in CATEGORIES
                    or not math.isfinite(amount)
                    or amount < 0
                    or receipt not in {"true", "false"}
                    or days < 0
                ):
                    raise ValueError("Invalid or duplicate claim")
                claims[record_id] = {
                    "claim_id": record_id,
                    "category": category,
                    "amount": amount,
                    "receipt_present": receipt == "true",
                    "days_since_expense": days,
                }
            except (ValueError, TypeError, KeyError) as exc:
                raise ToolDataError(f"Invalid claim data at CSV line {reader.line_num}.") from exc
    if not isinstance(claim_id, str):
        return None
    return claims.get(claim_id)


def _read_submissions(path):
    if not path.exists():
        return []
    rows = []
    action_ids = set()
    claim_ids = set()
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not all(
                    isinstance(row.get(key), str) and row[key]
                    for key in ("claim_id", "action_id", "status", "timestamp")
                ):
                    raise ValueError("Invalid submission")
                if (row["status"] != "completed"
                    or not re.fullmatch(r"EXP[0-9]{3}", row["claim_id"])
                    or row["action_id"] in action_ids
                    or row["claim_id"] in claim_ids):
                    raise ValueError("Invalid or duplicate submission")
                action_ids.add(row["action_id"])
                claim_ids.add(row["claim_id"])
                rows.append(row)
            except (ValueError, TypeError) as exc:
                raise ToolDataError("Invalid local submission file.") from exc
    return rows


def _save_submissions(path, rows):
    """Write a temporary file, then replace the original (single process)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temp_path = Path(file.name)
            for row in rows:
                file.write(json.dumps(row) + "\n")
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def submit_claim(claim_id, action_id, approved=False, *, claims_path=None, submissions_path=None):
    """Record a simulated submission only after validated graph approval."""
    def result(status, message):
        return {"status": status, "action_id": action_id, "message": message}

    if approved is not True:
        return result("rejected", "Human approval is required. Nothing submitted.")
    if not isinstance(action_id, str) or not action_id.strip():
        return result("escalated", "Invalid action ID. Nothing submitted.")
    if lookup_claim(claim_id, claims_path=claims_path) is None:
        return result("escalated", "Claim not found. Nothing submitted.")

    path = Path(submissions_path) if submissions_path is not None else SUBMISSIONS_PATH
    rows = _read_submissions(path)
    success_message = "Simulated reimbursement submission saved. No real payment made."
    for row in rows:
        if row["action_id"] == action_id:
            if row["claim_id"] != claim_id:
                return result("rejected", "Action ID already belongs to another claim.")
            return result("completed", success_message)
    if any(row["claim_id"] == claim_id for row in rows):
        return result("rejected", "Claim already submitted. No duplicate created.")

    rows.append({
        "claim_id": claim_id,
        "action_id": action_id,
        "status": "completed",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    _save_submissions(path, rows)
    return result("completed", success_message)
