import csv
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]
CLAIMS_PATH = ROOT / "data" / "claims.csv"
SUBMISSIONS_PATH = ROOT / "runtime" / "submissions.jsonl"
FIELDS = ["claim_id", "category", "amount", "receipt_present", "days_since_expense"]
CATEGORIES = {"meal", "hotel", "transport", "alcohol"}
# All Streamlit sessions in this process share the same small CSV and ledger.
CLAIM_WRITE_LOCK = Lock()


class ToolDataError(ValueError):
    """A malformed local record that the graph can catch and escalate."""


def _parse_amount(value):
    """Keep the graph's float interface only for amounts that preserve CAD cents."""
    # Decimal silently removes even misplaced underscores in numeric strings.
    if "_" in value:
        raise ValueError("Unexpected separator in CAD amount")
    try:
        exact = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("Invalid CAD amount") from exc
    if not exact.is_finite() or exact < 0:
        raise ValueError("Expected a finite, nonnegative amount")

    amount = float(exact)
    # Check both the graph's numeric round trip and the UI's two-decimal display.
    if (
        not math.isfinite(amount)
        or Decimal(str(amount)) != exact
        or Decimal(format(amount, ".2f")) != exact
    ):
        raise ValueError("Amount cannot be represented at CAD cent precision")
    return amount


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
                amount = _parse_amount(row["amount"])
                receipt = row["receipt_present"].strip().lower()
                # int() accepts Python numeric separators such as "1_0".
                if "_" in row["days_since_expense"]:
                    raise ValueError("Invalid expense age")
                days = int(row["days_since_expense"])
                if (
                    not re.fullmatch(r"EXP[0-9]{3}", record_id)
                    or record_id in claims
                    or category not in CATEGORIES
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
                raise ToolDataError(
                    f"Invalid claim data at CSV line {reader.line_num}."
                ) from exc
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
                if (
                    row["status"] != "completed"
                    or not re.fullmatch(r"EXP[0-9]{3}", row["claim_id"])
                    or row["action_id"] in action_ids
                    or row["claim_id"] in claim_ids
                ):
                    raise ValueError("Invalid or duplicate submission")
                action_ids.add(row["action_id"])
                claim_ids.add(row["claim_id"])
                rows.append(row)
            except (ValueError, TypeError) as exc:
                raise ToolDataError("Invalid local submission file.") from exc
    return rows


def _save_submissions(path, rows, *, claims_path, approved_claim):
    """Stage the ledger and discard it if the claim changed during preparation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as file:
            temp_path = Path(file.name)
            for row in rows:
                file.write(json.dumps(row) + "\n")
        current = lookup_claim(approved_claim["claim_id"], claims_path=claims_path)
        if current != approved_claim:
            return False
        os.replace(temp_path, path)
        return True
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _valid_snapshot(snapshot):
    # Python considers True == 1. Check the types before comparing claim values.
    return (
        snapshot.keys() == set(FIELDS)
        and type(snapshot["claim_id"]) is str
        and type(snapshot["category"]) is str
        and type(snapshot["amount"]) in (int, float)
        and type(snapshot["receipt_present"]) is bool
        and type(snapshot["days_since_expense"]) is int
    )


def submit_claim(
    claim_id,
    action_id,
    approved=False,
    *,
    approved_claim=None,
    claims_path=None,
    submissions_path=None,
):
    """Require the graph's approved facts for each new simulated submission."""

    def result(status, message):
        return {"status": status, "action_id": action_id, "message": message}

    if approved is not True:
        return result("rejected", "Human approval is required. Nothing submitted.")
    if not isinstance(action_id, str) or not action_id.strip():
        return result("escalated", "Invalid action ID. Nothing submitted.")
    path = Path(submissions_path) if submissions_path is not None else SUBMISSIONS_PATH
    success_message = "Simulated reimbursement submission saved. No real payment made."
    changed_message = (
        "Claim missing or changed. Review the claim and obtain new approval."
    )
    # Copy before waiting for another writer. All five facts are scalar values.
    snapshot = approved_claim.copy() if isinstance(approved_claim, dict) else {}
    with CLAIM_WRITE_LOCK:
        rows = _read_submissions(path)
        for row in rows:
            if row["action_id"] == action_id:
                if row["claim_id"] != claim_id:
                    return result(
                        "rejected", "Action ID already belongs to another claim."
                    )
                return result("completed", success_message)
        if any(row["claim_id"] == claim_id for row in rows):
            return result("rejected", "Claim already submitted. No duplicate created.")

        if not _valid_snapshot(snapshot):
            return result("escalated", "A complete approved claim is required.")
        if lookup_claim(claim_id, claims_path=claims_path) != snapshot:
            return result("escalated", changed_message)

        rows.append(
            {
                "claim_id": claim_id,
                "action_id": action_id,
                "status": "completed",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
        if not _save_submissions(
            path, rows, claims_path=claims_path, approved_claim=snapshot
        ):
            return result("escalated", changed_message)
        return result("completed", success_message)
