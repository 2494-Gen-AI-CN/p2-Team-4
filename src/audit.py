import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "runtime" / "audit.jsonl"
ROUTES = {"policy_question", "claim_lookup", "reimbursement_request", "out_of_scope"}
OUTCOMES = {"answered", "completed", "rejected", "escalated", "awaiting_approval"}
FIELDS = {"timestamp", "request_id", "message", "route", "retrieved_ids", "outcome"}


class AuditDataError(ValueError):
    """Invalid audit input or existing log; graph can handle this safely."""


class AuditIOError(OSError):
    """Audit storage failed; graph must not report logging success."""


def mask_pii(text):
    """Defensive demo mask for email, North American phones and common secrets."""
    text = re.sub(r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}", "[EMAIL]", text)
    text = re.sub(r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)", "[PHONE]", text)
    text = re.sub(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", "[SECRET]", text)
    text = re.sub(r"(?i)\b(?:aws_secret_access_key|aws_session_token|api[_ -]?key|password|secret|access[_ -]?token)\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)", "[SECRET]", text)
    text = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+", "[SECRET]", text)
    return text


def _safe_id(value):
    # IDs must remain stable; never redact an ID into a different ID.
    if (not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value)
            or mask_pii(value) != value):
        raise AuditDataError("Invalid or sensitive audit identifier.")
    return value


def _unique_ids(values):
    return list(dict.fromkeys(_safe_id(value) for value in values))


def _validate_route_outcome(route, outcome):
    if not isinstance(route, str) or route not in ROUTES:
        raise AuditDataError("Invalid audit route.")
    if not isinstance(outcome, str) or outcome not in OUTCOMES:
        raise AuditDataError("Invalid audit outcome.")


def _build_record(state, mask):
    try:
        request_id = _safe_id(state["request_id"])
        message = state["masked_message"]
        route, outcome = state["route"], state["outcome"]
        documents = state["documents"]
        _validate_route_outcome(route, outcome)
        if not isinstance(message, str) or not isinstance(documents, list):
            raise AuditDataError("Invalid message or documents.")
        retrieved_ids = _unique_ids(doc["id"] for doc in documents)
        # A caller may supply Person 2's masker; local masking is always applied.
        message = mask(message) if mask is not None else message
        if not isinstance(message, str):
            raise AuditDataError("Invalid masked message.")
        return {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "request_id": request_id,
            "message": mask_pii(message),
            "route": route,
            "retrieved_ids": retrieved_ids,
            "outcome": outcome,
        }
    except (KeyError, TypeError) as exc:
        raise AuditDataError("Incomplete or invalid audit state.") from exc


def _read_records(path):
    records = {}
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if not isinstance(row, dict) or set(row) != FIELDS:
                    raise AuditDataError("Invalid existing audit record.")
                request_id = _safe_id(row["request_id"])
                _validate_route_outcome(row["route"], row["outcome"])
                message, ids = row["message"], row["retrieved_ids"]
                timestamp = datetime.fromisoformat(row["timestamp"])
                if (request_id in records or not isinstance(message, str)
                        or message != mask_pii(message) or not isinstance(ids, list)
                        or ids != _unique_ids(ids) or timestamp.utcoffset() != timezone.utc.utcoffset(None)):
                    raise AuditDataError("Invalid or unsafe existing audit record.")
                records[request_id] = row
    except FileNotFoundError:
        return {}
    except (ValueError, TypeError, KeyError) as exc:
        raise AuditDataError("Existing audit log is malformed or unsafe.") from exc
    return records


def _save_records(path, records):
    """Write a temporary file first, then replace the original atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, prefix=".audit-", delete=False) as file:
            temporary_path = Path(file.name)
            for row in records.values():
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_log(state, *, log_path=None, mask=None):
    """Save one record per request ID; update a pending request on resume.

    Default path: runtime/audit.jsonl. Optional path and masker support tests.
    Uses the graph's internal state (not the UI result). Returns None.
    Designed for the team's local single-process demo, not concurrent writers.
    """
    path = Path(log_path) if log_path is not None else AUDIT_PATH
    record = _build_record(state, mask)
    try:
        records = _read_records(path)
        request_id = record["request_id"]
        previous = records.get(request_id)
        if previous is not None:
            if previous["route"] != record["route"]:
                raise AuditDataError("Request ID already belongs to another route.")
            if previous["outcome"] != "awaiting_approval":
                if record["outcome"] in {previous["outcome"], "awaiting_approval"}:
                    return  # Duplicate or stale replay; keep terminal record.
                raise AuditDataError("Request already has a different final outcome.")
            record["timestamp"] = previous["timestamp"]
            record["message"] = previous["message"]
            record["retrieved_ids"] = list(dict.fromkeys(previous["retrieved_ids"] + record["retrieved_ids"]))
        records[request_id] = record
        _save_records(path, records)
    except OSError as exc:
        raise AuditIOError("Unable to save the audit log.") from exc
