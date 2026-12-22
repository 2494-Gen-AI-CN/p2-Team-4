"""EXP-01 policy corpus validation; standard library and pytest only, fictional data only.

The real corpus must pass `validate_corpus`, and broken in-memory copies must fail it.
"""

import copy
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
POLICIES_PATH = REPO_ROOT / "data" / "policies.json"
POLICIES_DOC_PATH = REPO_ROOT / "docs" / "policies.md"
RETRIEVAL_QUESTIONS_PATH = REPO_ROOT / "tests" / "fixtures" / "retrieval_questions.json"

MIN_RECORDS = 20
REQUIRED_KEYS = frozenset({"id", "category", "content"})
CATEGORIES = frozenset(
    {"meal", "hotel", "transport", "general", "approval", "prohibited"}
)
BASELINE_IDS = tuple(f"POL-{n:03d}" for n in range(1, 8))
# [0-9], not \d: \d also matches Unicode digits, which EXP-02's ingestion rejects.
ID_PATTERN = re.compile(r"^POL-[0-9]{3}$")
POLICY_REF_PATTERN = re.compile(r"POL-[0-9]{3}")
ALLOWED_CAD_AMOUNTS = {"40", "200"}
ALLOWED_NUMBERS = {"30", "40", "200"}
CAD_AMOUNT_PATTERN = re.compile(
    r"(?:CAD|\$)\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*(?:CAD|\$)"
)
NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_PATTERN = re.compile(r"\+?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{3}[\s.-]\d{4}")


def load_policies(path: Path) -> list:
    """Parse the corpus file; invalid JSON raises json.JSONDecodeError (a ValueError)."""
    return json.loads(path.read_text(encoding="utf-8"))


def validate_corpus(records) -> None:
    """Raise ValueError naming the first problem found; return None for a valid corpus."""
    if not isinstance(records, list):
        raise ValueError(f"corpus must be a JSON array, got {type(records).__name__}")
    if len(records) < MIN_RECORDS:
        raise ValueError(
            f"corpus has {len(records)} records; at least {MIN_RECORDS} required"
        )

    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(
                f"record {index} must be an object, got {type(record).__name__}"
            )
        keys = set(record)
        if keys != REQUIRED_KEYS:
            missing = sorted(REQUIRED_KEYS - keys)
            extra = sorted(keys - REQUIRED_KEYS)
            raise ValueError(
                f"record {index} keys wrong: missing={missing} extra={extra}"
            )
        for key in sorted(REQUIRED_KEYS):
            value = record[key]
            if not isinstance(value, str):
                raise ValueError(f"record {index} field {key!r} must be a string")
            if not value.strip():
                raise ValueError(f"record {index} field {key!r} is blank")
        policy_id = record["id"]
        if not ID_PATTERN.fullmatch(policy_id):
            raise ValueError(f"record {index} id {policy_id!r} does not match POL-###")
        if policy_id in seen:
            raise ValueError(f"duplicate id {policy_id}")
        seen.add(policy_id)
        if record["category"] not in CATEGORIES:
            raise ValueError(f"{policy_id} has invalid category {record['category']!r}")

    missing_baseline = [pid for pid in BASELINE_IDS if pid not in seen]
    if missing_baseline:
        raise ValueError(f"missing baseline policies: {missing_baseline}")


@pytest.fixture(scope="module")
def real_corpus() -> list:
    return load_policies(POLICIES_PATH)


@pytest.fixture
def corpus(real_corpus) -> list:
    """A private copy each test may mutate."""
    return copy.deepcopy(real_corpus)


@pytest.fixture(scope="module")
def by_id(real_corpus) -> dict:
    return {record["id"]: record for record in real_corpus}


# --- the real corpus is valid ---


def test_real_corpus_is_valid(real_corpus):
    validate_corpus(real_corpus)


def test_real_corpus_meets_minimum_count(real_corpus):
    assert len(real_corpus) >= MIN_RECORDS


# --- broken copies must fail ---


def test_duplicate_id_fails(corpus):
    corpus[1]["id"] = corpus[0]["id"]
    with pytest.raises(ValueError, match="duplicate id POL-001"):
        validate_corpus(corpus)


@pytest.mark.parametrize("key", sorted(REQUIRED_KEYS))
def test_missing_field_fails(corpus, key):
    del corpus[10][key]
    with pytest.raises(ValueError, match=rf"missing=\['{key}'\]"):
        validate_corpus(corpus)


@pytest.mark.parametrize("key", sorted(REQUIRED_KEYS))
@pytest.mark.parametrize("blank", ["", "   ", "\n\t"])
def test_blank_field_fails(corpus, key, blank):
    corpus[10][key] = blank
    with pytest.raises(ValueError, match=f"field '{key}' is blank"):
        validate_corpus(corpus)


@pytest.mark.parametrize("value", [None, 7, ["POL-011"]])
def test_non_string_field_fails(corpus, value):
    corpus[10]["content"] = value
    with pytest.raises(ValueError, match="field 'content' must be a string"):
        validate_corpus(corpus)


def test_extra_field_fails(corpus):
    corpus[10]["score"] = "0.9"
    with pytest.raises(ValueError, match=r"extra=\['score'\]"):
        validate_corpus(corpus)


def test_non_object_record_fails(corpus):
    corpus[10] = "POL-011"
    with pytest.raises(ValueError, match="record 10 must be an object"):
        validate_corpus(corpus)


@pytest.mark.parametrize(
    "bad_id",
    [
        "POL-1",
        "POL-0011",
        "pol-011",
        "POL_011",
        " POL-011",
        "POL-\uff19\uff10\uff11",
        "POL-\u0669\u0660\u0661",
    ],
    ids=["short", "long", "lowercase", "underscore", "leading_space",
         "full_width_digits", "arabic_indic_digits"],
)  # fmt: skip
def test_bad_id_format_fails(corpus, bad_id):
    corpus[10]["id"] = bad_id
    with pytest.raises(ValueError, match="does not match POL-###"):
        validate_corpus(corpus)


@pytest.mark.parametrize("bad_category", ["alcohol", "Meal", "travel"])
def test_bad_category_fails(corpus, bad_category):
    corpus[10]["category"] = bad_category
    with pytest.raises(ValueError, match="invalid category"):
        validate_corpus(corpus)


def test_not_a_list_fails(corpus):
    with pytest.raises(ValueError, match="must be a JSON array, got dict"):
        validate_corpus({"policies": corpus})


def test_too_few_records_fails(corpus):
    with pytest.raises(ValueError, match="at least 20 required"):
        validate_corpus(corpus[: MIN_RECORDS - 1])


def test_invalid_json_fails(tmp_path):
    broken = tmp_path / "policies.json"
    broken.write_text('[{"id": "POL-001", "category": "meal",', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_policies(broken)


@pytest.mark.parametrize("removed_id", BASELINE_IDS)
def test_missing_baseline_policy_fails(corpus, removed_id):
    remaining = [record for record in corpus if record["id"] != removed_id]
    assert len(remaining) == len(corpus) - 1
    with pytest.raises(
        ValueError, match=f"missing baseline policies: \\['{removed_id}'\\]"
    ):
        validate_corpus(remaining)


# --- baseline rules (exact reviewed text) ---

# Reviewed category and wording of the frozen rules. Keyword checks missed changes such as
# "optional" approval, so any edit to these policies must also be made here on purpose.
BASELINE_POLICIES = {
    "POL-001": (
        "meal",
        "Meal expenses have a maximum reimbursable amount of CAD 40 per meal, "
        "inclusive of the limit. A meal costing more than CAD 40 must be escalated "
        "for manual review. A receipt is required and eligible claims still require"
        " human approval.",
    ),
    "POL-002": (
        "hotel",
        "Hotel expenses are limited to a single-night stay in this prototype. The "
        "maximum amount for one night is CAD 200, inclusive. Amounts above CAD 200 "
        "are escalated for manual review. A receipt is required.",
    ),
    "POL-003": (
        "general",
        "A receipt is required for every expense claim, regardless of category or "
        "amount. If a receipt is missing, escalate the claim for manual review; do "
        "not submit it automatically.",
    ),
    "POL-004": (
        "general",
        "An expense claim must be submitted within 30 calendar days of the expense,"
        " including day 30. A claim older than 30 days is escalated. Negative days "
        "are invalid.",
    ),
    "POL-005": (
        "prohibited",
        "Alcohol purchases are not reimbursable. Reject claims in the alcohol "
        "category and do not create a reimbursement submission for them.",
    ),
    "POL-006": (
        "approval",
        "All eligible reimbursement submissions require explicit human approval "
        "before the simulated submission is written. An eligible or reviewed claim "
        "is not yet approved. Human rejection stops the workflow without a write.",
    ),
    "POL-007": (
        "approval",
        "Claims that exceed an applicable meal or hotel expense limit must be "
        "escalated for manual review. The assistant must not automatically submit "
        "an over-limit claim, even if a receipt is present.",
    ),
}


def validate_baseline(records) -> None:
    """Raise ValueError naming the first baseline policy that differs from the review."""
    by_policy_id = {record["id"]: record for record in records}
    for policy_id, (category, content) in BASELINE_POLICIES.items():
        record = by_policy_id[policy_id]
        if record["category"] != category:
            raise ValueError(f"{policy_id} category differs from the reviewed baseline")
        if record["content"] != content:
            raise ValueError(f"{policy_id} text differs from the reviewed baseline")


def test_every_baseline_policy_is_pinned():
    assert tuple(BASELINE_POLICIES) == BASELINE_IDS


@pytest.mark.parametrize("policy_id", BASELINE_IDS)
def test_baseline_rule(by_id, policy_id):
    record = by_id[policy_id]
    assert (record["category"], record["content"]) == BASELINE_POLICIES[policy_id]


def test_real_corpus_matches_the_baseline(real_corpus):
    validate_baseline(real_corpus)


@pytest.mark.parametrize(
    ("policy_id", "reviewed", "changed"),
    [
        (
            "POL-003",
            "for every expense claim, regardless of category or amount",
            "for every hotel expense claim",
        ),
        (
            "POL-004",
            "A claim older than 30 days is escalated",
            "A claim older than 30 days is still eligible",
        ),
        (
            "POL-006",
            "require explicit human approval before",
            "may optionally receive human approval before",
        ),
        (
            "POL-007",
            "must be escalated for manual review",
            "must not be escalated for manual review",
        ),
    ],
    ids=["receipt_only_for_some", "late_claim_allowed", "approval_optional",
         "over_limit_not_escalated"],
)  # fmt: skip
def test_changed_baseline_rule_fails(corpus, policy_id, reviewed, changed):
    """Each change keeps the old keywords, so only the exact text catches it."""
    record = next(record for record in corpus if record["id"] == policy_id)
    assert reviewed in record["content"]
    record["content"] = record["content"].replace(reviewed, changed)
    validate_corpus(corpus)
    with pytest.raises(ValueError, match=f"{policy_id} text differs"):
        validate_baseline(corpus)


# --- consistency across the whole corpus ---


def test_only_baseline_cad_amounts_appear(real_corpus):
    for record in real_corpus:
        for match in CAD_AMOUNT_PATTERN.finditer(record["content"]):
            amount = match.group(1) or match.group(2)
            assert amount in ALLOWED_CAD_AMOUNTS, (
                f"{record['id']} adds CAD amount {amount}"
            )


def test_no_new_numbers_appear(real_corpus):
    """Catches limits written without a currency too, e.g. '50 km' or '3 nights'."""
    for record in real_corpus:
        for number in NUMBER_PATTERN.findall(record["content"]):
            assert number in ALLOWED_NUMBERS, f"{record['id']} adds number {number}"


def test_policy_text_has_no_policy_id_references(real_corpus):
    """An inline ID could be echoed by the model and then fail citation checks."""
    for record in real_corpus:
        found = POLICY_REF_PATTERN.findall(record["content"])
        assert not found, f"{record['id']} content references {found}"


@pytest.mark.parametrize("policy_id", ["POL-008", "POL-009"])
def test_transport_policies_require_a_receipt(by_id, policy_id):
    """Extra rules must not loosen the every-claim receipt rule."""
    content = by_id[policy_id]["content"]
    assert re.search(r"\breceipt is required\b", content, re.IGNORECASE)
    assert not re.search(r"\breceipt or\b", content, re.IGNORECASE)


def test_currency_policy_states_cad(by_id):
    assert re.search(r"\bCAD\b", by_id["POL-011"]["content"])
    assert re.search(r"canadian dollars", by_id["POL-011"]["content"], re.IGNORECASE)


@pytest.mark.parametrize("policy_id", ["POL-002", "POL-016"])
def test_hotel_policies_state_one_night(by_id, policy_id):
    assert by_id[policy_id]["category"] == "hotel"
    assert re.search(
        r"\b(one|single)[- ]night\b", by_id[policy_id]["content"], re.IGNORECASE
    )


def test_every_hotel_policy_states_one_night(real_corpus):
    for record in real_corpus:
        if record["category"] == "hotel":
            assert re.search(
                r"\b(one|single)[- ]night\b", record["content"], re.IGNORECASE
            ), record["id"]


def test_no_contact_details_in_content(real_corpus):
    for record in real_corpus:
        content = record["content"]
        assert not EMAIL_PATTERN.search(content), (
            f"{record['id']} contains an email address"
        )
        assert not PHONE_PATTERN.search(content), (
            f"{record['id']} contains a phone number"
        )


def test_contact_patterns_detect_samples():
    """Guard the PII regexes themselves so the check above cannot pass vacuously."""
    assert EMAIL_PATTERN.search("write to pat.example@example.test")
    for phone in ["555-0142", "(555) 010-0142", "+1 555 010 0142", "555.010.0142"]:
        assert PHONE_PATTERN.search(phone), phone
    assert not PHONE_PATTERN.search("POL-024 CAD 200 within 30 days")


def test_retrieval_fixture_sources_exist(by_id):
    questions = json.loads(RETRIEVAL_QUESTIONS_PATH.read_text(encoding="utf-8"))
    for question in questions:
        for source_id in question["expected_source_ids"]:
            assert source_id in by_id, f"{question['id']} cites unknown {source_id}"


# --- docs/policies.md provenance and examples ---


@pytest.fixture(scope="module")
def policies_doc() -> str:
    return POLICIES_DOC_PATH.read_text(encoding="utf-8")


def test_doc_lists_at_least_five_example_questions(policies_doc):
    examples = re.findall(r"^- .+\?\s*→\s*POL-[0-9]{3}", policies_doc, re.MULTILINE)
    assert len(examples) >= 5


def test_doc_policy_ids_exist(policies_doc, by_id):
    mentioned = set(POLICY_REF_PATTERN.findall(policies_doc))
    assert mentioned
    assert mentioned <= set(by_id), (
        f"unknown IDs in docs: {sorted(mentioned - set(by_id))}"
    )


def test_doc_states_content_is_fictional(policies_doc):
    assert re.search(r"\bfictional\b", policies_doc, re.IGNORECASE)
