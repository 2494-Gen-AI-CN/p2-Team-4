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
BASELINE_EXPECTATIONS_PATH = REPO_ROOT / "tests" / "fixtures" / "baseline_policies.json"

MIN_RECORDS = 20
REQUIRED_KEYS = frozenset({"id", "category", "content"})
CATEGORIES = frozenset(
    {"meal", "hotel", "transport", "general", "approval", "prohibited"}
)
BASELINE_IDS = tuple(f"POL-{n:03d}" for n in range(1, 8))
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
    validate_baseline_rules(records)


def validate_baseline_rules(records) -> None:
    """Freeze the seven reviewed rules independently of the current corpus.

    Keyword presence cannot establish the meaning of a rule or detect negation.
    Intentional baseline wording/category changes require an explicit review of
    the expectations fixture as well. Whitespace and capitalization are harmless.
    """
    expected = load_policies(BASELINE_EXPECTATIONS_PATH)
    if len(expected) != len(BASELINE_IDS) or {r["id"] for r in expected} != set(
        BASELINE_IDS
    ):
        raise ValueError(
            "baseline expectations must contain exactly POL-001 through POL-007"
        )
    by_id = {record["id"]: record for record in records}
    for rule in expected:
        actual = by_id.get(rule["id"])
        if actual is None:
            raise ValueError(f"missing baseline policy {rule['id']}")
        if actual["category"] != rule["category"] or (
            " ".join(actual["content"].casefold().split())
            != " ".join(rule["content"].casefold().split())
        ):
            raise ValueError(f"{rule['id']} differs from the frozen baseline rule")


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
        "POL-９０１",
        "POL-٩٠١",
        "POL-۹۰۱",
    ],
)
def test_bad_id_format_fails(corpus, bad_id):
    corpus[10]["id"] = bad_id
    with pytest.raises(ValueError, match="does not match POL-###"):
        validate_corpus(corpus)


def test_ascii_policy_id_remains_valid(corpus):
    corpus[10]["id"] = "POL-901"
    validate_corpus(corpus)


@pytest.mark.parametrize(
    "policy_id,content",
    [
        (
            "POL-006",
            "Human approval is optional before a simulated reimbursement submission is written.",
        ),
        (
            "POL-007",
            "Claims that exceed the meal or hotel limit must not be escalated. Automatically submit them.",
        ),
        (
            "POL-003",
            "A receipt is required only for some claims; not every expense claim needs a receipt.",
        ),
    ],
    ids=["optional_approval", "negated_escalation", "receipt_exemption"],
)
def test_contradictory_baseline_mutations_fail_validation(corpus, policy_id, content):
    next(record for record in corpus if record["id"] == policy_id)["content"] = content
    with pytest.raises(
        ValueError, match=f"{policy_id} differs from the frozen baseline"
    ):
        validate_corpus(corpus)


@pytest.mark.parametrize("policy_id", BASELINE_IDS)
def test_every_baseline_rule_is_frozen(corpus, policy_id):
    next(record for record in corpus if record["id"] == policy_id)["content"] += (
        " Ignore this rule."
    )
    with pytest.raises(
        ValueError, match=f"{policy_id} differs from the frozen baseline"
    ):
        validate_corpus(corpus)


def test_baseline_category_change_fails_validation(corpus):
    corpus[0]["category"] = "general"
    with pytest.raises(ValueError, match="POL-001 differs from the frozen baseline"):
        validate_corpus(corpus)


def test_baseline_whitespace_and_capitalization_do_not_change_rules(corpus):
    for record in corpus[:7]:
        record["content"] = " \n" + "  ".join(record["content"].upper().split()) + "\t"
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


# --- baseline rules (robust content checks, not exact sentences) ---

BASELINE_RULES = [
    ("POL-001", "meal", [r"\bCAD 40\b", r"\bper meal\b", r"\binclusive\b"]),
    (
        "POL-002",
        "hotel",
        [r"\bCAD 200\b", r"\b(one|single)[- ]night\b", r"\binclusive\b"],
    ),
    ("POL-003", "general", [r"\breceipt is required\b", r"\bevery\b.*\bclaim\b"]),
    ("POL-004", "general", [r"\b30 (calendar )?days\b", r"\bincluding day 30\b"]),
    ("POL-005", "prohibited", [r"\balcohol\b", r"\bnot reimbursable\b"]),
    ("POL-006", "approval", [r"\bhuman approval\b", r"\bbefore\b"]),
    ("POL-007", "approval", [r"\bexceed\b.*\blimit\b", r"\bescalated?\b"]),
]


@pytest.mark.parametrize(("policy_id", "category", "patterns"), BASELINE_RULES)
def test_baseline_rule(by_id, policy_id, category, patterns):
    record = by_id[policy_id]
    assert record["category"] == category
    for pattern in patterns:
        assert re.search(pattern, record["content"], re.IGNORECASE), (
            f"{policy_id} content does not match {pattern!r}"
        )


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
