"""Use only reserved example domains and fictional 555-01xx numbers."""

import json
from pathlib import Path

import pytest

from src.privacy import mask_pii


@pytest.mark.parametrize(
    "email", ["qa@example.invalid", "John.Doe+test@Example.invalid"]
)
def test_email(email):
    assert mask_pii(f"Email {email} about EXP001.") == "Email [EMAIL] about EXP001."


@pytest.mark.parametrize(
    "phone",
    [
        "416-555-0100",
        "(416) 555-0100",
        "416.555.0100",
        "416 555 0100",
        "+1 416 555 0100",
        "1-416-555-0100",
        "+1 (416) 555-0100",
        "4165550100",
        "14165550100",
        "(416)555-0100",
        "(416)  555-0100",
        "+1\t416\t555\t0100",
        "+1  (416)  555 - 0100",
        "416\u00a0555\u00a00100",
    ],
)
def test_phone(phone):
    assert mask_pii(f"Call {phone} about EXP001.") == "Call [PHONE] about EXP001."


@pytest.mark.parametrize(
    "text",
    [
        "Show EXP001 for CAD 35.",
        "[EMAIL] [PHONE]",
        "",
        "POL-001 EXP999",
        "123416555010012",
        "ref4165550100X",
        "Call 555-0100",
    ],
)
def test_ordinary_or_out_of_scope_text(text):
    assert mask_pii(text) == text


def test_multiple_and_idempotence():
    text = "qa@example.invalid, a+b@example.invalid, +1 (416) 555-0100, 416.555.0101"
    masked = mask_pii(text)
    assert masked == "[EMAIL], [EMAIL], [PHONE], [PHONE]"
    assert mask_pii(masked) == masked


@pytest.mark.parametrize(
    "case",
    json.loads(
        (Path(__file__).parent / "fixtures/privacy_cases.json").read_text(
            encoding="utf-8"
        )
    ),
)
def test_shared_fixtures(case):
    assert mask_pii(case["input"]) == case["expected"]
