"""Shared email/phone boundary for future model, history, and audit adapters.

Recognizes ten-digit North American numbers with optional 1 country code.
Seven-digit local numbers, extensions, and international numbers are outside
this detector's scope. Numeric substrings embedded in longer tokens are left
alone. This is deterministic redaction, not a complete PII detector.
"""

import re

_EMAIL = re.compile(r"(?<![\w.+-])[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+")
# Horizontal Unicode whitespace includes tabs and nonbreaking spaces without
# joining unrelated numbers across lines. Delimiters may have surrounding space.
_HSPACE = r"[^\S\r\n]"
_SEPARATOR = rf"{_HSPACE}*(?:[.-]{_HSPACE}*)?"
_PHONE = re.compile(
    rf"(?<![\w+])(?:\+?1{_SEPARATOR})?"
    rf"(?:\([2-9][0-9]{{2}}\)|[2-9][0-9]{{2}}){_SEPARATOR}"
    rf"[2-9][0-9]{{2}}{_SEPARATOR}[0-9]{{4}}(?!\w)"
)


def mask_pii(text: str) -> str:
    """Redact supported email/phone formats before storing or sending text.

    Future worker/graph/audit code must call this at its own text boundaries,
    including model-returned free text. No raw text is logged here.
    """
    return _PHONE.sub("[PHONE]", _EMAIL.sub("[EMAIL]", text))
