"""Output guardrail (Part D task 5): mask personal data and strip unapproved links from responses."""
import re
from urllib.parse import urlparse

# Links to these domains (and their sub-domains) may stay in a response.
ALLOWED_DOMAINS = {"zomato.com"}

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD = re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b")                     # 16 digits, optional spaces / dashes
PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)")  # Indian 10-digit mobile
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>\"')]*[^\s<>\"').,;:!?]", re.I)  # no trailing punctuation


def _allowed(url: str) -> bool:
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text: str) -> dict:
    """Return {'text': cleaned text, 'masked': [...], 'removed_links': [...]}."""
    masked, removed = [], []

    def drop_link(m):
        if _allowed(m.group(0)):
            return m.group(0)
        removed.append(m.group(0))
        return "[link removed]"

    out = URL.sub(drop_link, text)            # links first, so emails inside URLs are not half-masked
    for pattern, tag in [(EMAIL, "[email masked]"), (CARD, "[card number masked]"), (PHONE, "[phone masked]")]:
        found = pattern.findall(out)
        if found:
            masked += [tag] * len(found)
            out = pattern.sub(tag, out)
    return {"text": out, "masked": masked, "removed_links": removed}
