"""Unicode-aware lexical tokenizer for BM25 policy search preserving identifiers, money, dates & negations."""

import re
import unicodedata
from typing import List, Set

# Strictly minimal function words excluded from BM25 term matching;
# negation words ('not', 'never', 'cannot', 'no', 'without', 'prohibited') are INTENTIONALLY PRESERVED.
LEXICAL_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "for", "from", "had", "has", "have", "he", "her", "hers", "his", "i",
    "in", "into", "is", "it", "its", "of", "on", "or", "our", "shall",
    "she", "that", "the", "their", "them", "these", "they", "this",
    "those", "to", "was", "were", "which", "who", "whom", "with",
}

POLICY_CODE_RE = re.compile(r"\bPOL-[A-Z]{2,5}-\d{3}\b", re.IGNORECASE)
# Captures dollar amounts ($50, $2,500.00), percentages (90%), times (9:30), hyphenated words, or alphanumerics
TOKEN_PATTERN = re.compile(
    r"(?:\$\d+(?:,\d{3})*(?:\.\d+)?|\b\d+(?:\.\d+)?%|\b\d{1,2}:\d{2}\b|\b[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*\b)"
)


def tokenize_lexical(text: str, remove_stopwords: bool = True) -> List[str]:
    """
    Tokenize Nexora policy text and queries conservatively:
    - Applies NFC Unicode normalization and lowercase folding for case-insensitive matching.
    - Preserves full Policy IDs (e.g. 'pol-hr-001') AND adds split parts so exact code hits rank sharply.
    - Preserves normalized monetary numbers ('$75' -> '$75' and '75'), percentages ('90%' and '90'),
      negations ('not', 'never', 'cannot', 'prohibited'), dates, and compound words ('90-day' -> '90-day', '90', 'day').
    """
    if not text or not isinstance(text, str):
        return []
    norm = unicodedata.normalize("NFC", text).lower()

    tokens: List[str] = []
    # Emit exact policy identifiers verbatim first for strong exact matching
    for pid in POLICY_CODE_RE.findall(norm):
        tokens.append(pid)

    for raw in TOKEN_PATTERN.findall(norm):
        tok = raw.strip()
        if not tok:
            continue
        if remove_stopwords and tok in LEXICAL_STOPWORDS:
            continue
        tokens.append(tok)

        # Also emit stripped numeric variants so '$75' matches '75 USD' and '90-day' matches '90 calendar days'
        if tok.startswith("$"):
            plain = tok[1:].replace(",", "")
            if plain:
                tokens.append(plain)
        elif tok.endswith("%"):
            plain = tok[:-1]
            if plain:
                tokens.append(plain)
        elif "-" in tok:
            for part in tok.split("-"):
                if part and (not remove_stopwords or part not in LEXICAL_STOPWORDS):
                    tokens.append(part)

    return tokens

