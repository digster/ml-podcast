"""Universal ad/sponsor stripping from podcast episode descriptions.

Uses a layered approach that works for any podcast — no podcast-specific dispatch needed:

Layer 1 — Heuristic block detection:
  Strips labeled blocks (SPONSORS:, TIMESTAMPS:, LINKS MENTIONED:, SOCIALS:, SUPPORT:)
  and common sponsor intro patterns ("brought to you by", "Guests do not pay", etc.)

Layer 2 — Known sponsor patterns:
  Specific regex patterns for common podcast advertisers (DraftKings, Perplexity, etc.)

Layer 3 — Universal cleanup:
  Ad choices trailers, standalone URLs, hashtags, whitespace normalization.
"""

import re

from loguru import logger


# ── Layer 1: Heuristic block detection ──────────────────────────────────

# Labeled section headers — strip from the label to end of description
# Matches labels at start-of-string, after newlines, or after sentence boundaries
_BLOCK_LABELS = re.compile(
    r"(?:SPONSORS?|SUPPORT|TIMESTAMPS?|LINKS?\s*MENTIONED|"
    r"SOCIALS?|FOLLOW\s+(?:ME|US)|CONNECT\s+WITH\s+(?:ME|US)|CHAPTERS?)\s*[:：].*",
    re.DOTALL | re.IGNORECASE,
)

# Sponsor intro patterns — strip from the intro to end of section
_SPONSOR_INTROS = [
    # "This episode is brought to you by..."
    re.compile(
        r"This\s+(?:episode|video|podcast|show)\s+is\s+(?:brought to you|sponsored|powered)\s+by\s+.*",
        re.DOTALL | re.IGNORECASE,
    ),
    # "Guests do not pay to appear..." disclaimers
    re.compile(
        r"Guests?\s+(?:do|does)\s+not\s+pay\s+to\s+appear\b.*",
        re.DOTALL | re.IGNORECASE,
    ),
    # Sponsor call-to-action patterns with URLs
    re.compile(
        r"(?:Get|Visit|Go to|Head (?:over )?to|Check out)\s+(?:a free\s+)?(?:\w+\s+){0,5}(?:at\s+)?https?://\S+.*?(?=\s{2}|\n|Learn more|$)",
        re.DOTALL | re.IGNORECASE,
    ),
]


# ── Layer 2: Known sponsor patterns ─────────────────────────────────────

# Universal ad choices trailer (present on many Spotify-hosted podcasts)
_AD_CHOICES_PATTERN = re.compile(
    r"Learn more about your ad choices\.?\s*(?:Visit\s+)?(?:podcastchoices\.com/adchoices|megaphone\.fm/adchoices)\.?",
    re.IGNORECASE,
)

# Perplexity sponsor block (2025-2026 era) — strip this and everything after
_PERPLEXITY_PATTERN = re.compile(
    r"\s*Perplexity:\s*Download the app.*",
    re.DOTALL | re.IGNORECASE,
)

# Specific sponsor patterns
_SPECIFIC_SPONSORS = [
    # DraftKings blocks (long legal disclaimers)
    re.compile(
        r"Don'?t miss out on all the action.*?DraftKings.*?(?=Learn more|$)",
        re.DOTALL | re.IGNORECASE,
    ),
    re.compile(
        r"Download the DraftKings app today.*?(?=Learn more|$)",
        re.DOTALL | re.IGNORECASE,
    ),
    # GAMBLING PROBLEM disclaimer
    re.compile(
        r"GAMBLING PROBLEM\?.*?(?=Learn more|$)",
        re.DOTALL | re.IGNORECASE,
    ),
    # Montana Knife Company
    re.compile(
        r"Montana Knife Company\s*[-–]?\s*working knives.*?(?=Learn more|$)",
        re.DOTALL | re.IGNORECASE,
    ),
    # "Now This is Taxes" and similar campaign lines
    re.compile(
        r"Now This is Taxes\..*?(?=Learn more|$)",
        re.DOTALL | re.IGNORECASE,
    ),
]


# ── Layer 3: Universal cleanup ──────────────────────────────────────────

# URLs (http/https/www)
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

# Hashtags (#word)
_HASHTAG_PATTERN = re.compile(r"#\w+")


def clean_description(text: str) -> str:
    """Strip advertising copy from an episode description, preserving the bio.

    Works for any podcast — no podcast-specific logic needed.

    Args:
        text: Raw description string from the CSV.

    Returns:
        Cleaned description with ads, URLs, sponsor blocks, and labeled sections removed.
    """
    if not text or not isinstance(text, str):
        return ""

    result = text

    # Layer 1: Strip labeled blocks (SPONSORS:, TIMESTAMPS:, etc.)
    result = _BLOCK_LABELS.sub("", result)

    # Layer 1b: Strip sponsor intro patterns
    for pattern in _SPONSOR_INTROS:
        result = pattern.sub("", result)

    # Layer 2: Strip specific sponsor blocks
    result = _PERPLEXITY_PATTERN.sub("", result)
    result = _AD_CHOICES_PATTERN.sub("", result)
    for pattern in _SPECIFIC_SPONSORS:
        result = pattern.sub("", result)

    # Layer 3: Universal cleanup
    result = _URL_PATTERN.sub("", result)
    result = _HASHTAG_PATTERN.sub("", result)

    # Normalize whitespace
    result = re.sub(r"\s+", " ", result).strip()

    return result


def clean_descriptions_batch(descriptions: list[str]) -> list[str]:
    """Clean a batch of descriptions.

    Args:
        descriptions: List of raw description strings.

    Returns:
        List of cleaned descriptions.
    """
    cleaned = [clean_description(d) for d in descriptions]
    non_empty = sum(1 for c in cleaned if c)
    logger.info(f"Cleaned {len(cleaned)} descriptions ({non_empty} non-empty)")
    return cleaned
