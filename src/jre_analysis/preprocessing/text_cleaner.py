"""Ad/sponsor stripping from episode descriptions.

The description field contains guest bios mixed with advertising copy.
Three distinct eras of description complexity exist:
  - 2009-2018: Short bio + trailing ad disclaimer (minimal cleaning needed)
  - 2019-2023: Bio + some URLs + ad disclaimer
  - 2024-2026: Bio + concatenated URLs + heavy multi-sponsor blocks

This module strips ads while preserving the valuable biographical content.
"""

import re

from loguru import logger


# ── Patterns ordered from most specific to most general ──────────────────

# Universal trailer present on nearly every episode
_AD_CHOICES_PATTERN = re.compile(
    r"Learn more about your ad choices\.?\s*Visit\s+podcastchoices\.com/adchoices\.?",
    re.IGNORECASE,
)

# Perplexity sponsor block (2025-2026 era) — strip this and everything after
_PERPLEXITY_PATTERN = re.compile(
    r"\s*Perplexity:\s*Download the app.*",
    re.DOTALL | re.IGNORECASE,
)

# Common sponsor intro patterns
_SPONSOR_PATTERNS = [
    # "This episode is brought to you by..."
    re.compile(
        r"This\s+(episode|video)\s+is\s+(brought to you|sponsored)\s+by\s+.*",
        re.DOTALL | re.IGNORECASE,
    ),
    # DraftKings blocks (very long legal disclaimers)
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
    # Generic sponsor patterns with URLs
    re.compile(
        r"(?:Get|Visit|Go to|Head (?:over )?to|Check out)\s+(?:a free\s+)?(?:\w+\s+){0,5}(?:at\s+)?https?://\S+.*?(?=\s{2}|\n|Learn more|$)",
        re.DOTALL | re.IGNORECASE,
    ),
    # "Now This is Taxes" and similar campaign lines
    re.compile(
        r"Now This is Taxes\..*?(?=Learn more|$)",
        re.DOTALL | re.IGNORECASE,
    ),
    # Montana Knife Company pattern
    re.compile(
        r"Montana Knife Company\s*[-–]?\s*working knives.*?(?=Learn more|$)",
        re.DOTALL | re.IGNORECASE,
    ),
]

# URLs (http/https/www) — remove standalone URLs but preserve surrounding text
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def clean_description(text: str) -> str:
    """Strip advertising copy from an episode description, preserving the bio.

    Args:
        text: Raw description string from the CSV.

    Returns:
        Cleaned description with ads, URLs, and sponsor blocks removed.
    """
    if not text or not isinstance(text, str):
        return ""

    result = text

    # 1. Strip Perplexity block and everything after it (2025-2026 era)
    result = _PERPLEXITY_PATTERN.sub("", result)

    # 2. Strip universal ad choices trailer
    result = _AD_CHOICES_PATTERN.sub("", result)

    # 3. Strip known sponsor patterns
    for pattern in _SPONSOR_PATTERNS:
        result = pattern.sub("", result)

    # 4. Strip remaining URLs
    result = _URL_PATTERN.sub("", result)

    # 5. Normalize whitespace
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
