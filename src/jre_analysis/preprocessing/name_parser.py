"""Parse episode titles to extract structured metadata.

Episode name patterns in the JRE dataset:
  - Regular: "#2464 - Priyanka Chopra Jonas"
  - MMA: "JRE MMA Show #175 with Shakur Stevenson"
  - Fight Companion: "Fight Companion - September 6, 2025"
  - Multi-guest: "#5 - John Heffron, Ari Shaffir (Part 1)"
  - Comma-in-name: "Robert F. Kennedy, Jr." — must NOT split on comma

Special handling is needed for name suffixes like Jr., MD, PhD, III, etc.
"""

import re

from loguru import logger

# ── Suffix allowlist: these suffixes follow a comma but are part of the name ──
_NAME_SUFFIXES = {
    "jr", "jr.", "sr", "sr.", "ii", "iii", "iv",
    "md", "m.d.", "phd", "ph.d.", "dds", "d.d.s.",
    "esq", "esq.", "do", "d.o.",
}

# ── Compiled patterns ────────────────────────────────────────────────────

# Regular episode: #1234 - Guest Name
_REGULAR_PATTERN = re.compile(
    r"^#(\d+)\s*[-–]\s*(.+)$"
)

# MMA episode: JRE MMA Show #123 with Guest Name
_MMA_PATTERN = re.compile(
    r"^JRE MMA Show\s*#(\d+)\s*(?:with\s+)?(.*)$",
    re.IGNORECASE,
)

# Fight Companion: Fight Companion - Date or Description
_FIGHT_COMPANION_PATTERN = re.compile(
    r"^Fight Companion\s*[-–]\s*(.*)$",
    re.IGNORECASE,
)

# Part indicator: (Part 1), (Part 2), etc.
_PART_PATTERN = re.compile(r"\(Part\s+(\d+)\)", re.IGNORECASE)

# Nickname in quotes within a name (e.g., Greg "Fitz" Fitzsimmons)
_NICKNAME_PATTERN = re.compile(r'\s*"[^"]+"\s*')


def _is_suffix_part(part: str) -> bool:
    """Check if a comma-separated part starts with a name suffix (Jr., MD, etc.).

    Handles cases like "Jr." alone and "Jr. and Charlie" where the suffix
    is followed by additional text from an 'and' separator.
    """
    # Get just the first word of the part
    first_word = part.strip().split()[0] if part.strip() else ""
    return first_word.lower().rstrip(".") in _NAME_SUFFIXES


def _split_guests(raw_guest_str: str) -> list[str]:
    """Split a guest string into individual guest names.

    Handles the tricky case where commas can appear both as guest
    separators AND within names (e.g., "Robert F. Kennedy, Jr.").
    Uses a suffix allowlist to avoid incorrect splits.
    """
    if not raw_guest_str:
        return []

    # Split on comma
    parts = [p.strip() for p in raw_guest_str.split(",")]

    # Rejoin parts where the next part starts with a known name suffix
    guests = []
    i = 0
    while i < len(parts):
        current = parts[i]
        # Check if the next part starts with a name suffix that should be joined
        while i + 1 < len(parts) and _is_suffix_part(parts[i + 1]):
            current = f"{current}, {parts[i + 1]}"
            i += 1
        guests.append(current.strip())
        i += 1

    # Also split on " and " / " & " within each guest entry
    final_guests = []
    for g in guests:
        sub_guests = re.split(r"\s+(?:and|&)\s+", g)
        final_guests.extend([sg.strip() for sg in sub_guests if sg.strip()])

    return final_guests


def parse_episode_name(name: str) -> dict:
    """Parse an episode title into structured metadata.

    Args:
        name: Raw episode name string.

    Returns:
        Dict with keys:
            - episode_type: "regular" | "mma" | "fight_companion" | "other"
            - episode_number: int or None
            - guests: list[str] of guest names
            - primary_guest: str or None (first guest)
            - guest_count: int
            - part: int or None (for multi-part episodes)
            - raw_name: original name string
    """
    result = {
        "episode_type": "other",
        "episode_number": None,
        "guests": [],
        "primary_guest": None,
        "guest_count": 0,
        "part": None,
        "raw_name": name,
    }

    if not name or not isinstance(name, str):
        return result

    # Extract part number if present (before type matching)
    part_match = _PART_PATTERN.search(name)
    if part_match:
        result["part"] = int(part_match.group(1))

    # Remove part indicator for guest parsing
    clean_name = _PART_PATTERN.sub("", name).strip()

    # Try MMA pattern first (more specific)
    mma_match = _MMA_PATTERN.match(clean_name)
    if mma_match:
        result["episode_type"] = "mma"
        result["episode_number"] = int(mma_match.group(1))
        guest_str = mma_match.group(2).strip()
        if guest_str:
            result["guests"] = _split_guests(guest_str)
        result["primary_guest"] = result["guests"][0] if result["guests"] else None
        result["guest_count"] = len(result["guests"])
        return result

    # Try Fight Companion pattern
    fc_match = _FIGHT_COMPANION_PATTERN.match(clean_name)
    if fc_match:
        result["episode_type"] = "fight_companion"
        return result

    # Try regular episode pattern
    reg_match = _REGULAR_PATTERN.match(clean_name)
    if reg_match:
        result["episode_type"] = "regular"
        result["episode_number"] = int(reg_match.group(1))
        guest_str = reg_match.group(2).strip()
        result["guests"] = _split_guests(guest_str)
        result["primary_guest"] = result["guests"][0] if result["guests"] else None
        result["guest_count"] = len(result["guests"])
        return result

    # Fallback: "other" type
    return result


def parse_names_batch(names: list[str]) -> list[dict]:
    """Parse a batch of episode names.

    Args:
        names: List of raw episode name strings.

    Returns:
        List of parsed metadata dicts.
    """
    parsed = [parse_episode_name(n) for n in names]

    # Log summary
    type_counts = {}
    for p in parsed:
        t = p["episode_type"]
        type_counts[t] = type_counts.get(t, 0) + 1
    logger.info(f"Parsed {len(parsed)} episode names: {type_counts}")

    return parsed
