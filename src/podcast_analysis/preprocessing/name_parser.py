"""Universal episode title parser — extracts structured metadata from any podcast.

Pattern matching pipeline, ordered most-specific to most-general:
  1. Show-specific numbered: "Show Name #N with Guest" (e.g., "JRE MMA Show #175")
  2. Named format: "Fight Companion - Sept 6" → type derived from format name
  3. Numbered episode: "#N - Guest Name" → type=regular
  4. Lambda multi-guest: "Guest1 Λ Guest2: Title" → type=interview
  5. Name-colon-title: "Person Name: Topic" → type=interview
  6. Title-colon-name: "Topic Text: Person Name" → type=interview
  7. Pipe separator: "Text | Person Name" → type=interview
  8. Fallback: type=other

Handles name suffixes (Jr., MD, PhD, III) and multi-guest splitting.
"""

import re

from loguru import logger

# ── Suffix allowlist: these suffixes follow a comma but are part of the name ──
_NAME_SUFFIXES = {
    "jr", "jr.", "sr", "sr.", "ii", "iii", "iv",
    "md", "m.d.", "phd", "ph.d.", "dds", "d.d.s.",
    "esq", "esq.", "do", "d.o.",
}

# ── Words that signal a phrase/title, not a person name ──
_NON_NAME_STARTERS = {
    "the", "why", "how", "what", "this", "a", "an", "is", "are",
    "do", "does", "can", "could", "where", "when", "no", "if",
    "his", "her", "my", "our", "your", "its", "we", "they",
    "new", "on", "in", "at", "to", "for", "with", "from",
    "top", "best", "most", "all", "some", "every", "each",
    "announcement", "breaking", "update", "special", "live",
}

# ── Compiled patterns ────────────────────────────────────────────────────

# Show-specific numbered: "Show Name #123 with Guest" (JRE MMA Show, etc.)
_SHOW_NUMBERED_PATTERN = re.compile(
    r"^(.+?)\s*#(\d+)\s*(?:[-–:]?\s*(?:with\s+)?(.*))?$",
    re.IGNORECASE,
)

# Named format: "Fight Companion - Description"
_NAMED_FORMAT_PATTERN = re.compile(
    r"^(Fight Companion|Protect Our Parks)\s*[-–]\s*(.*)$",
    re.IGNORECASE,
)

# Regular numbered episode: #1234 - Guest Name
_REGULAR_PATTERN = re.compile(
    r"^#(\d+)\s*[-–]\s*(.+)$"
)

# Lambda multi-guest: "Guest1 Λ Guest2: Title" or "Title | Guest1 Λ Guest2"
_LAMBDA_PATTERN = re.compile(
    r"^(.+?)\s*[Λ]\s*(.+?):\s*(.+)$"
)

# Name: Title pattern (person name before colon)
_NAME_COLON_TITLE = re.compile(r"^([^:]+):\s*(.+)$")

# Pipe separator: "Title | Person Name"
_PIPE_PATTERN = re.compile(r"^(.+?)\s*\|\s*(.+)$")

# Part indicator: (Part 1), (Part 2), etc.
_PART_PATTERN = re.compile(r"\(Part\s+(\d+)\)", re.IGNORECASE)


def _looks_like_person_name(text: str) -> bool:
    """Heuristic: does this text look like a person's name?

    Criteria:
    - 2-4 words, each capitalized (allows lowercase particles like 'van', 'de', 't')
    - Does NOT start with a common non-name word
    - Allows known suffixes (Jr., III, etc.)
    """
    text = text.strip().rstrip(".")
    if not text:
        return False

    words = text.split()
    if len(words) < 1 or len(words) > 5:
        return False

    # First word must not be a common non-name starter
    if words[0].lower().rstrip(".:,") in _NON_NAME_STARTERS:
        return False

    # Count capitalized words (allow lowercase particles: van, de, 't, etc.)
    cap_count = 0
    for w in words:
        clean = w.rstrip(".,;:!?")
        if clean[0:1].isupper():
            cap_count += 1
        elif clean.lower() in {"van", "de", "von", "di", "le", "la", "el", "al", "'t", "of"}:
            continue
        elif clean.lower().rstrip(".") in _NAME_SUFFIXES:
            continue
        else:
            return False

    return cap_count >= 1


def _derive_type_from_show_name(show_prefix: str) -> str:
    """Derive episode type from a show name prefix (e.g., 'JRE MMA Show' → 'mma')."""
    prefix = show_prefix.lower().strip()
    if "mma" in prefix:
        return "mma"
    if "fight companion" in prefix:
        return "fight_companion"
    return "regular"


def _is_suffix_part(part: str) -> bool:
    """Check if a comma-separated part starts with a name suffix (Jr., MD, etc.)."""
    first_word = part.strip().split()[0] if part.strip() else ""
    return first_word.lower().rstrip(".") in _NAME_SUFFIXES


def _split_guests(raw_guest_str: str) -> list[str]:
    """Split a guest string into individual guest names.

    Handles commas as both guest separators AND within names
    (e.g., "Robert F. Kennedy, Jr."). Uses a suffix allowlist.
    Also splits on Λ (lambda) for multi-guest formats.
    """
    if not raw_guest_str:
        return []

    # First split on Λ (lambda separator used by some podcasts)
    lambda_parts = re.split(r"\s*[Λ]\s*", raw_guest_str)
    if len(lambda_parts) > 1:
        guests = [p.strip() for p in lambda_parts if p.strip()]
        return guests

    # Split on comma
    parts = [p.strip() for p in raw_guest_str.split(",")]

    # Rejoin parts where the next part starts with a known name suffix
    guests = []
    i = 0
    while i < len(parts):
        current = parts[i]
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


def _set_guests(result: dict, guest_str: str) -> None:
    """Helper to set guest fields on a result dict from a raw guest string."""
    result["guests"] = _split_guests(guest_str)
    result["primary_guest"] = result["guests"][0] if result["guests"] else None
    result["guest_count"] = len(result["guests"])


def parse_episode_name(name: str) -> dict:
    """Parse an episode title into structured metadata using a universal pattern pipeline.

    Works across any podcast. Patterns are tried from most-specific to most-general.

    Args:
        name: Raw episode name string.

    Returns:
        Dict with keys: episode_type, episode_number, guests, primary_guest,
        guest_count, part, raw_name.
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

    # ── Pattern 1: Named format ("Fight Companion - ...", "Protect Our Parks - ...") ──
    named_match = _NAMED_FORMAT_PATTERN.match(clean_name)
    if named_match:
        result["episode_type"] = _derive_type_from_show_name(named_match.group(1))
        return result

    # ── Pattern 2: Show-specific numbered ("JRE MMA Show #175 with Guest") ──
    show_match = _SHOW_NUMBERED_PATTERN.match(clean_name)
    if show_match:
        prefix = show_match.group(1).strip()
        number = show_match.group(2)
        guest_str = (show_match.group(3) or "").strip()

        # Only match if prefix looks like a show name (contains letters, not just a title)
        # Avoid matching things like "Title Text #5 - something"
        if re.search(r"(?:show|jre|episode)", prefix, re.IGNORECASE) or (
            not prefix.startswith("#") and _looks_like_person_name(prefix) is False
            and len(prefix.split()) <= 5
        ):
            result["episode_type"] = _derive_type_from_show_name(prefix)
            result["episode_number"] = int(number)
            if guest_str:
                _set_guests(result, guest_str)
            return result

    # ── Pattern 3: Regular numbered episode ("#1234 - Guest Name") ──
    reg_match = _REGULAR_PATTERN.match(clean_name)
    if reg_match:
        result["episode_type"] = "regular"
        result["episode_number"] = int(reg_match.group(1))
        guest_str = reg_match.group(2).strip()
        _set_guests(result, guest_str)
        return result

    # ── Pattern 4: Lambda multi-guest ("Guest1 Λ Guest2: Title") ──
    lambda_match = _LAMBDA_PATTERN.match(clean_name)
    if lambda_match:
        guest1 = lambda_match.group(1).strip()
        guest2 = lambda_match.group(2).strip()
        result["episode_type"] = "interview"
        guests = []
        if _looks_like_person_name(guest1):
            guests.append(guest1)
        if _looks_like_person_name(guest2):
            guests.append(guest2)
        if guests:
            result["guests"] = guests
            result["primary_guest"] = guests[0]
            result["guest_count"] = len(guests)
        return result

    # ── Pattern 5: "Name: Title" (person name before colon) ──
    colon_match = _NAME_COLON_TITLE.match(clean_name)
    if colon_match:
        before = colon_match.group(1).strip()
        # Check if before-colon part looks like a person name
        if _looks_like_person_name(before):
            result["episode_type"] = "interview"
            _set_guests(result, before)
            return result

        # ── Pattern 6: "Title: Name" (person name after colon) ──
        after = colon_match.group(2).strip()
        if _looks_like_person_name(after):
            result["episode_type"] = "interview"
            _set_guests(result, after)
            return result

    # ── Pattern 7: Pipe separator ("Title | Person Name") ──
    pipe_match = _PIPE_PATTERN.match(clean_name)
    if pipe_match:
        after_pipe = pipe_match.group(2).strip()
        if _looks_like_person_name(after_pipe):
            result["episode_type"] = "interview"
            _set_guests(result, after_pipe)
            return result

    # ── Pattern 8: Fallback — "other" type ──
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
