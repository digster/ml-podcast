"""Guest profession classification from episode descriptions.

Extracts professions from bio patterns like "[Name] is a/an [profession], [profession], and [profession]."
Normalizes to a taxonomy of ~15 categories for aggregate analysis.
"""

import re
from collections import Counter

import pandas as pd
from loguru import logger

# ── Profession extraction pattern ────────────────────────────────────────
# Matches: "Name is a comedian, actor, and writer" or "Name is an author"
_PROFESSION_PATTERN = re.compile(
    r"(?:is\s+(?:a|an)\s+)([\w\s,/\-&]+?)(?:\.|,?\s+(?:who|and\s+(?:the\s+)?(?:host|author|star|creator|co-founder)|best\s+known|formerly|currently))",
    re.IGNORECASE,
)

# ── Taxonomy mapping: raw profession terms → normalized categories ────────
_TAXONOMY = {
    # Combat sports
    "fighter": "combat_sports", "boxer": "combat_sports", "mma fighter": "combat_sports",
    "mixed martial artist": "combat_sports", "martial artist": "combat_sports",
    "ufc": "combat_sports", "wrestler": "combat_sports", "kickboxer": "combat_sports",
    "jiu jitsu": "combat_sports", "bjj": "combat_sports",
    # Comedy
    "comedian": "comedian", "stand-up comedian": "comedian", "comic": "comedian",
    "stand up comedian": "comedian", "standup comedian": "comedian",
    # Acting
    "actor": "actor", "actress": "actor",
    # Music
    "musician": "musician", "singer": "musician", "rapper": "musician",
    "songwriter": "musician", "recording artist": "musician", "dj": "musician",
    # Science
    "scientist": "scientist", "neuroscientist": "scientist", "physicist": "scientist",
    "biologist": "scientist", "astrophysicist": "scientist", "researcher": "scientist",
    "psychologist": "scientist", "evolutionary biologist": "scientist",
    # Journalism/media
    "journalist": "journalist", "reporter": "journalist", "anchor": "journalist",
    "correspondent": "journalist", "broadcaster": "journalist",
    "television personality": "media", "tv personality": "media",
    "podcast host": "media", "podcaster": "media", "radio host": "media",
    # Author/writing
    "author": "author", "writer": "author", "novelist": "author",
    # Politics
    "politician": "politics", "senator": "politics", "congressman": "politics",
    "political commentator": "politics", "political analyst": "politics",
    "governor": "politics", "mayor": "politics",
    # Business/tech
    "entrepreneur": "business", "ceo": "business", "founder": "business",
    "co-founder": "business", "business owner": "business", "investor": "business",
    # Health/medical
    "doctor": "medical", "physician": "medical", "surgeon": "medical",
    "nurse": "medical", "nutritionist": "medical", "dietitian": "medical",
    # Military/law enforcement
    "navy seal": "military", "special forces": "military", "veteran": "military",
    "soldier": "military", "marine": "military",
    # Athletics
    "athlete": "athlete", "coach": "athlete", "trainer": "athlete",
    "olympic": "athlete", "olympian": "athlete",
    # Film/TV production
    "filmmaker": "filmmaker", "director": "filmmaker", "producer": "filmmaker",
    "documentarian": "filmmaker",
    # Academic
    "professor": "academic", "lecturer": "academic",
    # Legal
    "attorney": "legal", "lawyer": "legal",
}


def _normalize_profession(raw: str) -> str | None:
    """Map a raw profession string to a taxonomy category."""
    raw_lower = raw.lower().strip()
    for term, category in _TAXONOMY.items():
        if term in raw_lower:
            return category
    return None


def extract_professions(descriptions: list[str]) -> list[list[str]]:
    """Extract professions from episode descriptions.

    Args:
        descriptions: List of cleaned description strings.

    Returns:
        List of lists of normalized profession categories per episode.
    """
    all_professions = []

    for desc in descriptions:
        if not desc:
            all_professions.append([])
            continue

        match = _PROFESSION_PATTERN.search(desc)
        if not match:
            all_professions.append([])
            continue

        # Parse the comma-separated profession list
        raw_profs = match.group(1)
        # Split on comma and "and"
        parts = re.split(r",\s*|\s+and\s+", raw_profs)
        normalized = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            cat = _normalize_profession(part)
            if cat and cat not in normalized:
                normalized.append(cat)

        all_professions.append(normalized)

    found = sum(1 for p in all_professions if p)
    logger.info(f"Extracted professions for {found}/{len(descriptions)} episodes")
    return all_professions


def profession_distribution(professions: list[list[str]]) -> pd.DataFrame:
    """Compute frequency distribution of professions across all episodes."""
    counter = Counter()
    for prof_list in professions:
        counter.update(prof_list)

    df = (
        pd.DataFrame(counter.most_common(), columns=["profession", "count"])
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    return df
