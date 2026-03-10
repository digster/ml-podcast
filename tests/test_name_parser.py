"""Tests for the universal episode name parser.

Covers all patterns in the priority chain:
  1. Show-specific numbered (JRE MMA Show, etc.)
  2. Named formats (Fight Companion)
  3. Regular numbered episodes (#N - Guest)
  4. Lambda multi-guest (Guest1 Λ Guest2: Title)
  5. Name-colon-title (Person Name: Topic)
  6. Title-colon-name (Topic: Person Name)
  7. Pipe separator (Title | Person Name)
  8. Fallback (other)
  - Person-name heuristic tests
  - Guest splitting with suffix handling
"""

from podcast_analysis.preprocessing.name_parser import (
    parse_episode_name,
    _split_guests,
    _looks_like_person_name,
)


class TestRegularEpisodes:
    """Standard numbered episodes: #1234 - Guest Name."""

    def test_basic_regular(self):
        result = parse_episode_name("#2464 - Priyanka Chopra Jonas")
        assert result["episode_type"] == "regular"
        assert result["episode_number"] == 2464
        assert result["primary_guest"] == "Priyanka Chopra Jonas"
        assert result["guest_count"] == 1

    def test_low_number(self):
        result = parse_episode_name("#1 - Brian Redban")
        assert result["episode_type"] == "regular"
        assert result["episode_number"] == 1
        assert result["primary_guest"] == "Brian Redban"

    def test_em_dash(self):
        """Some episodes use an em dash instead of a regular dash."""
        result = parse_episode_name("#1000 – Guest Name")
        assert result["episode_type"] == "regular"
        assert result["episode_number"] == 1000


class TestMMAEpisodes:
    """MMA show episodes: JRE MMA Show #123 with Guest."""

    def test_mma_with_guest(self):
        result = parse_episode_name("JRE MMA Show #175 with Shakur Stevenson")
        assert result["episode_type"] == "mma"
        assert result["episode_number"] == 175
        assert result["primary_guest"] == "Shakur Stevenson"

    def test_mma_no_guest(self):
        result = parse_episode_name("JRE MMA Show #100")
        assert result["episode_type"] == "mma"
        assert result["episode_number"] == 100
        assert result["guest_count"] == 0


class TestFightCompanion:
    """Fight Companion episodes."""

    def test_fight_companion(self):
        result = parse_episode_name("Fight Companion - September 6, 2025")
        assert result["episode_type"] == "fight_companion"
        assert result["guest_count"] == 0

    def test_fight_companion_em_dash(self):
        result = parse_episode_name("Fight Companion – January 1, 2020")
        assert result["episode_type"] == "fight_companion"


class TestMultiGuest:
    """Episodes with multiple guests."""

    def test_two_guests_comma(self):
        result = parse_episode_name("#5 - John Heffron, Ari Shaffir")
        assert result["episode_type"] == "regular"
        assert result["guest_count"] == 2
        assert "John Heffron" in result["guests"]
        assert "Ari Shaffir" in result["guests"]

    def test_part_suffix(self):
        result = parse_episode_name("#5 - John Heffron, Ari Shaffir (Part 1)")
        assert result["part"] == 1
        assert result["guest_count"] == 2

    def test_part_2(self):
        result = parse_episode_name("#100 - Guest Name (Part 2)")
        assert result["part"] == 2


class TestCommaInName:
    """Names that contain commas (e.g., Jr., PhD) must not be split."""

    def test_kennedy_jr(self):
        result = parse_episode_name("#999 - Robert F. Kennedy, Jr.")
        assert result["guest_count"] == 1
        assert result["primary_guest"] == "Robert F. Kennedy, Jr."

    def test_md_suffix(self):
        result = parse_episode_name("#500 - Dr. John Smith, MD")
        assert result["guest_count"] == 1
        assert "MD" in result["primary_guest"]


class TestLambdaMultiGuest:
    """Lambda (Λ) multi-guest pattern from TOE-style podcasts."""

    def test_two_guests_lambda(self):
        result = parse_episode_name("Michael Levin Λ Anil Seth: Your Brain Isn't a Computer")
        assert result["episode_type"] == "interview"
        assert result["guest_count"] == 2
        assert "Michael Levin" in result["guests"]
        assert "Anil Seth" in result["guests"]

    def test_lambda_with_title_after(self):
        result = parse_episode_name("Jacob Barandes Λ Emily Adlam: Top Physicists Call Out Many Worlds")
        assert result["episode_type"] == "interview"
        assert result["guest_count"] == 2


class TestNameColonTitle:
    """Name: Title pattern (person name before colon)."""

    def test_person_colon_topic(self):
        result = parse_episode_name("Roger Penrose: Why The Big Bang Was Not The Beginning")
        assert result["episode_type"] == "interview"
        assert result["primary_guest"] == "Roger Penrose"

    def test_title_colon_person(self):
        """Title: Person Name pattern (person name after colon)."""
        result = parse_episode_name("This Quantum Physicist Says The Wave Function Isn't Real: Rob Spekkens")
        assert result["episode_type"] == "interview"
        assert result["primary_guest"] == "Rob Spekkens"

    def test_non_name_before_colon(self):
        """When text before colon isn't a name, check after colon."""
        result = parse_episode_name("Why Everything You Know About Physics Is Wrong: David Deutsch")
        assert result["episode_type"] == "interview"
        assert result["primary_guest"] == "David Deutsch"


class TestPipeSeparator:
    """Pipe separator: Title | Person Name."""

    def test_pipe_with_person(self):
        result = parse_episode_name("Neil deGrasse Tyson Doesn't Understand What Belief Means | Curt Jaimungal")
        assert result["episode_type"] == "interview"
        assert result["primary_guest"] == "Curt Jaimungal"


class TestPersonNameHeuristic:
    """Direct tests for the _looks_like_person_name helper."""

    def test_two_word_name(self):
        assert _looks_like_person_name("Roger Penrose") is True

    def test_three_word_name(self):
        assert _looks_like_person_name("Priyanka Chopra Jonas") is True

    def test_name_with_van(self):
        assert _looks_like_person_name("Bas van Fraassen") is True

    def test_question_word_start(self):
        assert _looks_like_person_name("Why Physics Is Wrong") is False

    def test_article_start(self):
        assert _looks_like_person_name("The Theory of Everything") is False

    def test_long_phrase(self):
        assert _looks_like_person_name("This Is A Very Long Title That Is Not A Name") is False


class TestGuestSplitting:
    """Direct tests for the _split_guests helper."""

    def test_simple_comma_split(self):
        result = _split_guests("Alice, Bob")
        assert result == ["Alice", "Bob"]

    def test_suffix_not_split(self):
        result = _split_guests("Robert Kennedy, Jr.")
        assert result == ["Robert Kennedy, Jr."]

    def test_and_split(self):
        result = _split_guests("Alice and Bob")
        assert result == ["Alice", "Bob"]

    def test_mixed(self):
        result = _split_guests("Alice, Bob, Kennedy, Jr. and Charlie")
        assert "Alice" in result
        assert "Bob" in result
        assert "Kennedy, Jr." in result
        assert "Charlie" in result

    def test_lambda_split(self):
        result = _split_guests("Michael Levin Λ Anil Seth")
        assert result == ["Michael Levin", "Anil Seth"]


class TestEdgeCases:
    """Edge cases."""

    def test_empty_string(self):
        result = parse_episode_name("")
        assert result["episode_type"] == "other"

    def test_none(self):
        result = parse_episode_name(None)
        assert result["episode_type"] == "other"

    def test_no_number(self):
        result = parse_episode_name("Some Random Title")
        assert result["episode_type"] == "other"
