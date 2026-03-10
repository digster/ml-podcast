"""Tests for the universal text cleaning module.

Covers:
  - Original era-based tests (2009-2018, 2019-2023, 2024-2026)
  - Heuristic block detection (SPONSORS:, SUPPORT:, brought to you by, etc.)
  - Edge cases
"""

from podcast_analysis.preprocessing.text_cleaner import clean_description


class TestEarlyEra:
    """Early-era episodes (2009-2018): Short bio + ad disclaimer."""

    def test_simple_bio_with_ad_choices(self):
        desc = (
            "Josh Fox is a film director and environmental activist, best known "
            "for his Oscar-nominated documentary, Gasland & Gasland II. "
            "Learn more about your ad choices. Visit podcastchoices.com/adchoices"
        )
        result = clean_description(desc)
        assert "Josh Fox" in result
        assert "film director" in result
        assert "podcastchoices" not in result
        assert "ad choices" not in result

    def test_bio_only_no_ads(self):
        desc = "Joe sits down with comedian Duncan Trussell to discuss life and philosophy."
        result = clean_description(desc)
        assert result == desc


class TestMidEra:
    """Mid-era episodes (2019-2023): Bio + URLs + ad disclaimer."""

    def test_bio_with_url_and_ad(self):
        desc = (
            "John Reeves is an Alaskan gold miner. "
            "https://www.youtube.com/goldminers "
            "Learn more about your ad choices. Visit podcastchoices.com/adchoices"
        )
        result = clean_description(desc)
        assert "John Reeves" in result
        assert "gold miner" in result
        assert "youtube.com" not in result
        assert "podcastchoices" not in result


class TestLateEra:
    """Late-era episodes (2024-2026): Heavy sponsor blocks."""

    def test_perplexity_block_stripped(self):
        desc = (
            "Steve-O is a stunt performer, comedian, television personality. "
            "www.steveo.com "
            "Perplexity: Download the app or ask Perplexity anything at https://pplx.ai/rogan. "
            "Learn more about your ad choices. Visit podcastchoices.com/adchoices"
        )
        result = clean_description(desc)
        assert "Steve-O" in result
        assert "stunt performer" in result
        assert "Perplexity" not in result
        assert "pplx.ai" not in result

    def test_draftkings_block_stripped(self):
        desc = (
            "John Smith is a comedian. "
            "Don't miss out on all the action this week at DraftKings! "
            "Download the DraftKings app today! Sign-up using https://dkng.co/rogan "
            "GAMBLING PROBLEM? CALL 1-800-GAMBLER. "
            "Learn more about your ad choices. Visit podcastchoices.com/adchoices"
        )
        result = clean_description(desc)
        assert "John Smith" in result
        assert "comedian" in result
        assert "DraftKings" not in result
        assert "GAMBLING" not in result

    def test_multiple_sponsors_stripped(self):
        desc = (
            "Aaron Siri is an attorney and managing partner. "
            "www.sirillp.com "
            "Perplexity: Download the app or ask Perplexity anything at https://pplx.ai/rogan. "
            "Montana Knife Company - working knives for working people. "
            "Head over to https://montanaknifecompany.com to shop now. "
            "This video is sponsored by BetterHelp. Visit https://BetterHelp.com/JRE "
            "Learn more about your ad choices. Visit podcastchoices.com/adchoices"
        )
        result = clean_description(desc)
        assert "Aaron Siri" in result
        assert "attorney" in result
        assert "Perplexity" not in result
        assert "Montana Knife" not in result
        assert "BetterHelp" not in result


class TestHeuristicBlocks:
    """Heuristic block detection for universal podcast support."""

    def test_sponsors_block_stripped(self):
        desc = (
            "Dr. Jane Smith discusses quantum physics. "
            "SPONSORS: NordVPN - get 70% off at nordvpn.com/podcast. "
            "Squarespace - build your website today."
        )
        result = clean_description(desc)
        assert "Dr. Jane Smith" in result
        assert "quantum physics" in result
        assert "NordVPN" not in result
        assert "SPONSORS" not in result

    def test_support_block_stripped(self):
        desc = (
            "An interview about consciousness. "
            "SUPPORT: Patreon at patreon.com/show. PayPal at paypal.me/show"
        )
        result = clean_description(desc)
        assert "consciousness" in result
        assert "SUPPORT" not in result
        assert "Patreon" not in result

    def test_timestamps_block_stripped(self):
        desc = (
            "A deep discussion about dark matter and cosmology. "
            "TIMESTAMPS: 00:00 Intro 05:30 What is dark matter 15:00 New findings"
        )
        result = clean_description(desc)
        assert "dark matter" in result
        assert "TIMESTAMPS" not in result
        assert "00:00" not in result

    def test_brought_to_you_by_stripped(self):
        desc = (
            "Einstein's theories explained by a physicist. "
            "This episode is brought to you by Athletic Greens. "
            "Visit athleticgreens.com/podcast for a free year supply."
        )
        result = clean_description(desc)
        assert "Einstein" in result
        assert "brought to you" not in result

    def test_hashtags_stripped(self):
        desc = "Great conversation about AI. #podcast #science #AI"
        result = clean_description(desc)
        assert "conversation about AI" in result
        assert "#podcast" not in result
        assert "#science" not in result

    def test_megaphone_ad_choices(self):
        desc = (
            "Bio text. "
            "Learn more about your ad choices. Visit megaphone.fm/adchoices"
        )
        result = clean_description(desc)
        assert "Bio text" in result
        assert "megaphone" not in result


class TestEdgeCases:
    """Edge cases and boundary conditions."""

    def test_empty_string(self):
        assert clean_description("") == ""

    def test_none_input(self):
        assert clean_description(None) == ""

    def test_whitespace_only(self):
        result = clean_description("   ")
        assert result == ""

    def test_ad_choices_only(self):
        desc = "Learn more about your ad choices. Visit podcastchoices.com/adchoices"
        result = clean_description(desc)
        assert result == ""

    def test_preserves_bio_content(self):
        """Ensure cleaning doesn't accidentally remove bio content."""
        desc = (
            "Priyanka Chopra Jonas is an actor, producer, entrepreneur and former Miss World. "
            'She stars in the ongoing series "Citadel" and the film "The Bluff," '
            "both streaming on Prime Video."
        )
        result = clean_description(desc)
        assert "Priyanka Chopra Jonas" in result
        assert "Miss World" in result
        assert "Citadel" in result
