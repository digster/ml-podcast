"""Tests for the text cleaning module.

Covers the three eras of description complexity:
  - Early (2009-2018): minimal ads
  - Mid (2019-2023): bio + URLs + ad disclaimer
  - Late (2024-2026): heavy multi-sponsor blocks
"""

from jre_analysis.preprocessing.text_cleaner import clean_description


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
