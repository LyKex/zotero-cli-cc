"""Tests for update-status command and Semantic Scholar client."""

from __future__ import annotations

from unittest.mock import MagicMock

from zotero_cli_cc.core.semantic_scholar import (
    PublicationStatus,
    SemanticScholarClient,
    extract_arxiv_id,
    extract_preprint_info,
)


class TestExtractArxivId:
    def test_abs_url(self) -> None:
        assert extract_arxiv_id(url="https://arxiv.org/abs/1706.03762") == "1706.03762"

    def test_pdf_url(self) -> None:
        assert extract_arxiv_id(url="https://arxiv.org/pdf/2301.08745") == "2301.08745"

    def test_url_with_version(self) -> None:
        assert extract_arxiv_id(url="https://arxiv.org/abs/1706.03762v5") == "1706.03762"

    def test_arxiv_doi(self) -> None:
        assert extract_arxiv_id(doi="10.48550/arXiv.2303.08774") == "2303.08774"

    def test_extra_field(self) -> None:
        assert extract_arxiv_id(extra="arXiv:2201.11903") == "2201.11903"

    def test_no_arxiv(self) -> None:
        assert extract_arxiv_id(url="https://example.com", doi="10.1000/xyz") is None

    def test_none_inputs(self) -> None:
        assert extract_arxiv_id() is None

    def test_old_format_id(self) -> None:
        assert extract_arxiv_id(url="https://arxiv.org/abs/cs/0612047") == "cs/0612047"

    def test_five_digit_id(self) -> None:
        assert extract_arxiv_id(url="https://arxiv.org/abs/2301.12345") == "2301.12345"

    def test_biorxiv_returns_none(self) -> None:
        """extract_arxiv_id should NOT match bioRxiv."""
        assert extract_arxiv_id(url="https://www.biorxiv.org/content/10.1101/2023.05.22.540599v1") is None


class TestExtractPreprintInfo:
    def test_arxiv_url(self) -> None:
        info = extract_preprint_info(url="https://arxiv.org/abs/1706.03762")
        assert info is not None
        assert info.source == "arxiv"
        assert info.preprint_id == "1706.03762"
        assert info.api_id == "arXiv:1706.03762"

    def test_arxiv_http(self) -> None:
        info = extract_preprint_info(url="http://arxiv.org/abs/2306.05813")
        assert info is not None
        assert info.source == "arxiv"
        assert info.preprint_id == "2306.05813"

    def test_biorxiv_url(self) -> None:
        info = extract_preprint_info(url="https://www.biorxiv.org/content/10.1101/2023.05.22.540599v1")
        assert info is not None
        assert info.source == "doi"
        assert info.preprint_id == "10.1101/2023.05.22.540599"
        assert info.api_id == "DOI:10.1101/2023.05.22.540599"

    def test_biorxiv_doi(self) -> None:
        info = extract_preprint_info(doi="10.1101/2023.05.22.540599")
        assert info is not None
        assert info.source == "doi"
        assert info.preprint_id == "10.1101/2023.05.22.540599"

    def test_medrxiv_url(self) -> None:
        info = extract_preprint_info(url="https://www.medrxiv.org/content/10.1101/2023.06.09.544397v1")
        assert info is not None
        assert info.source == "doi"

    def test_no_preprint(self) -> None:
        assert extract_preprint_info(url="https://nature.com/articles/123") is None

    def test_none_inputs(self) -> None:
        assert extract_preprint_info() is None

    def test_arxiv_takes_priority_over_biorxiv(self) -> None:
        """If both arXiv and bioRxiv patterns exist, arXiv wins (checked first)."""
        info = extract_preprint_info(url="https://arxiv.org/abs/2301.08745", doi="10.1101/2023.01.01.000001")
        assert info is not None
        assert info.source == "arxiv"


class TestPublicationStatus:
    def test_published(self) -> None:
        s = PublicationStatus(
            preprint_id="1706.03762",
            source="arxiv",
            title="Attention Is All You Need",
            is_published=True,
            venue="NeurIPS",
            doi="10.5555/3295222.3295349",
        )
        assert s.is_published
        assert s.venue == "NeurIPS"

    def test_not_published(self) -> None:
        s = PublicationStatus(
            preprint_id="2301.08745",
            source="arxiv",
            title="Some Paper",
            is_published=False,
        )
        assert not s.is_published
        assert s.venue is None
        assert s.doi is None

    def test_biorxiv_published(self) -> None:
        s = PublicationStatus(
            preprint_id="10.1101/2023.05.22.540599",
            source="doi",
            title="Some Bio Paper",
            is_published=True,
            journal_name="Nature Methods",
            doi="10.1038/s41592-023-12345-6",
        )
        assert s.is_published
        assert s.journal_name == "Nature Methods"


class TestSemanticScholarTitleSearch:
    def test_search_by_title_uses_fetch_and_returns_first_match(self) -> None:
        client = SemanticScholarClient(api_key=None)
        client._fetch = MagicMock(  # type: ignore[method-assign]
            return_value={
                "data": [
                    {
                        "title": "Attention Is All You Need",
                        "externalIds": {"DOI": "10.5555/3295222.3295349"},
                        "venue": "NeurIPS",
                        "publicationDate": "2017-06-12",
                        "authors": [{"name": "Ashish Vaswani"}, {"name": "Noam Shazeer"}],
                        "abstract": "Transformer paper.",
                        "url": "https://www.semanticscholar.org/paper/x",
                    }
                ]
            }
        )

        result = client.search_by_title("Attention Is All You Need")

        assert result is not None
        assert result["title"] == "Attention Is All You Need"
        called_url = client._fetch.call_args[0][0]  # type: ignore[attr-defined]
        assert "/paper/search?" in called_url
        assert "fields=" in called_url
        client.close()

    def test_search_by_title_returns_none_for_empty_results(self) -> None:
        client = SemanticScholarClient(api_key=None)
        client._fetch = MagicMock(return_value={"data": []})  # type: ignore[method-assign]
        assert client.search_by_title("Missing Paper") is None
        client.close()
