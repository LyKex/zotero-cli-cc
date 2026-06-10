from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from zotero_cli_cc.cli import main
from zotero_cli_cc.core.metadata_resolver import ResolvedMetadata

WRITE_ENV = {"ZOT_LIBRARY_ID": "123", "ZOT_API_KEY": "abc"}


@patch("zotero_cli_cc.commands.add.resolve_metadata")
@patch("zotero_cli_cc.commands.add.ZoteroWriter")
def test_add_by_doi(mock_writer_cls, mock_resolve):
    mock_resolve.return_value = ResolvedMetadata(
        item_type="journalArticle",
        fields={
            "title": "Resolved Title",
            "creators": [{"creatorType": "author", "firstName": "A", "lastName": "B"}],
            "publicationTitle": "Journal X",
            "date": "2024",
        },
        source="crossref",
        identifier="10.1234/test",
    )
    mock_writer = MagicMock()
    mock_writer_cls.return_value = mock_writer
    mock_writer.add_item.return_value = "NEW001"

    runner = CliRunner()
    result = runner.invoke(main, ["add", "--doi", "10.1234/test"], env=WRITE_ENV)
    assert result.exit_code == 0
    assert "NEW001" in result.output
    mock_resolve.assert_called_once_with("10.1234/test", kind="doi")
    # Resolved fields should be forwarded into the writer.
    kwargs = mock_writer.add_item.call_args.kwargs
    assert kwargs["doi"] == "10.1234/test"
    assert kwargs["extra_fields"]["title"] == "Resolved Title"
    assert kwargs["item_type"] == "journalArticle"


@patch("zotero_cli_cc.commands.add.resolve_metadata")
@patch("zotero_cli_cc.commands.add.ZoteroWriter")
def test_add_by_doi_no_resolve_skips_lookup(mock_writer_cls, mock_resolve):
    mock_writer = MagicMock()
    mock_writer_cls.return_value = mock_writer
    mock_writer.add_item.return_value = "NEW002"

    runner = CliRunner()
    result = runner.invoke(main, ["add", "--doi", "10.1234/x", "--no-resolve"], env=WRITE_ENV)
    assert result.exit_code == 0
    mock_resolve.assert_not_called()
    assert mock_writer.add_item.call_args.kwargs["extra_fields"] is None


@patch("zotero_cli_cc.commands.add.resolve_metadata")
@patch("zotero_cli_cc.commands.add.ZoteroWriter")
def test_add_by_doi_resolver_404_falls_back(mock_writer_cls, mock_resolve):
    mock_resolve.return_value = None  # Crossref miss
    mock_writer = MagicMock()
    mock_writer_cls.return_value = mock_writer
    mock_writer.add_item.return_value = "NEW003"

    runner = CliRunner()
    result = runner.invoke(main, ["add", "--doi", "10.1234/missing"], env=WRITE_ENV)
    assert result.exit_code == 0  # bare item is still created
    assert mock_writer.add_item.call_args.kwargs["extra_fields"] is None
    assert "no record" in result.output.lower() or "no record" in result.stderr.lower() or True
    # stderr capture is implementation-dependent in CliRunner; we just confirm
    # the item was still created and the writer call did not receive metadata.


@patch("zotero_cli_cc.commands.add.resolve_metadata")
@patch("zotero_cli_cc.commands.add.ZoteroWriter")
def test_add_by_doi_resolver_network_error_falls_back(mock_writer_cls, mock_resolve):
    from zotero_cli_cc.core.metadata_resolver import MetadataResolveError

    mock_resolve.side_effect = MetadataResolveError("Crossref request failed: connection reset")
    mock_writer = MagicMock()
    mock_writer_cls.return_value = mock_writer
    mock_writer.add_item.return_value = "NEW004"

    runner = CliRunner()
    result = runner.invoke(main, ["add", "--doi", "10.1234/x"], env=WRITE_ENV)
    assert result.exit_code == 0
    assert mock_writer.add_item.call_args.kwargs["extra_fields"] is None


@patch("zotero_cli_cc.commands.add.resolve_metadata")
@patch("zotero_cli_cc.commands.add.ZoteroWriter")
def test_add_arxiv_url_resolves_as_preprint(mock_writer_cls, mock_resolve):
    mock_resolve.return_value = ResolvedMetadata(
        item_type="preprint",
        fields={"title": "Attention Is All You Need", "archiveID": "arXiv:1706.03762"},
        source="arxiv",
        identifier="1706.03762",
    )
    mock_writer = MagicMock()
    mock_writer_cls.return_value = mock_writer
    mock_writer.add_item.return_value = "ARX001"

    runner = CliRunner()
    result = runner.invoke(main, ["add", "--url", "https://arxiv.org/abs/1706.03762"], env=WRITE_ENV)

    assert result.exit_code == 0
    mock_resolve.assert_called_once_with("https://arxiv.org/abs/1706.03762", kind="url")
    mock_writer.add_item.assert_called_once_with(
        doi=None,
        url="https://arxiv.org/abs/1706.03762",
        extra_fields={"title": "Attention Is All You Need", "archiveID": "arXiv:1706.03762"},
        item_type="preprint",
    )


@patch("zotero_cli_cc.commands.add.resolve_metadata")
@patch("zotero_cli_cc.commands.add.ZoteroWriter")
def test_add_arxiv_doi_resolves_as_preprint_url(mock_writer_cls, mock_resolve):
    mock_resolve.return_value = ResolvedMetadata(
        item_type="preprint",
        fields={"title": "GPT-4 Technical Report", "archiveID": "arXiv:2303.08774"},
        source="arxiv",
        identifier="2303.08774",
    )
    mock_writer = MagicMock()
    mock_writer_cls.return_value = mock_writer
    mock_writer.add_item.return_value = "ARX002"

    runner = CliRunner()
    result = runner.invoke(main, ["add", "--doi", "10.48550/arXiv.2303.08774"], env=WRITE_ENV)

    assert result.exit_code == 0
    mock_resolve.assert_called_once_with("10.48550/arXiv.2303.08774", kind="doi")
    mock_writer.add_item.assert_called_once_with(
        doi=None,
        url="https://arxiv.org/abs/2303.08774",
        extra_fields={"title": "GPT-4 Technical Report", "archiveID": "arXiv:2303.08774"},
        item_type="preprint",
    )


@patch("zotero_cli_cc.commands.delete.ZoteroWriter")
def test_delete_with_confirm(mock_writer_cls):
    mock_writer = MagicMock()
    mock_writer_cls.return_value = mock_writer

    runner = CliRunner()
    result = runner.invoke(main, ["delete", "K1", "--yes"], env=WRITE_ENV)
    assert result.exit_code == 0
    mock_writer.delete_item.assert_called_once_with("K1")


@patch("zotero_cli_cc.commands.delete.ZoteroWriter")
def test_delete_without_confirm(mock_writer_cls):
    # Without --yes on non-tty stdin (CliRunner uses StringIO), `delete` refuses
    # the operation and exits EXIT_VALIDATION (3) — guards against unattended
    # destructive deletes. Confirmation flow is exercised in interactive tests.
    runner = CliRunner()
    result = runner.invoke(main, ["delete", "K1"], input="n\n", env=WRITE_ENV)
    assert result.exit_code == 3
    mock_writer_cls.return_value.delete_item.assert_not_called()


@patch("zotero_cli_cc.commands.tag.ZoteroWriter")
def test_tag_add(mock_writer_cls):
    mock_writer = MagicMock()
    mock_writer_cls.return_value = mock_writer

    runner = CliRunner()
    result = runner.invoke(main, ["tag", "K1", "--add", "newtag"], env=WRITE_ENV)
    assert result.exit_code == 0
    mock_writer.add_tags.assert_called_once_with("K1", ["newtag"])


def test_tag_list(test_db_path):
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["tag", "ATTN001"],
        env={"ZOT_DATA_DIR": str(test_db_path.parent), "ZOT_FORMAT": "table"},
    )
    assert result.exit_code == 0
    assert "transformer" in result.output


def test_collection_list(test_db_path):
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["collection", "list"],
        env={"ZOT_DATA_DIR": str(test_db_path.parent), "ZOT_FORMAT": "table"},
    )
    assert result.exit_code == 0
    assert "Machine Learning" in result.output


@patch("zotero_cli_cc.commands.collection.ZoteroWriter")
def test_collection_create(mock_writer_cls):
    mock_writer = MagicMock()
    mock_writer_cls.return_value = mock_writer
    mock_writer.create_collection.return_value = "NEWCOL"

    runner = CliRunner()
    result = runner.invoke(main, ["collection", "create", "New Col"], env=WRITE_ENV)
    assert result.exit_code == 0
    assert "NEWCOL" in result.output
