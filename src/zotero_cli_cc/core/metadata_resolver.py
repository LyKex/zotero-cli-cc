"""Zotero metadata resolution via Crossref, arXiv, and Semantic Scholar.

The Zotero Web API's `create_items` endpoint does not auto-resolve DOIs into
full metadata (that is done by Zotero desktop's translator). When `zot add
--doi` posts a bare item, the result is an empty entry with only the DOI
field set. This module fills that gap by fetching the Crossref record for a
DOI and mapping it into the Zotero `journalArticle` field set, so the item
created by the API already has title/creators/journal/etc. populated.

arXiv inputs are resolved through the arXiv Atom API into Zotero `preprint`
metadata. Title-only lookup uses Semantic Scholar and shares the same client
behavior as `zot update-status`.
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import httpx

from zotero_cli_cc.core.semantic_scholar import SemanticScholarClient, extract_preprint_info

CROSSREF_API_BASE = "https://api.crossref.org/works"
ARXIV_API_BASE = "https://export.arxiv.org/api/query"
REQUEST_TIMEOUT = 15.0
USER_AGENT_BASE = "zotero-cli-cc (https://github.com/Agents365-ai/zotero-cli-cc)"


@dataclass(frozen=True)
class ResolvedMetadata:
    """Zotero-shaped resolved metadata plus the Zotero item type to create."""

    item_type: str
    fields: dict[str, Any]
    source: str
    identifier: str


class MetadataResolveError(Exception):
    """Raised when a metadata provider fails unexpectedly.

    Provider misses are NOT errors — callers receive None.
    """


def _user_agent() -> str:
    mailto = os.environ.get("ZOT_CROSSREF_MAILTO", "").strip()
    if mailto:
        return f"{USER_AGENT_BASE} (mailto:{mailto})"
    return USER_AGENT_BASE


_JATS_TAG_RE = re.compile(r"<[^>]+>")


def _strip_jats(text: str) -> str:
    """Crossref abstracts often arrive as JATS XML — flatten to plain text."""
    cleaned = _JATS_TAG_RE.sub("", text)
    # Collapse whitespace runs introduced by stripped tags.
    return re.sub(r"\s+", " ", cleaned).strip()


def _format_date(date_parts: list[list[int]] | None) -> str | None:
    """Crossref date-parts → ISO-ish string Zotero accepts (YYYY, YYYY-MM, YYYY-MM-DD)."""
    if not date_parts:
        return None
    parts = date_parts[0] if isinstance(date_parts[0], list) else date_parts
    if not parts:
        return None
    return "-".join(f"{int(p):02d}" if i > 0 else str(int(p)) for i, p in enumerate(parts))


def _map_creators(authors: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    if not authors:
        return []
    creators: list[dict[str, str]] = []
    for a in authors:
        given = (a.get("given") or "").strip()
        family = (a.get("family") or "").strip()
        if family or given:
            creators.append({"creatorType": "author", "firstName": given, "lastName": family})
            continue
        name = (a.get("name") or "").strip()
        if name:
            # Corporate / single-name authors (e.g. consortia).
            creators.append({"creatorType": "author", "name": name})
    return creators


def _split_person_name(name: str) -> dict[str, str]:
    name = re.sub(r"\s+", " ", name).strip()
    if not name:
        return {"creatorType": "author", "name": name}
    parts = name.split(" ")
    if len(parts) == 1:
        return {"creatorType": "author", "name": name}
    return {"creatorType": "author", "firstName": " ".join(parts[:-1]), "lastName": parts[-1]}


def _first_str(value: Any) -> str | None:
    """Crossref string fields are typically arrays-of-one — return the first non-empty entry."""
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str) and item.strip():
                return item.strip()
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def map_crossref_to_zotero(message: dict[str, Any]) -> dict[str, Any]:
    """Map a Crossref `message` object into a Zotero `journalArticle` field dict.

    Only fields actually present in Crossref are emitted, so callers can
    safely merge the result over a Zotero item template without overwriting
    template defaults with empty strings.
    """
    fields: dict[str, Any] = {}

    title = _first_str(message.get("title"))
    if title:
        fields["title"] = title

    creators = _map_creators(message.get("author"))
    if creators:
        fields["creators"] = creators

    container = _first_str(message.get("container-title"))
    if container:
        fields["publicationTitle"] = container

    short_container = _first_str(message.get("short-container-title"))
    if short_container and short_container != container:
        fields["journalAbbreviation"] = short_container

    for crossref_key, zotero_key in (("volume", "volume"), ("issue", "issue"), ("page", "pages")):
        val = message.get(crossref_key)
        if isinstance(val, str) and val.strip():
            fields[zotero_key] = val.strip()

    # Prefer print > online > issued for the canonical publication date.
    date = (
        _format_date(message.get("published-print", {}).get("date-parts"))
        or _format_date(message.get("published-online", {}).get("date-parts"))
        or _format_date(message.get("issued", {}).get("date-parts"))
    )
    if date:
        fields["date"] = date

    issn = _first_str(message.get("ISSN"))
    if issn:
        fields["ISSN"] = issn

    publisher = _first_str(message.get("publisher"))
    if publisher:
        fields["publisher"] = publisher

    language = _first_str(message.get("language"))
    if language:
        fields["language"] = language

    abstract = message.get("abstract")
    if isinstance(abstract, str) and abstract.strip():
        fields["abstractNote"] = _strip_jats(abstract)

    url = _first_str(message.get("URL"))
    if url:
        fields["url"] = url

    doi = _first_str(message.get("DOI"))
    if doi:
        fields["DOI"] = doi

    return fields


def _atom_text(entry: ET.Element, tag: str, ns: dict[str, str]) -> str | None:
    elem = entry.find(f"atom:{tag}", ns)
    if elem is None or elem.text is None:
        return None
    text = re.sub(r"\s+", " ", elem.text).strip()
    return text or None


def _arxiv_text(entry: ET.Element, tag: str, ns: dict[str, str]) -> str | None:
    elem = entry.find(f"arxiv:{tag}", ns)
    if elem is None or elem.text is None:
        return None
    text = re.sub(r"\s+", " ", elem.text).strip()
    return text or None


def _atom_date(value: str | None) -> str | None:
    if not value:
        return None
    return value[:10] if re.match(r"\d{4}-\d{2}-\d{2}", value) else value


def map_arxiv_to_zotero(entry: ET.Element, arxiv_id: str) -> dict[str, Any]:
    """Map one arXiv Atom `entry` into Zotero `preprint` fields."""
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    fields: dict[str, Any] = {
        "repository": "arXiv",
        "archiveID": f"arXiv:{arxiv_id}",
        "url": f"https://arxiv.org/abs/{arxiv_id}",
    }

    title = _atom_text(entry, "title", ns)
    if title:
        fields["title"] = title

    abstract = _atom_text(entry, "summary", ns)
    if abstract:
        fields["abstractNote"] = abstract

    date = _atom_date(_atom_text(entry, "published", ns))
    if date:
        fields["date"] = date

    authors: list[dict[str, str]] = []
    for author in entry.findall("atom:author", ns):
        name = _atom_text(author, "name", ns)
        if name:
            authors.append(_split_person_name(name))
    if authors:
        fields["creators"] = authors

    doi = _arxiv_text(entry, "doi", ns)
    if doi:
        fields["DOI"] = doi

    journal_ref = _arxiv_text(entry, "journal_ref", ns)
    if journal_ref:
        fields["extra"] = f"Journal reference: {journal_ref}"

    return fields


def resolve_arxiv(arxiv_id: str, *, timeout: float = REQUEST_TIMEOUT) -> dict[str, Any] | None:
    arxiv_id = re.sub(r"v\d+$", "", arxiv_id.strip(), flags=re.IGNORECASE)
    if not arxiv_id:
        raise MetadataResolveError("Empty arXiv ID")

    headers = {"User-Agent": _user_agent(), "Accept": "application/atom+xml"}
    try:
        resp = httpx.get(
            ARXIV_API_BASE,
            params={"id_list": arxiv_id},
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
        )
    except httpx.HTTPError as e:
        raise MetadataResolveError(f"arXiv request failed: {e}") from e

    if resp.status_code != 200:
        raise MetadataResolveError(f"arXiv returned HTTP {resp.status_code}")

    try:
        root = ET.fromstring(resp.text)
    except ET.ParseError as e:
        raise MetadataResolveError(f"arXiv returned invalid XML: {e}") from e

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entry = root.find("atom:entry", ns)
    if entry is None:
        return None
    return map_arxiv_to_zotero(entry, arxiv_id)


def map_semantic_scholar_to_zotero(paper: dict[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    title = paper.get("title")
    if isinstance(title, str) and title.strip():
        fields["title"] = title.strip()

    authors = paper.get("authors")
    if isinstance(authors, list):
        creators = []
        for author in authors:
            if isinstance(author, dict) and isinstance(author.get("name"), str):
                creators.append(_split_person_name(author["name"]))
        if creators:
            fields["creators"] = creators

    venue = paper.get("venue")
    if isinstance(venue, str) and venue.strip():
        fields["publicationTitle"] = venue.strip()

    pub_date = paper.get("publicationDate")
    if isinstance(pub_date, str) and pub_date.strip():
        fields["date"] = pub_date.strip()

    abstract = paper.get("abstract")
    if isinstance(abstract, str) and abstract.strip():
        fields["abstractNote"] = abstract.strip()

    url = paper.get("url")
    if isinstance(url, str) and url.strip():
        fields["url"] = url.strip()

    external_ids = paper.get("externalIds")
    if isinstance(external_ids, dict) and isinstance(external_ids.get("DOI"), str):
        fields["DOI"] = external_ids["DOI"].strip()
    return fields


def resolve_doi(doi: str, *, timeout: float = REQUEST_TIMEOUT) -> dict[str, Any] | None:
    """Look up a DOI in Crossref and return Zotero-shaped metadata.

    Returns:
        - dict of Zotero `journalArticle` fields (title, creators, ...) on success.
        - None if Crossref returns 404 (DOI genuinely unknown).

    Raises:
        MetadataResolveError on network failure, timeout, 5xx, malformed JSON,
        or any other unexpected response. Callers should treat this as
        "metadata could not be fetched — fall back to a bare item".
    """
    doi = doi.strip()
    if not doi:
        raise MetadataResolveError("Empty DOI")

    url = f"{CROSSREF_API_BASE}/{doi}"
    headers = {"User-Agent": _user_agent(), "Accept": "application/json"}
    try:
        resp = httpx.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    except httpx.HTTPError as e:
        raise MetadataResolveError(f"Crossref request failed: {e}") from e

    if resp.status_code == 404:
        return None
    if resp.status_code != 200:
        raise MetadataResolveError(f"Crossref returned HTTP {resp.status_code}")

    try:
        payload = resp.json()
    except ValueError as e:
        raise MetadataResolveError(f"Crossref returned invalid JSON: {e}") from e

    message = payload.get("message")
    if not isinstance(message, dict):
        raise MetadataResolveError("Crossref response missing 'message' object")
    return map_crossref_to_zotero(message)


def resolve_title(title: str, *, api_key: str | None = None) -> dict[str, Any] | None:
    client = SemanticScholarClient(api_key=api_key)
    try:
        paper = client.search_by_title(title)
    finally:
        client.close()
    if paper is None:
        return None
    fields = map_semantic_scholar_to_zotero(paper)
    return fields or None


def resolve_metadata(identifier: str, *, kind: str | None = None) -> ResolvedMetadata | None:
    """Resolve an identifier into Zotero metadata and item type.

    `kind` may be "doi", "url", or "title". Auto-detection handles arXiv
    before Crossref so arXiv DOI aliases create Zotero `preprint` items.
    """
    raw = identifier.strip()
    if not raw:
        raise MetadataResolveError("Empty metadata identifier")

    info = extract_preprint_info(
        url=raw if kind in (None, "url") else None,
        doi=raw if kind in (None, "doi") else None,
        extra=raw if kind is None else None,
    )
    if info and info.source == "arxiv":
        fields = resolve_arxiv(info.preprint_id)
        if fields is None:
            return None
        return ResolvedMetadata(item_type="preprint", fields=fields, source="arxiv", identifier=info.preprint_id)

    if kind == "title":
        fields = resolve_title(raw)
        if fields is None:
            return None
        return ResolvedMetadata(item_type="journalArticle", fields=fields, source="semantic_scholar", identifier=raw)

    if kind == "doi" or (kind is None and re.match(r"^10\.\d{4,9}/", raw, re.IGNORECASE)):
        fields = resolve_doi(raw)
        if fields is None:
            return None
        return ResolvedMetadata(item_type="journalArticle", fields=fields, source="crossref", identifier=raw)

    return None
