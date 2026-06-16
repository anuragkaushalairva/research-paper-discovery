"""Step 1 — fetch papers from the arXiv API.

Each paper carries either its full PDF text (if USE_FULL_TEXT and parsing
succeeds) or its abstract as a graceful fallback, so the pipeline never stalls
on a single bad download.
"""
from __future__ import annotations

import logging
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List

import arxiv

import config

# Polite UA — arxiv.org rejects the default urllib agent on PDF endpoints.
_HTTP_HEADERS = {"User-Agent": "research-paper-discovery/1.0 (+https://arxiv.org)"}

logger = logging.getLogger(__name__)


@dataclass
class Paper:
    entry_id: str
    title: str
    authors: List[str]
    summary: str
    pdf_url: str
    published: str
    text: str = ""               # full text or abstract fallback
    source: str = "abstract"     # "full_text" | "abstract"

    @property
    def short_id(self) -> str:
        # e.g. http://arxiv.org/abs/2401.01234v1 -> 2401.01234v1
        return self.entry_id.rsplit("/", 1)[-1]


def _safe_filename(short_id: str) -> str:
    return short_id.replace("/", "_").replace(":", "_") + ".pdf"


def _download_pdf(url: str, dest: Path) -> None:
    """Download a PDF from `url` to `dest`. Raises on failure.

    arxiv>=4.0 removed Result.download_pdf, so we fetch pdf_url directly.
    """
    req = urllib.request.Request(url, headers=_HTTP_HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh)


def _extract_pdf_text(path) -> str:
    """Parse a PDF to text. Returns "" on any failure."""
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.warning("pypdf not installed; cannot read full text.")
        return ""

    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
        return text
    except Exception as exc:  # corrupt/encrypted/etc.
        logger.warning("Failed to parse PDF %s: %s", path, exc)
        return ""


def fetch_papers(
    query: str = config.ARXIV_QUERY,
    max_results: int = config.NUM_PAPERS,
    use_full_text: bool = config.USE_FULL_TEXT,
) -> List[Paper]:
    """Fetch up to `max_results` papers for `query`.

    Raises RuntimeError if arXiv returns nothing (network/API problem),
    so the caller can fail fast with a clear message.
    """
    logger.info("Querying arXiv for %r (max_results=%d)...", query, max_results)
    client = arxiv.Client(page_size=max_results, delay_seconds=3, num_retries=3)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    try:
        results = list(client.results(search))
    except Exception as exc:
        raise RuntimeError(f"arXiv query failed: {exc}") from exc

    if not results:
        raise RuntimeError(
            f"arXiv returned 0 results for {query!r}. Check connectivity or query."
        )

    if use_full_text:
        config.PDF_DIR.mkdir(parents=True, exist_ok=True)

    papers: List[Paper] = []
    for result in results:
        paper = Paper(
            entry_id=result.entry_id,
            title=result.title.strip().replace("\n", " "),
            authors=[a.name for a in result.authors],
            summary=result.summary.strip().replace("\n", " "),
            pdf_url=result.pdf_url or "",
            published=str(result.published.date()) if result.published else "n/a",
        )

        text = ""
        if use_full_text and paper.pdf_url:
            try:
                dest = config.PDF_DIR / _safe_filename(paper.short_id)
                logger.info("Downloading PDF for %s...", paper.short_id)
                _download_pdf(paper.pdf_url, dest)
                text = _extract_pdf_text(dest)
            except Exception as exc:
                logger.warning("PDF download failed for %s: %s", paper.short_id, exc)

        if text:
            paper.text, paper.source = text, "full_text"
        else:
            paper.text, paper.source = paper.summary, "abstract"
            if use_full_text:
                logger.info("Falling back to abstract for %s.", paper.short_id)

        papers.append(paper)

    logger.info(
        "Fetched %d papers (%d full-text, %d abstract-only).",
        len(papers),
        sum(p.source == "full_text" for p in papers),
        sum(p.source == "abstract" for p in papers),
    )
    return papers


def load_local_papers(paths: List[str]) -> List[Paper]:
    """Load user-supplied papers from file paths or folders.

    Accepts .pdf, .txt, and .md (folders are searched recursively). Returns
    Paper objects compatible with chunk_papers; unreadable files are skipped.
    """
    papers: List[Paper] = []
    for raw in paths:
        raw = raw.strip().strip('"').strip("'")
        if not raw:
            continue
        root = Path(raw).expanduser()
        if not root.exists():
            logger.warning("Path not found, skipping: %s", root)
            continue

        files = (
            sorted(f for f in root.rglob("*") if f.is_file())
            if root.is_dir()
            else [root]
        )
        for f in files:
            suffix = f.suffix.lower()
            if suffix == ".pdf":
                text = _extract_pdf_text(f)
            elif suffix in (".txt", ".md"):
                try:
                    text = f.read_text(encoding="utf-8", errors="ignore")
                except Exception as exc:
                    logger.warning("Could not read %s: %s", f, exc)
                    text = ""
            else:
                continue  # unsupported type

            if not text.strip():
                logger.warning("No text extracted from %s, skipping.", f.name)
                continue

            papers.append(
                Paper(
                    entry_id=f.name,
                    title=f.stem,
                    authors=[],
                    summary="",
                    pdf_url=str(f),
                    published="local",
                    text=text,
                    source="user",
                )
            )
            logger.info("Loaded local paper: %s (%d chars)", f.name, len(text))

    return papers
