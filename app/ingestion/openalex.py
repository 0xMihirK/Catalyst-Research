"""
OpenAlex API client for fetching scholarly works.
Uses httpx for direct REST calls with inverted abstract reconstruction.
"""

import logging
from typing import Optional
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.config import OPENALEX_EMAIL

logger = logging.getLogger(__name__)

_BASE_URL = "https://api.openalex.org"
_DEFAULT_HEADERS = {}
if OPENALEX_EMAIL and OPENALEX_EMAIL != "your@email.com":
    _DEFAULT_HEADERS["User-Agent"] = f"CatalystResearch/0.1 (mailto:{OPENALEX_EMAIL})"

def reconstruct_abstract(inverted_index: Optional[dict]) -> str:
    """
    Reconstruct plaintext abstract from OpenAlex inverted abstract index.

    OpenAlex stores abstracts as {word: [position_indices]} due to publisher
    licensing. This function reassembles them into readable text.
    """
    if not inverted_index:
        return ""

    try:
        max_pos = max(max(positions) for positions in inverted_index.values())
        tokens = [""] * (max_pos + 1)
        for word, positions in inverted_index.items():
            for pos in positions:
                tokens[pos] = word
        return " ".join(tokens).strip()
    except (ValueError, TypeError):
        return ""

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.RequestError)),
    reraise=True,
)
def search_works(
    query: str,
    year_from: int = 2015,
    max_results: int = 25,
    study_types: Optional[list[str]] = None,
    min_citations: int = 0,
) -> list[dict]:
    """
    Search OpenAlex for scholarly works matching the query.

    Args:
        query: Natural language search query
        year_from: Minimum publication year
        max_results: Maximum results to return (max 200)
        study_types: Filter by work types (e.g., ["article"])
        min_citations: Minimum citation count

    Returns:
        List of work dicts with reconstructed abstracts
    """
    filters = [f"publication_year:>{year_from - 1}"]
    if study_types:
        types_str = "|".join(study_types)
        filters.append(f"type:{types_str}")
    if min_citations > 0:
        filters.append(f"cited_by_count:>{min_citations}")

    params = {
        "search": query,
        "filter": ",".join(filters),
        "per-page": min(max_results, 50),
        "select": (
            "id,title,abstract_inverted_index,authorships,"
            "publication_year,cited_by_count,doi,type,"
            "primary_topic,primary_location,open_access"
        ),
    }

    if OPENALEX_EMAIL and OPENALEX_EMAIL != "your@email.com":
        params["mailto"] = OPENALEX_EMAIL

    try:
        resp = httpx.get(
            f"{_BASE_URL}/works",
            params=params,
            headers=_DEFAULT_HEADERS,
            timeout=25.0,
        )
        resp.raise_for_status()
        data = resp.json()
        works = data.get("results", [])

        for work in works:
            inverted = work.get("abstract_inverted_index")
            work["abstract"] = reconstruct_abstract(inverted)

        logger.info(f"OpenAlex returned {len(works)} works for query: '{query[:50]}...'")
        return works

    except httpx.HTTPStatusError as e:
        logger.error(f"OpenAlex API error: {e.response.status_code} — {e.response.text[:200]}")
        return []
    except httpx.RequestError as e:
        logger.error(f"OpenAlex request failed: {e}")
        return []

def get_work_by_id(openalex_id: str) -> Optional[dict]:
    """Fetch a single work by its OpenAlex ID."""
    try:
        resp = httpx.get(
            f"{_BASE_URL}/works/{openalex_id}",
            headers=_DEFAULT_HEADERS,
            timeout=15.0,
        )
        resp.raise_for_status()
        work = resp.json()
        work["abstract"] = reconstruct_abstract(work.get("abstract_inverted_index"))
        return work
    except Exception as e:
        logger.error(f"Failed to fetch work {openalex_id}: {e}")
        return None

def search_works_paginated(
    query: str,
    year_from: int = 2015,
    total_results: int = 100,
    per_page: int = 50,
) -> list[dict]:
    """
    Fetch multiple pages of results from OpenAlex.
    """
    all_works = []
    page = 1

    while len(all_works) < total_results:
        remaining = total_results - len(all_works)
        batch_size = min(per_page, remaining, 50)

        filters = [f"publication_year:>{year_from - 1}"]
        params = {
            "search": query,
            "filter": ",".join(filters),
            "per-page": batch_size,
            "page": page,
            "select": (
                "id,title,abstract_inverted_index,authorships,"
                "publication_year,cited_by_count,doi,type,"
                "primary_topic,primary_location,open_access"
            ),
        }

        if OPENALEX_EMAIL and OPENALEX_EMAIL != "your@email.com":
            params["mailto"] = OPENALEX_EMAIL

        try:
            resp = httpx.get(
                f"{_BASE_URL}/works",
                params=params,
                headers=_DEFAULT_HEADERS,
                timeout=20.0,
            )
            resp.raise_for_status()
            data = resp.json()
            works = data.get("results", [])

            if not works:
                break

            for work in works:
                work["abstract"] = reconstruct_abstract(work.get("abstract_inverted_index"))

            all_works.extend(works)
            page += 1

        except Exception as e:
            logger.error(f"OpenAlex pagination error (page {page}): {e}")
            break

    logger.info(f"OpenAlex total fetched: {len(all_works)} works")
    return all_works[:total_results]
