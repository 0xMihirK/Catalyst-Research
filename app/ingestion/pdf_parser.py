"""
PDF parsing utility for extracting text from Open Access URLs.
"""

import io
import logging
import httpx
from typing import Optional
import pypdf

logger = logging.getLogger(__name__)

def fetch_and_parse_pdf(pdf_url: str, timeout: float = 15.0) -> Optional[str]:
    """
    Downloads a PDF over HTTP and extracts all text content.

    Args:
        pdf_url: URL to the raw PDF file
        timeout: HTTP request timeout
        
    Returns:
        Full text string, or None if download/parsing fails
    """
    if not pdf_url:
        return None

    try:
        from curl_cffi import requests as cffi_requests
        
        headers = {
            "Accept": "application/pdf,application/xhtml+xml,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        
        resp = cffi_requests.get(
            pdf_url, 
            headers=headers, 
            timeout=timeout, 
            impersonate="chrome120",
            allow_redirects=True
        )
        
        resp.raise_for_status()

        content_type = resp.headers.get("content-type", "").lower()
        if "html" in content_type or "xml" in content_type:
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(resp.content, "html.parser")
                for element in soup(["script", "style", "nav", "header", "footer"]):
                    element.extract()
                text = soup.get_text(separator="\n", strip=True)
                logger.info(f"Successfully scraped HTML text from {pdf_url}")
                return text
            except Exception as e:
                logger.debug(f"Failed to parse HTML from {pdf_url}: {e}")
                return None

        pdf_file = io.BytesIO(resp.content)
        reader = pypdf.PdfReader(pdf_file)
        
        pages = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
                
        full_text = "\n".join(pages)
        
        if not full_text.strip():
            logger.debug(f"Extracted PDF was empty: {pdf_url}")
            return None
            
        logger.info(f"Successfully parsed {len(reader.pages)} PDF pages from {pdf_url}")
        return full_text
        
    except Exception as e:
        logger.debug(f"Unexpected error fetching doc from {pdf_url}: {e}")
        return None
