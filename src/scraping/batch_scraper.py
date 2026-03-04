from __future__ import annotations

import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from newspaper import Article, Config

from src.config import BASE_URL, BATCH_ARCHIVE_URL, IMAGES_DIR, RAW_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/91.0.4472.124 Safari/537.36"
    )
}


MIN_IMAGE_FILENAME_LEN = 5
SKIP_IMAGE_PATTERNS = {"logo", "icon", "favicon", "avatar", "badge", "sprite", "pixel", "tracking"}


@dataclass
class BatchArticle:
    url: str
    title: str
    text: str
    top_image_url: Optional[str] = None
    local_image_path: Optional[str] = None
    image_urls: Optional[List[str]] = None
    local_image_paths: Optional[List[str]] = None


def fetch_html(url: str, timeout: int = 20) -> Optional[str]:
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        if response.status_code == 429:
            logger.warning("Rate limit hit (429) for %s; sleeping 60s", url)
            time.sleep(60)
            return None
        response.raise_for_status()
        return response.text
    except Exception as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None


def parse_archive_page(html: str) -> List[str]:
    soup = BeautifulSoup(html, "html.parser")
    links: List[str] = []

    for anchor in soup.select("article a[href^='/the-batch/issue']"):
        href = anchor.get("href")
        if not href:
            continue
        links.append(urljoin(BASE_URL, href))

    seen: set[str] = set()
    unique_links: List[str] = []
    for link in links:
        if link in seen:
            continue
        seen.add(link)
        unique_links.append(link)
    return unique_links


def download_image(url: str, dest_dir: Path = IMAGES_DIR, prefix: str = "") -> Optional[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)

    filename = url.split("/")[-1].split("?")[0]
    if not filename or len(filename) > 80:
        filename = "image.jpg"
    if prefix:
        filename = f"{prefix}_{filename}"

    dst = dest_dir / filename
    if dst.exists():
        return dst

    try:
        response = requests.get(url, headers=HEADERS, stream=True, timeout=20)
        response.raise_for_status()
        with open(dst, "wb") as handle:
            for chunk in response.iter_content(1024):
                handle.write(chunk)
        return dst
    except Exception as exc: 
        logger.warning("Failed to download image %s: %s", url, exc)
        return None


def _is_useful_image_url(url: str) -> bool:
    if not url or url.startswith("data:"):
        return False
    parsed = urlparse(url)
    path_lower = parsed.path.lower()
    filename = path_lower.split("/")[-1]
    if len(filename) < MIN_IMAGE_FILENAME_LEN:
        return False
    if any(skip in path_lower for skip in SKIP_IMAGE_PATTERNS):
        return False
    valid_exts = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg")
    if not any(filename.endswith(ext) for ext in valid_exts):
        if "image" not in parsed.path.lower():
            return False
    return True


def scrape_article(url: str) -> Optional[BatchArticle]:
    config = Config()
    config.browser_user_agent = HEADERS["User-Agent"]
    config.request_timeout = 20

    article = Article(url, config=config)
    try:
        article.download()
        article.parse()
    except Exception as exc: 
        logger.warning("Failed to parse article %s: %s", url, exc)
        return None

    if not article.text or len(article.text) < 100:
        return None

    all_image_urls: List[str] = []
    seen: set[str] = set()
    for img_url in (article.images or set()):
        if img_url in seen or not _is_useful_image_url(img_url):
            continue
        seen.add(img_url)
        all_image_urls.append(img_url)

    return BatchArticle(
        url=url,
        title=article.title or "",
        text=article.text or "",
        top_image_url=article.top_image,
        image_urls=all_image_urls,
    )


def scrape_batch_archive(limit: int = 10) -> None:
    articles: List[BatchArticle] = []
    page = 1
    empty_pages_in_a_row = 0

    while len(articles) < limit and empty_pages_in_a_row < 5:
        current_url = f"{BATCH_ARCHIVE_URL}?page={page}" if page > 1 else BATCH_ARCHIVE_URL
        logger.info("Checking archive page %s", page)

        html = fetch_html(current_url)
        if not html:
            empty_pages_in_a_row += 1
            page += 1
            continue

        page_links = parse_archive_page(html)
        if not page_links:
            logger.info("No links found on archive page %s", page)
            empty_pages_in_a_row += 1
            break

        logger.info("Found %d candidate links on page %s", len(page_links), page)

        added_on_page = 0
        for url in page_links:
            if len(articles) >= limit:
                break
            if any(article.url == url for article in articles):
                continue

            scraped = scrape_article(url)
            if not scraped:
                continue

            art_prefix = f"art{len(articles)}"
            if scraped.top_image_url:
                local_image = download_image(scraped.top_image_url, prefix=art_prefix)
                scraped.local_image_path = str(local_image) if local_image else None

            local_paths: List[str] = []
            for img_url in (scraped.image_urls or []):
                local_img = download_image(img_url, prefix=art_prefix)
                if local_img:
                    local_paths.append(str(local_img))
            scraped.local_image_paths = local_paths if local_paths else None
            logger.info("  Downloaded %d images for article", len(local_paths))

            articles.append(scraped)
            added_on_page += 1
            logger.info("Saved article %d/%d: %s", len(articles), limit, scraped.title)

            time.sleep(random.uniform(2.0, 5.0))

        empty_pages_in_a_row = 0 if added_on_page else empty_pages_in_a_row + 1
        page += 1

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / "articles.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump([asdict(article) for article in articles], handle, ensure_ascii=False, indent=2)

    logger.info("Completed. Saved %d articles to %s", len(articles), out_path)


if __name__ == "__main__":
    limit_str = os.getenv("SCRAPER_ARTICLE_LIMIT", "50")
    try:
        limit = int(limit_str)
    except ValueError:
        limit = 50
    scrape_batch_archive(limit=limit)