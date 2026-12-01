"""
Part A: Reusable Medium Article Web Scraper.

Reads Medium article URLs from a CSV/text file (default: url_technology.csv) or
CLI arguments, extracts article metadata and content using Requests and
BeautifulSoup (with __APOLLO_STATE__ JSON support and HTML fallbacks), and
saves results incrementally to scrapping_results.csv.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import pandas as pd
import requests
import urllib3.util.connection as urllib3_cn
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter

# Prefer IPv4 to avoid slow multi-address IPv6 connect timeouts on dead custom domains
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

DEFAULT_INPUT_CSV = "url_technology.csv"
DEFAULT_OUTPUT_CSV = "scrapping_results.csv"
DEFAULT_FAILED_CSV = "failed_urls.csv"
DEFAULT_LIMIT = 15000

CSV_COLUMNS = [
    "url",
    "title",
    "subtitle",
    "text",
    "num_images",
    "image_urls",
    "external_links",
    "author_name",
    "author_url",
    "claps",
    "reading_time",
    "keywords",
]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

APOLLO_RE = re.compile(
    r"window\.__APOLLO_STATE__\s*=\s*(\{.*?\});?\s*</script>",
    re.DOTALL,
)
POST_HEX_ID_RE = re.compile(r"([0-9a-f]{10,12})(?:$|\?)")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("medium_scraper")

_thread_local = threading.local()
_domain_lock = threading.Lock()
_domain_conn_failures: dict[str, int] = {}
_DEAD_DOMAIN_THRESHOLD = 3
_PROTECTED_HOSTS = {"medium.com"}


def normalize_url(url: str) -> str:
    """Strip tracking query parameters like ?source=... while preserving clean URL."""
    url = str(url).strip()
    if not url:
        return ""
    parsed = urlparse(url)
    if not parsed.scheme:
        url = "https://" + url
        parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")


def is_external_link(href: str, article_host: str) -> bool:
    """Return True if href is an HTTP(S) URL pointing outside Medium and article_host."""
    if not href:
        return False
    parsed = urlparse(href.strip())
    if parsed.scheme not in ("http", "https"):
        return False
    link_host = parsed.netloc.lower()
    if not link_host:
        return False
    if link_host == article_host.lower():
        return False
    if link_host == "medium.com" or link_host.endswith(".medium.com"):
        return False
    return True


def _get_session() -> requests.Session:
    """Return a thread-local requests.Session with connection pooling (no hidden multi-retries)."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            }
        )
        adapter = HTTPAdapter(max_retries=0, pool_connections=32, pool_maxsize=32)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        _thread_local.session = session
    return session


def _extract_apollo_state(html: str) -> dict | None:
    """Parse window.__APOLLO_STATE__ JSON embedded in Medium HTML if present."""
    match = APOLLO_RE.search(html)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def _find_primary_post(apollo: dict, url: str) -> dict | None:
    """Locate the primary Post object in Apollo state matching the URL."""
    id_match = POST_HEX_ID_RE.search(url)
    if id_match:
        key = f"Post:{id_match.group(1)}"
        if key in apollo and isinstance(apollo[key], dict):
            return apollo[key]

    norm_target = normalize_url(url)
    for key, val in apollo.items():
        if key.startswith("Post:") and isinstance(val, dict):
            medium_url = val.get("mediumUrl") or val.get("canonicalUrl") or ""
            if normalize_url(medium_url) == norm_target:
                return val

    # Fallback: pick the Post entry that has bodyModel content
    for key, val in apollo.items():
        if key.startswith("Post:") and isinstance(val, dict):
            if any(k.startswith("content") for k in val):
                return val
    return None


def _parse_from_apollo(apollo: dict, url: str, article_host: str) -> dict | None:
    """Extract structured article fields from Medium's __APOLLO_STATE__."""
    post = _find_primary_post(apollo, url)
    if not post:
        return None

    title = (post.get("title") or "").strip()

    subtitle = ""
    for preview_key in ("extendedPreviewContent", "previewContent"):
        preview = post.get(preview_key)
        if isinstance(preview, dict) and preview.get("subtitle"):
            subtitle = str(preview["subtitle"]).strip()
            break

    # Extract paragraphs, images, and links from bodyModel
    paragraphs_text: list[str] = []
    image_urls: list[str] = []
    seen_imgs: set[str] = set()
    ext_links: set[str] = set()

    content_obj = None
    for k, v in post.items():
        if k.startswith("content") and isinstance(v, dict):
            content_obj = v
            break

    if content_obj:
        body_model = content_obj.get("bodyModel") or {}
        for ref in body_model.get("paragraphs") or []:
            para = apollo.get(ref.get("__ref", "")) if isinstance(ref, dict) else None
            if not isinstance(para, dict):
                continue
            ptype = para.get("type")
            ptext = (para.get("text") or "").strip()

            if ptype == "IMG":
                meta = para.get("metadata") or {}
                img_id = meta.get("id")
                if img_id:
                    img_url = f"https://miro.medium.com/v2/resize:fit:1400/{img_id}"
                    if img_url not in seen_imgs:
                        seen_imgs.add(img_url)
                        image_urls.append(img_url)
                if para.get("href") and is_external_link(para["href"], article_host):
                    ext_links.add(para["href"])
            elif ptext:
                paragraphs_text.append(ptext)

            for markup in para.get("markups") or []:
                if isinstance(markup, dict) and markup.get("type") == "A":
                    href = markup.get("href") or ""
                    if is_external_link(href, article_host):
                        ext_links.add(href)

    # Preview image fallback if bodyModel had none
    if not image_urls and isinstance(post.get("previewImage"), dict):
        img_id = post["previewImage"].get("id")
        if img_id:
            image_urls.append(f"https://miro.medium.com/v2/resize:fit:1400/{img_id}")

    # Author info
    author_name = ""
    author_url = ""
    creator_ref = post.get("creator")
    if isinstance(creator_ref, dict) and creator_ref.get("__ref"):
        user = apollo.get(creator_ref["__ref"]) or {}
        author_name = (user.get("name") or "").strip()
        username = (user.get("username") or "").strip()
        if username:
            author_url = f"https://medium.com/@{username}"

    claps = int(post.get("clapCount") or 0)
    raw_rt = post.get("readingTime")
    reading_time = round(float(raw_rt), 2) if raw_rt is not None else 0.0

    # Keywords / tags
    keywords_list: list[str] = []
    for tag_ref in post.get("tags") or []:
        if isinstance(tag_ref, dict) and tag_ref.get("__ref"):
            tag_obj = apollo.get(tag_ref["__ref"]) or {}
            tag_name = (tag_obj.get("displayTitle") or tag_obj.get("id") or "").strip()
            if tag_name:
                keywords_list.append(tag_name)

    return {
        "title": title,
        "subtitle": subtitle,
        "text": "\n".join(paragraphs_text).strip(),
        "num_images": len(image_urls),
        "image_urls": image_urls,
        "external_links_set": ext_links,
        "author_name": author_name,
        "author_url": author_url,
        "claps": claps,
        "reading_time": reading_time,
        "keywords_list": keywords_list,
    }


def _parse_int_from_text(text: str) -> int:
    """Parse counts like '1.2K' or '369' into an integer."""
    text = text.strip().upper().replace(",", "")
    match = re.search(r"(\d+(?:\.\d+)?)\s*([KM])?", text)
    if not match:
        return 0
    num = float(match.group(1))
    suffix = match.group(2)
    if suffix == "K":
        num *= 1000
    elif suffix == "M":
        num *= 1_000_000
    return int(num)


def _parse_from_html(soup: BeautifulSoup, article_host: str) -> dict:
    """Fallback HTML parser using BeautifulSoup when Apollo state is partial or absent."""
    def meta_val(*keys: str) -> str:
        for k in keys:
            tag = soup.find("meta", attrs={"property": k}) or soup.find(
                "meta", attrs={"name": k}
            )
            if tag and tag.get("content"):
                return str(tag["content"]).strip()
        return ""

    h1 = soup.find("h1")
    title = meta_val("og:title", "twitter:title") or (h1.get_text(strip=True) if h1 else "")

    h2 = soup.find("h2")
    subtitle = meta_val("og:description", "description") or (
        h2.get_text(strip=True) if h2 else ""
    )

    article_el = soup.find("article") or soup
    text_blocks: list[str] = []
    for el in article_el.find_all(["h1", "h2", "h3", "h4", "p", "li", "blockquote", "pre"]):
        txt = el.get_text(" ", strip=True)
        if txt:
            text_blocks.append(txt)

    image_urls: list[str] = []
    seen_imgs: set[str] = set()
    for img in article_el.find_all("img"):
        src = img.get("src") or img.get("data-src") or ""
        if not src:
            picture = img.find_parent("picture")
            if picture:
                source = picture.find("source")
                if source and source.get("srcset"):
                    src = source["srcset"].split(",")[0].strip().split(" ")[0]
        if src and src.startswith("http") and "resize:fill:64:64" not in src:
            if src not in seen_imgs:
                seen_imgs.add(src)
                image_urls.append(src)

    ext_links: set[str] = set()
    for a in article_el.find_all("a", href=True):
        href = str(a["href"]).strip()
        if is_external_link(href, article_host):
            ext_links.add(href)

    author_name = meta_val("author")
    author_url = meta_val("article:author")

    reading_time = 0.0
    rt_text = meta_val("twitter:data1")
    if rt_text:
        rt_match = re.search(r"(\d+(?:\.\d+)?)", rt_text)
        if rt_match:
            reading_time = float(rt_match.group(1))
    if reading_time == 0.0:
        rt_span = article_el.find(string=re.compile(r"\d+\s+min\s+read", re.I))
        if rt_span:
            rt_match = re.search(r"(\d+)", str(rt_span))
            if rt_match:
                reading_time = float(rt_match.group(1))

    claps = 0
    clap_btn = soup.find(attrs={"data-testid": "headerClapButton"}) or soup.find(
        "button", attrs={"aria-label": re.compile(r"clap", re.I)}
    )
    if clap_btn:
        claps = _parse_int_from_text(clap_btn.get_text(" ", strip=True))

    keywords_list: list[str] = []
    kw_meta = meta_val("keywords")
    if kw_meta:
        keywords_list.extend([k.strip() for k in kw_meta.split(",") if k.strip()])
    if not keywords_list:
        for a in article_el.find_all("a", href=re.compile(r"/tag/")):
            tag_txt = a.get_text(strip=True)
            if tag_txt and tag_txt not in keywords_list:
                keywords_list.append(tag_txt)

    return {
        "title": title,
        "subtitle": subtitle,
        "text": "\n".join(text_blocks).strip(),
        "num_images": len(image_urls),
        "image_urls": image_urls,
        "external_links_set": ext_links,
        "author_name": author_name,
        "author_url": author_url,
        "claps": claps,
        "reading_time": reading_time,
        "keywords_list": keywords_list,
    }


def parse_article_html(html: str, url: str) -> dict:
    """
    Parse a Medium article's HTML into the standardized 12-column dictionary.
    Combines __APOLLO_STATE__ structured data with BeautifulSoup HTML fallbacks.
    """
    article_host = urlparse(url).netloc
    soup = BeautifulSoup(html, "lxml")
    html_data = _parse_from_html(soup, article_host)
    apollo = _extract_apollo_state(html)
    apollo_data = _parse_from_apollo(apollo, url, article_host) if apollo else None

    if apollo_data:
        title = apollo_data["title"] or html_data["title"]
        subtitle = apollo_data["subtitle"] or html_data["subtitle"]
        text = apollo_data["text"] if len(apollo_data["text"]) >= len(html_data["text"]) * 0.5 else html_data["text"]
        if not text:
            text = html_data["text"] or subtitle
        image_urls = apollo_data["image_urls"] or html_data["image_urls"]
        ext_links = apollo_data["external_links_set"] | html_data["external_links_set"]
        author_name = apollo_data["author_name"] or html_data["author_name"]
        author_url = apollo_data["author_url"] or html_data["author_url"]
        claps = apollo_data["claps"] if apollo_data["claps"] > 0 else html_data["claps"]
        reading_time = (
            apollo_data["reading_time"]
            if apollo_data["reading_time"] > 0
            else html_data["reading_time"]
        )
        keywords_list = apollo_data["keywords_list"] or html_data["keywords_list"]
    else:
        title = html_data["title"]
        subtitle = html_data["subtitle"]
        text = html_data["text"]
        image_urls = html_data["image_urls"]
        ext_links = html_data["external_links_set"]
        author_name = html_data["author_name"]
        author_url = html_data["author_url"]
        claps = html_data["claps"]
        reading_time = html_data["reading_time"]
        keywords_list = html_data["keywords_list"]

    return {
        "url": normalize_url(url),
        "title": title,
        "subtitle": subtitle,
        "text": text,
        "num_images": len(image_urls),
        "image_urls": " | ".join(image_urls),
        "external_links": len(ext_links),
        "author_name": author_name,
        "author_url": author_url,
        "claps": int(claps),
        "reading_time": round(float(reading_time), 2),
        "keywords": ", ".join(dict.fromkeys(keywords_list)),
    }


def _is_domain_dead(host: str) -> bool:
    if host in _PROTECTED_HOSTS or host.endswith(".medium.com"):
        return False
    with _domain_lock:
        return _domain_conn_failures.get(host, 0) >= _DEAD_DOMAIN_THRESHOLD


def _record_domain_result(host: str, conn_failed: bool) -> None:
    if host in _PROTECTED_HOSTS or host.endswith(".medium.com"):
        return
    with _domain_lock:
        if conn_failed:
            _domain_conn_failures[host] = _domain_conn_failures.get(host, 0) + 1
        else:
            _domain_conn_failures[host] = 0


def scrape_single_url(
    url: str,
    timeout: tuple[int, int] | int = (4, 8),
    max_rate_limit_retries: int = 2,
) -> tuple[dict | None, str | None]:
    """
    Fetch and parse one URL. Returns (record, None) on success or (None, error_msg) on failure.
    """
    clean_url = normalize_url(url)
    if not clean_url:
        return None, "empty_url"

    host = urlparse(clean_url).netloc.lower()
    if _is_domain_dead(host):
        return None, f"dead_domain:{host}"

    session = _get_session()
    for attempt in range(max_rate_limit_retries + 1):
        try:
            resp = session.get(clean_url, timeout=timeout, allow_redirects=True)
            _record_domain_result(host, conn_failed=False)
            if resp.status_code == 429:
                if attempt < max_rate_limit_retries:
                    retry_after = float(resp.headers.get("Retry-After", 3 * (attempt + 1)))
                    time.sleep(min(retry_after, 12))
                    continue
                return None, "http_429_rate_limited"
            if resp.status_code >= 500 and attempt == 0:
                time.sleep(1.0)
                continue
            if resp.status_code != 200:
                return None, f"http_{resp.status_code}"

            record = parse_article_html(resp.text, resp.url or clean_url)
            record["url"] = clean_url
            if not record["title"] and not record["text"]:
                return None, "empty_content"
            return record, None
        except (requests.ConnectTimeout, requests.ConnectionError) as exc:
            _record_domain_result(host, conn_failed=True)
            return None, f"conn_error:{type(exc).__name__}"
        except requests.RequestException as exc:
            if attempt == 0:
                time.sleep(0.5)
                continue
            return None, f"request_error:{type(exc).__name__}"
        except Exception as exc:  # noqa: BLE001
            return None, f"parse_error:{type(exc).__name__}"

    return None, "unknown_error"


def load_urls_from_source(
    input_path: str | Path | None = None,
    extra_urls: Iterable[str] | None = None,
) -> list[str]:
    """
    Load URLs from a CSV file (with 'url' column or first column), a plain-text
    file (one URL per line), and/or explicit CLI URLs, preserving order & uniqueness.
    """
    raw_urls: list[str] = []

    if input_path:
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Input URL file not found: {path}")
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            col = "url" if "url" in df.columns else df.columns[0]
            raw_urls.extend(df[col].dropna().astype(str).tolist())
        else:
            with path.open("r", encoding="utf-8") as f:
                raw_urls.extend([line.strip() for line in f if line.strip()])

    if extra_urls:
        raw_urls.extend([u.strip() for u in extra_urls if u.strip()])

    seen: set[str] = set()
    unique_urls: list[str] = []
    for u in raw_urls:
        norm = normalize_url(u)
        if norm and norm not in seen:
            seen.add(norm)
            unique_urls.append(norm)
    return unique_urls


def _load_existing_urls(csv_path: Path) -> set[str]:
    """Read already-processed URLs from an existing CSV so scraping can resume/append."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    try:
        df = pd.read_csv(csv_path, usecols=["url"])
        return {normalize_url(u) for u in df["url"].dropna().astype(str)}
    except Exception:  # noqa: BLE001
        return set()


def _append_rows(csv_path: Path, rows: list[dict], columns: list[str]) -> None:
    """Append rows to a CSV file, writing header only if file does not yet exist or is empty."""
    if not rows:
        return
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(
        csv_path,
        mode="a",
        header=write_header,
        index=False,
        encoding="utf-8",
    )


def run_scraper(
    input_path: str | Path | None = DEFAULT_INPUT_CSV,
    output_path: str | Path = DEFAULT_OUTPUT_CSV,
    failed_path: str | Path | None = DEFAULT_FAILED_CSV,
    extra_urls: Iterable[str] | None = None,
    limit: int | None = DEFAULT_LIMIT,
    workers: int = 20,
    timeout: int = 8,
    checkpoint_every: int = 50,
    retry_failed: bool = False,
) -> dict:
    """
    Scrape articles from input source + extra URLs and save incrementally to CSV.
    Skips URLs already present in output_path (and failed_path unless retry_failed=True).
    """
    out_csv = Path(output_path)
    fail_csv = Path(failed_path) if failed_path else None

    all_urls = load_urls_from_source(input_path=input_path, extra_urls=extra_urls)
    if limit is not None and limit > 0:
        all_urls = all_urls[:limit]

    done_urls = _load_existing_urls(out_csv)
    failed_urls = set() if retry_failed or not fail_csv else _load_existing_urls(fail_csv)
    skip_urls = done_urls | failed_urls

    pending_urls = [u for u in all_urls if u not in skip_urls]
    logger.info(
        "Total target URLs: %d | Already scraped: %d | Previously failed: %d | Pending: %d",
        len(all_urls),
        len(done_urls),
        len(failed_urls),
        len(pending_urls),
    )

    if not pending_urls:
        return {
            "total_target": len(all_urls),
            "pending": 0,
            "scraped_now": 0,
            "failed_now": 0,
        }

    success_buffer: list[dict] = []
    failed_buffer: list[dict] = []
    scraped_now = 0
    failed_now = 0
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        req_timeout = (4, timeout)
        future_map = {
            executor.submit(scrape_single_url, url, req_timeout): url
            for url in pending_urls
        }
        processed = 0
        for future in as_completed(future_map):
            url = future_map[future]
            processed += 1
            try:
                record, err = future.result()
            except Exception as exc:  # noqa: BLE001
                record, err = None, f"future_error:{type(exc).__name__}"

            if record is not None:
                success_buffer.append(record)
                scraped_now += 1
            else:
                failed_buffer.append({"url": url, "error": err or "unknown"})
                failed_now += 1

            if len(success_buffer) >= checkpoint_every:
                _append_rows(out_csv, success_buffer, CSV_COLUMNS)
                success_buffer.clear()
            if fail_csv and len(failed_buffer) >= checkpoint_every:
                _append_rows(fail_csv, failed_buffer, ["url", "error"])
                failed_buffer.clear()

            if processed % 50 == 0 or processed == len(pending_urls):
                elapsed = max(time.time() - start_time, 0.001)
                rate = processed / elapsed
                eta_min = (len(pending_urls) - processed) / max(rate, 0.01) / 60.0
                logger.info(
                    "Progress: %d/%d (ok=%d, fail=%d) | %.2f URLs/s | ETA: %.1f min",
                    processed,
                    len(pending_urls),
                    scraped_now,
                    failed_now,
                    rate,
                    eta_min,
                )

    _append_rows(out_csv, success_buffer, CSV_COLUMNS)
    if fail_csv:
        _append_rows(fail_csv, failed_buffer, ["url", "error"])

    return {
        "total_target": len(all_urls),
        "pending": len(pending_urls),
        "scraped_now": scraped_now,
        "failed_now": failed_now,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scrape Medium articles into scrapping_results.csv (resumable & reusable)."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_CSV,
        help="Path to CSV or TXT file containing article URLs (default: url_technology.csv).",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_CSV,
        help="Output CSV path (default: scrapping_results.csv).",
    )
    parser.add_argument(
        "--failed-log",
        default=DEFAULT_FAILED_CSV,
        help="CSV path to log failed/unreachable URLs (default: failed_urls.csv).",
    )
    parser.add_argument(
        "--url",
        action="append",
        dest="extra_urls",
        help="Add one or more new article URLs directly (can be passed multiple times).",
    )
    parser.add_argument(
        "--no-input-file",
        action="store_true",
        help="Ignore --input file and scrape only URLs passed via --url.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="Maximum number of URLs to process from input (default: 15000; pass 0 for all).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=20,
        help="Number of concurrent worker threads (default: 20).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=8,
        help="HTTP read timeout in seconds (default: 8).",
    )
    parser.add_argument(
        "--checkpoint",
        type=int,
        default=50,
        help="Save progress to CSV every N scraped articles (default: 50).",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Re-attempt URLs previously recorded in failed_urls.csv.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    input_path = None if args.no_input_file else args.input
    limit = None if args.limit == 0 else args.limit

    stats = run_scraper(
        input_path=input_path,
        output_path=args.output,
        failed_path=args.failed_log,
        extra_urls=args.extra_urls,
        limit=limit,
        workers=args.workers,
        timeout=args.timeout,
        checkpoint_every=args.checkpoint,
        retry_failed=args.retry_failed,
    )
    logger.info("Finished scraping: %s", stats)


if __name__ == "__main__":
    main()
