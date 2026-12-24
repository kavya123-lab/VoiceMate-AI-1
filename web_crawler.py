from collections import Counter, deque
from contextlib import contextmanager
import gzip
import hashlib
from html.parser import HTMLParser
import ipaddress
import json
import logging
import os
import posixpath
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse
import xml.etree.ElementTree as ET

import requests
from requests.adapters import HTTPAdapter

from config import Config
from pdf_processor import PDFError, _call_vision_ai, clean_extracted_text

logger = logging.getLogger(__name__)

_SKIP_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico", ".bmp", ".tiff",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".zip", ".rar",
    ".7z", ".tar", ".gz", ".mp3", ".wav", ".ogg", ".mp4", ".webm", ".avi",
    ".mov", ".css", ".js", ".mjs", ".woff", ".woff2", ".ttf", ".eot", ".json",
    ".xml",
}

_PRIORITY_KEYWORDS = (
    "about", "company", "service", "services", "product", "products",
    "pricing", "price", "plan", "plans", "package", "packages",
    "contact", "support", "help", "faq", "faqs", "solution", "solutions",
    "feature", "features", "policy", "refund", "terms", "privacy", "team",
    "course", "courses", "career", "careers", "portfolio", "work", "case",
)

_SKIP_PATH_KEYWORDS = (
    "/wp-json", "/wp-admin", "/wp-login", "/cart", "/checkout", "/my-account",
    "/login", "/signin", "/signup", "/register", "/auth", "/feed", "/rss",
    "/cdn-cgi/", "/tag/", "/author/",
)

_TRACKING_QUERY_PARAMS = {
    "fbclid", "gclid", "gbraid", "wbraid", "yclid", "mc_cid", "mc_eid",
    "ref", "ref_src", "_hsenc", "_hsmi", "igshid", "msclkid", "_gl", "mkt_tok",
    "srsltid", "si",
}

_PAGINATION_QUERY_KEYS = ("page", "p", "paged", "pg", "offset", "start")
_MAX_PAGES_PER_PAGINATION_SERIES = 10

_NON_CONTENT_IMG_KEYWORDS = (
    "logo", "favicon", "sprite", "icon", "badge", "pixel", "spacer",
    "avatar", "arrow", "spinner", "loader", "social", "whatsapp",
    "facebook", "linkedin", "twitter", "instagram", "youtube",
)

_GENERIC_ALT_VALUES = {
    "logo", "icon", "banner", "image", "photo", "img", "picture",
    "avatar", "thumbnail", "arrow", "close", "menu", "search",
}

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 VoiceMateKB/1.0"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,hi;q=0.8,gu;q=0.8",
}

_CHROME_REALISTIC_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

_crawl_session = requests.Session()
_crawl_session.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=8))
_crawl_session.mount("http://", HTTPAdapter(pool_connections=4, pool_maxsize=8))

_active_cdp_local = threading.local()


def _canonical_host(netloc):
    host = (netloc or "").split(":")[0].lower().strip()
    return host[4:] if host.startswith("www.") else host


def _strip_default_port(scheme, netloc):
    host, sep, port = (netloc or "").lower().partition(":")
    if not sep:
        return host
    if (scheme == "http" and port == "80") or (scheme == "https" and port == "443"):
        return host
    return f"{host}:{port}"


def _same_site(url_a, url_b):
    pa, pb = urlparse(url_a), urlparse(url_b)
    return _canonical_host(pa.netloc) == _canonical_host(pb.netloc)


def _normalize_url(raw_url):
    raw = (raw_url or "").strip()
    if not raw:
        raise PDFError("Please enter a website URL.", "invalid_url")

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = f"https://{raw}"

    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.netloc:
        raise PDFError("Please enter a valid http:// or https:// website URL.", "invalid_url")

    host = parsed.hostname
    if not host or ("." not in host and host != "localhost"):
        raise PDFError("Please enter a valid website domain (for example, https://example.com).", "invalid_url")

    netloc = _strip_default_port(scheme, parsed.netloc)
    path = posixpath.normpath(parsed.path) if parsed.path else "/"
    if not path.startswith("/"):
        path = f"/{path}"
    if parsed.path.endswith("/") and path != "/":
        path = path.rstrip("/")
    query = _clean_query_string(parsed.query)
    return urlunparse((scheme, netloc, path or "/", "", query, ""))


def _clean_query_string(raw_query):
    """Preserve meaningful query params (sorted) while stripping ad/analytics tracking params."""
    if not raw_query:
        return ""
    pairs = []
    for key, val in parse_qsl(raw_query, keep_blank_values=False):
        kl = key.lower().strip()
        if not kl or kl.startswith("utm_") or kl in _TRACKING_QUERY_PARAMS:
            continue
        pairs.append((key, val))
    if not pairs:
        return ""
    pairs.sort(key=lambda kv: (kv[0].lower(), kv[1]))
    return urlencode(pairs)


def _assert_public_host(url):
    """Block loopback, private network, and cloud-metadata addresses (SSRF protection)."""
    host = urlparse(url).hostname
    if not host:
        raise PDFError("Invalid website URL.", "invalid_url")
    if host.lower() in ("localhost", "localhost.localdomain"):
        raise PDFError("Localhost URLs cannot be crawled.", "invalid_url")

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise PDFError(f"Could not find website '{host}'. Check the URL and try again.", "crawl_failed")

    for info in infos:
        ip_str = info[4][0].split("%")[0]
        try:
            ip = ipaddress.ip_address(ip_str)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                raise PDFError("Private or internal network URLs cannot be crawled.", "invalid_url")
        except ValueError:
            continue


def _clean_crawl_url(base_url, href, root_url=None):
    """
    Resolve relative, protocol-relative, nested, and parameterized URLs into
    a canonical internal URL string, or return None if external / non-crawlable.
    """
    if not href:
        return None
    href = href.strip()
    if href.startswith(("#", "javascript:", "mailto:", "tel:", "data:", "sms:", "blob:")):
        return None

    joined = urljoin(base_url, href)
    parsed = urlparse(joined)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.netloc:
        return None

    anchor_site = root_url or base_url
    if not _same_site(anchor_site, joined):
        return None

    # Canonicalize http/https and www/non-www to match the crawled root when same site
    netloc = _strip_default_port(scheme, parsed.netloc)
    if root_url:
        rp = urlparse(root_url)
        if _canonical_host(netloc) == _canonical_host(rp.netloc):
            scheme = rp.scheme.lower()
            netloc = _strip_default_port(scheme, rp.netloc)

    path = posixpath.normpath(parsed.path) if parsed.path else "/"
    if not path.startswith("/"):
        path = f"/{path}"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    path_lower = path.lower()
    if any(path_lower.endswith(ext) for ext in _SKIP_EXTENSIONS):
        return None
    if any(kw in path_lower for kw in _SKIP_PATH_KEYWORDS):
        return None

    query = _clean_query_string(parsed.query)
    return urlunparse((scheme, netloc, path, "", query, ""))


def _pagination_series_key(url):
    """Return a canonical key if a URL represents a paginated page, else None."""
    parsed = urlparse(url)
    path = (parsed.path or "/").lower()

    # Pattern 1: /blog/page/2 or /products/p/3
    m = re.match(r"^(.*?)/(?:page|pg|p)/(\d+)$", path)
    if m:
        base_path = m.group(1) or "/"
        non_page_q = tuple(
            (k, v) for k, v in parse_qsl(parsed.query)
            if k.lower() not in _PAGINATION_QUERY_KEYS
        )
        return (base_path, non_page_q)

    # Pattern 2: ?page=2, ?paged=3, ?offset=20
    q_pairs = parse_qsl(parsed.query)
    has_page_param = any(
        k.lower() in _PAGINATION_QUERY_KEYS and v.isdigit()
        for k, v in q_pairs
    )
    if has_page_param:
        non_page_q = tuple(
            sorted((k.lower(), v) for k, v in q_pairs if k.lower() not in _PAGINATION_QUERY_KEYS)
        )
        return (path, non_page_q)
    return None


def _score_url(url):
    """Higher priority score for top-level core business pages (about, services, products, pricing, contact, faq)."""
    parsed = urlparse(url)
    path = (parsed.path or "/").lower()
    if path in ("", "/") and not parsed.query:
        return 200
    score = 0
    matched = 0
    for idx, kw in enumerate(_PRIORITY_KEYWORDS):
        if kw in path:
            score += max(15, 45 - idx * 2)
            matched += 1
            if matched >= 2:
                break
    depth = len([seg for seg in path.split("/") if seg])
    score -= depth * 18
    if parsed.query:
        score -= 10
    return score


def _flatten_jsonld(obj, out_lines):
    """Extract readable business facts from schema.org JSON-LD blocks."""
    if isinstance(obj, list):
        for item in obj:
            _flatten_jsonld(item, out_lines)
        return
    if not isinstance(obj, dict):
        return

    if "@graph" in obj:
        _flatten_jsonld(obj["@graph"], out_lines)

    item_type = obj.get("@type")
    if isinstance(item_type, list):
        item_type = ", ".join(str(t) for t in item_type)

    if item_type and "Question" in str(item_type):
        q = obj.get("name") or obj.get("text")
        ans_obj = obj.get("acceptedAnswer") or {}
        ans = ans_obj.get("text") if isinstance(ans_obj, dict) else None
        if q and ans:
            out_lines.append(f"Q: {clean_extracted_text(str(q))}")
            out_lines.append(f"A: {clean_extracted_text(str(ans))}")
        return

    interesting = (
        "name", "legalName", "description", "slogan", "telephone", "email",
        "url", "price", "priceCurrency", "priceRange", "openingHours",
        "streetAddress", "addressLocality", "addressRegion", "postalCode", "addressCountry",
    )
    parts = []
    for key in interesting:
        val = obj.get(key)
        if isinstance(val, (str, int, float)) and str(val).strip():
            parts.append(f"{key}: {str(val).strip()}")
    if parts:
        prefix = f"[{item_type}] " if item_type else ""
        out_lines.append(prefix + " | ".join(parts))

    for sub_key in ("address", "contactPoint", "offers", "mainEntity", "hasOfferCatalog", "itemListElement"):
        if sub_key in obj:
            _flatten_jsonld(obj[sub_key], out_lines)


def _pick_image_src(attr_map):
    """Select best usable image URL from src, data-src, or srcset attributes."""
    candidates = [
        attr_map.get("src"),
        attr_map.get("data-src"),
        attr_map.get("data-lazy-src"),
        attr_map.get("data-original"),
    ]
    for raw in candidates:
        val = (raw or "").strip()
        if val and not val.lower().startswith("data:image/svg"):
            return val

    for srcset_key in ("srcset", "data-srcset"):
        ss = (attr_map.get(srcset_key) or "").strip()
        if ss:
            first_item = ss.split(",")[0].strip().split()[0].strip()
            if first_item and not first_item.lower().startswith("data:image/svg"):
                return first_item
    return ""


class _StructuredHTMLParser(HTMLParser):
    """Parse HTML into clean structured text blocks, tables, image metadata, contact info, JSON-LD, and internal links."""

    _SKIP_TAGS = {"script", "style", "noscript", "template", "iframe", "canvas"}
    _BLOCK_CONTAINER_TAGS = {
        "div", "section", "article", "header", "footer", "main", "nav",
        "aside", "details", "summary", "figure",
    }
    _TEXT_BLOCK_TAGS = {
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "li", "dt", "dd", "blockquote", "address", "figcaption", "pre",
    }
    _INLINE_SEP_TAGS = {"span", "a", "button", "label", "strong", "b", "em", "i", "small"}

    def __init__(self, page_url, root_url=None):
        super().__init__(convert_charrefs=True)
        self.page_url = page_url
        self.base_url = page_url
        self.root_url = root_url or page_url
        self.title = ""
        self.meta_descriptions = []
        self.links = []
        self.pagination_links = []
        self.images = []
        self._seen_img_urls = set()
        self.contacts = []
        self.jsonld_lines = []
        self.blocks = []

        self._skip_depth = 0
        self._svg_depth = 0
        self._in_svg_text = False
        self._svg_text_buf = []

        self._in_title = False
        self._in_jsonld = False
        self._jsonld_buf = []
        self._title_buf = []

        self._block_tag = None
        self._block_buf = []

        # Table state
        self._in_table = False
        self._table_rows = []
        self._current_row = None
        self._cell_buf = None

    def _add_internal_link(self, raw_href, is_pagination=False):
        cleaned = _clean_crawl_url(self.base_url, raw_href, root_url=self.root_url)
        if cleaned:
            self.links.append(cleaned)
            if is_pagination:
                self.pagination_links.append(cleaned)

    def _append_inline_space(self):
        if self._cell_buf is not None:
            if self._cell_buf and not self._cell_buf[-1].endswith((" ", "\n", "\t")):
                self._cell_buf.append(" ")
        elif self._block_buf and not self._block_buf[-1].endswith((" ", "\n", "\t")):
            self._block_buf.append(" ")

    def _flush_block(self):
        text = " ".join("".join(self._block_buf).split()).strip()
        self._block_buf = []
        tag = self._block_tag
        self._block_tag = None
        if not text:
            return
        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.blocks.append(f"\n## {text}")
        elif tag == "li":
            self.blocks.append(f"- {text}")
        elif tag == "figcaption":
            self.blocks.append(f"[Caption]: {text}")
        else:
            self.blocks.append(text)

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag == "script":
            script_type = attr_map.get("type", "").lower()
            if "ld+json" in script_type:
                self._in_jsonld = True
                self._jsonld_buf = []
            else:
                self._skip_depth += 1
            return

        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return

        if tag == "svg":
            self._svg_depth += 1
            aria = " ".join((attr_map.get("aria-label") or "").split()).strip()
            if len(aria) >= 6 and aria.lower() not in _GENERIC_ALT_VALUES:
                self._append_inline_space()
                self._block_buf.append(aria)
                self._append_inline_space()
            return

        if self._svg_depth > 0:
            if tag in ("title", "desc"):
                self._in_svg_text = True
                self._svg_text_buf = []
            return

        if self._skip_depth > 0:
            return

        if tag == "base":
            base_href = (attr_map.get("href") or "").strip()
            if base_href:
                self.base_url = urljoin(self.page_url, base_href)
            return

        if tag == "title":
            self._in_title = True
            self._title_buf = []
            return

        if tag == "meta":
            name = (attr_map.get("name") or attr_map.get("property") or "").lower().strip()
            content = (attr_map.get("content") or "").strip()
            if content and name in (
                "description", "og:description", "twitter:description",
                "og:title", "twitter:title", "keywords",
            ):
                self.meta_descriptions.append(f"{name}: {content}")
            return

        if tag == "link":
            rel = (attr_map.get("rel") or "").lower().split()
            href = (attr_map.get("href") or "").strip()
            if href and ("next" in rel or "prev" in rel or "canonical" in rel):
                self._add_internal_link(href, is_pagination=("next" in rel))
            return

        # Support SPA clickable elements using data-href / data-url / data-to
        for d_attr in ("data-href", "data-url", "data-to"):
            d_val = (attr_map.get(d_attr) or "").strip()
            if d_val and (d_val.startswith("/") or d_val.startswith("http")):
                self._add_internal_link(d_val)

        if tag == "a":
            href = (attr_map.get("href") or "").strip()
            rel = (attr_map.get("rel") or "").lower().split()
            if href.startswith("mailto:"):
                addr = href[7:].split("?")[0].strip()
                if addr:
                    self.contacts.append(f"Email: {addr}")
            elif href.startswith("tel:"):
                tel = href[4:].strip()
                if tel:
                    self.contacts.append(f"Phone: {tel}")
            elif href:
                self._add_internal_link(href, is_pagination=("next" in rel))

        if tag == "img":
            alt = " ".join((attr_map.get("alt") or "").split()).strip()
            img_title = " ".join((attr_map.get("title") or "").split()).strip()
            desc_parts = []
            if len(alt) >= 6 and alt.lower() not in _GENERIC_ALT_VALUES:
                desc_parts.append(alt)
            if len(img_title) >= 6 and img_title.lower() not in _GENERIC_ALT_VALUES and img_title.lower() != alt.lower():
                desc_parts.append(img_title)
            if desc_parts:
                self._append_inline_space()
                self._block_buf.append(f"[Image: {' - '.join(desc_parts)}]")
                self._append_inline_space()

            raw_src = _pick_image_src(attr_map)
            if raw_src:
                abs_src = urljoin(self.base_url, raw_src)
                parsed_img = urlparse(abs_src)
                if parsed_img.scheme.lower() in ("http", "https") and abs_src not in self._seen_img_urls:
                    self._seen_img_urls.add(abs_src)
                    self.images.append({
                        "url": abs_src,
                        "alt": alt,
                        "title": img_title,
                    })
            return

        if tag == "table":
            self._flush_block()
            self._in_table = True
            self._table_rows = []
            return
        if self._in_table:
            if tag == "tr":
                self._current_row = []
                return
            if tag in ("td", "th") and self._current_row is not None:
                self._cell_buf = []
                return

        if tag == "br":
            if self._cell_buf is not None:
                self._cell_buf.append(" ")
            else:
                self._block_buf.append("\n")
            return

        if tag in self._INLINE_SEP_TAGS:
            self._append_inline_space()
            return

        if tag in self._TEXT_BLOCK_TAGS:
            self._flush_block()
            self._block_tag = tag
            return

        if tag in self._BLOCK_CONTAINER_TAGS or tag == "hr":
            self._flush_block()

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "script" and self._in_jsonld:
            self._in_jsonld = False
            raw_json = "".join(self._jsonld_buf).strip()
            self._jsonld_buf = []
            if raw_json:
                try:
                    _flatten_jsonld(json.loads(raw_json), self.jsonld_lines)
                except Exception:
                    pass
            return

        if tag in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return

        if self._svg_depth > 0:
            if tag in ("title", "desc") and self._in_svg_text:
                self._in_svg_text = False
                svg_txt = " ".join("".join(self._svg_text_buf).split()).strip()
                self._svg_text_buf = []
                if len(svg_txt) >= 5 and svg_txt.lower() not in _GENERIC_ALT_VALUES:
                    self._append_inline_space()
                    self._block_buf.append(svg_txt)
                    self._append_inline_space()
            elif tag == "svg":
                self._svg_depth -= 1
            return

        if self._skip_depth > 0:
            return

        if tag == "title":
            self._in_title = False
            self.title = " ".join("".join(self._title_buf).split()).strip()
            self._title_buf = []
            return

        if self._in_table:
            if tag in ("td", "th") and self._cell_buf is not None and self._current_row is not None:
                cell = " ".join("".join(self._cell_buf).split()).strip()
                self._current_row.append(cell)
                self._cell_buf = None
                return
            if tag == "tr" and self._current_row is not None:
                if any(self._current_row):
                    self._table_rows.append(" | ".join(c for c in self._current_row if c))
                self._current_row = None
                return
            if tag == "table":
                self._in_table = False
                if self._table_rows:
                    self.blocks.append("\n".join(self._table_rows))
                self._table_rows = []
                return

        if tag in self._INLINE_SEP_TAGS:
            self._append_inline_space()
            return

        if tag in self._TEXT_BLOCK_TAGS or tag in self._BLOCK_CONTAINER_TAGS:
            self._flush_block()

    def handle_data(self, data):
        if self._in_jsonld:
            self._jsonld_buf.append(data)
            return
        if self._svg_depth > 0:
            if self._in_svg_text:
                self._svg_text_buf.append(data)
            return
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_buf.append(data)
            return
        if self._cell_buf is not None:
            self._cell_buf.append(data)
            return
        self._block_buf.append(data)

    def finalize(self):
        self._flush_block()
        sections = []
        if self.title:
            sections.append(f"Page Title: {self.title}")
        if self.meta_descriptions:
            seen = set()
            for m in self.meta_descriptions:
                if m not in seen:
                    seen.add(m)
                    sections.append(m)
        if self.jsonld_lines:
            seen_j = set()
            for jl in self.jsonld_lines:
                if jl not in seen_j:
                    seen_j.add(jl)
                    sections.append(jl)
        if self.contacts:
            seen_c = set()
            for c in self.contacts:
                if c not in seen_c:
                    seen_c.add(c)
                    sections.append(c)

        seen_blocks = set()
        for blk in self.blocks:
            cleaned = clean_extracted_text(blk)
            if cleaned and cleaned not in seen_blocks:
                seen_blocks.add(cleaned)
                sections.append(cleaned)

        return clean_extracted_text("\n\n".join(sections))


def _fetch_url(url, timeout=15):
    """Fetch a URL safely, validating redirects against SSRF."""
    resp = _crawl_session.get(
        url,
        headers=_HEADERS,
        timeout=timeout,
        allow_redirects=True,
    )
    if resp.url and resp.url != url:
        _assert_public_host(resp.url)
    return resp


def _decode_sitemap_payload(resp):
    """Decode plain XML or gzip-compressed (.xml.gz) sitemap response body."""
    raw_bytes = getattr(resp, "content", None)
    if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
        data = bytes(raw_bytes)
        if data[:2] == b"\x1f\x8b":
            try:
                data = gzip.decompress(data)
            except Exception:
                pass
        return data.decode("utf-8", errors="ignore")
    return resp.text or ""


def _discover_sitemap_urls(root_url, timeout=10, max_sitemaps=25):
    """
    Recursively discover internal URLs from robots.txt, sitemap.xml,
    sitemap_index.xml, wp-sitemap.xml, and nested <sitemapindex> files.
    """
    parsed = urlparse(root_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    seed_candidates = []

    robots_sitemaps = []
    try:
        r_rob = _fetch_url(f"{origin}/robots.txt", timeout=min(5, timeout))
        if r_rob.status_code == 200 and r_rob.text:
            for line in r_rob.text.splitlines():
                if line.lower().startswith("sitemap:"):
                    sm = line.split(":", 1)[1].strip()
                    if sm and _same_site(origin, sm) and sm not in robots_sitemaps:
                        robots_sitemaps.append(sm)
    except Exception:
        pass

    fallback_candidates = [
        f"{origin}{p}" for p in ("/sitemap.xml", "/sitemap_index.xml", "/sitemap-index.xml", "/wp-sitemap.xml")
    ]
    if robots_sitemaps:
        seed_candidates = robots_sitemaps
    else:
        seed_candidates = [fallback_candidates[0]]
        remaining_fallbacks = deque(fallback_candidates[1:])

    discovered = []
    seen_urls = set()
    seen_sitemaps = set()
    sm_queue = deque((u, 0) for u in seed_candidates)
    found_valid_sitemap = False

    while (sm_queue or (not robots_sitemaps and not found_valid_sitemap and remaining_fallbacks)) and len(seen_sitemaps) < max_sitemaps:
        if not sm_queue:
            sm_queue.append((remaining_fallbacks.popleft(), 0))
        sm_url, depth = sm_queue.popleft()
        if sm_url in seen_sitemaps or depth > 3:
            continue
        seen_sitemaps.add(sm_url)

        try:
            r_sm = _fetch_url(sm_url, timeout=min(6, timeout))
            if r_sm.status_code != 200:
                continue
            xml_text = _decode_sitemap_payload(r_sm)
            if "<loc" not in xml_text.lower():
                continue
            root = ET.fromstring(xml_text.encode("utf-8", errors="ignore"))
        except Exception:
            continue

        found_valid_sitemap = True

        root_tag = root.tag.split("}")[-1].lower()
        if root_tag == "sitemapindex":
            for child_sm in root.iter():
                if child_sm.tag.split("}")[-1].lower() == "sitemap":
                    for sub in child_sm:
                        if sub.tag.split("}")[-1].lower() == "loc" and sub.text:
                            child_url = urljoin(sm_url, sub.text.strip())
                            if _same_site(origin, child_url) and child_url not in seen_sitemaps:
                                sm_queue.append((child_url, depth + 1))
            continue

        for elem in root.iter():
            if elem.tag.split("}")[-1].lower() != "loc" or not elem.text:
                continue
            loc = elem.text.strip()
            # Some custom XML feeds embed nested .xml sitemaps even without <sitemapindex>
            loc_path = (urlparse(loc).path or "").lower()
            if (loc_path.endswith(".xml") or loc_path.endswith(".xml.gz")) and _same_site(origin, loc):
                child_url = urljoin(sm_url, loc)
                if child_url not in seen_sitemaps and depth < 3:
                    sm_queue.append((child_url, depth + 1))
                continue

            cleaned = _clean_crawl_url(root_url, loc, root_url=root_url)
            if cleaned and cleaned not in seen_urls:
                seen_urls.add(cleaned)
                discovered.append(cleaned)

    return discovered


_BROWSER_CANDIDATES = (
    os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
    os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
    os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
    os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
    os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
    "google-chrome",
    "chromium",
    "chromium-browser",
    "microsoft-edge",
)

_SPA_MARKERS = (
    'id="root"', "id='root'",
    'id="app"', "id='app'",
    'id="__next"', "id='__next'",
    'type="module"', "react", "vite", "webpack", "__next_data__",
    "enable javascript", "requires javascript",
)


def _find_browser_executable():
    for cand in _BROWSER_CANDIDATES:
        if os.path.sep in cand or "/" in cand:
            if os.path.isfile(cand):
                return cand
        else:
            found = shutil.which(cand)
            if found:
                return found
    return None


class _CDPBrowser:
    """Persistent headless Chrome/Edge session controlled over Chrome DevTools Protocol (WebSocket)."""

    def __init__(self, exe):
        self.exe = exe
        self.profile_dir = None
        self.proc = None
        self.ws = None
        self.session_id = None
        self._msg_id = 0
        self._lock = threading.Lock()

    def start(self, startup_timeout=12):
        from websockets.sync.client import connect

        self.profile_dir = tempfile.mkdtemp(prefix="voicemate_cdp_")
        cmd = [
            self.exe,
            "--headless=new",
            "--remote-debugging-port=0",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--ignore-certificate-errors",
            "--disable-extensions",
            "--disable-background-networking",
            "--mute-audio",
            f"--user-data-dir={self.profile_dir}",
            "about:blank",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        ws_url_holder = []

        def _read_ws_url():
            if not self.proc or not self.proc.stderr:
                return
            for raw_line in iter(self.proc.stderr.readline, b""):
                line = raw_line.decode("utf-8", errors="ignore")
                m = re.search(r"DevTools listening on (ws://\S+)", line)
                if m:
                    ws_url_holder.append(m.group(1).strip())
                    return

        reader = threading.Thread(target=_read_ws_url, daemon=True)
        reader.start()
        reader.join(timeout=startup_timeout)

        if not ws_url_holder:
            raise RuntimeError("Headless browser did not expose a DevTools WebSocket endpoint.")

        self.ws = connect(
            ws_url_holder[0],
            max_size=32 * 1024 * 1024,
            open_timeout=10,
            close_timeout=2,
        )
        res = self._call("Target.createTarget", {"url": "about:blank"})
        target_id = res["targetId"]
        attached = self._call("Target.attachToTarget", {"targetId": target_id, "flatten": True})
        self.session_id = attached["sessionId"]

        self._call("Page.enable", {}, session_id=self.session_id)
        self._call("Runtime.enable", {}, session_id=self.session_id)
        try:
            self._call(
                "Network.setUserAgentOverride",
                {"userAgent": _CHROME_REALISTIC_UA},
                session_id=self.session_id,
            )
        except Exception:
            pass

    def _call(self, method, params=None, session_id=None, timeout=15):
        self._msg_id += 1
        req_id = self._msg_id
        payload = {"id": req_id, "method": method, "params": params or {}}
        if session_id:
            payload["sessionId"] = session_id
        self.ws.send(json.dumps(payload))

        deadline = time.monotonic() + timeout
        while True:
            remaining = max(0.2, deadline - time.monotonic())
            raw = self.ws.recv(timeout=remaining)
            msg = json.loads(raw)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} error: {msg['error']}")
                return msg.get("result") or {}

    def _eval_json(self, expression, timeout=8):
        res = self._call(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True},
            session_id=self.session_id,
            timeout=timeout,
        )
        exc = res.get("exceptionDetails")
        if exc:
            return None
        val = (res.get("result") or {}).get("value")
        if isinstance(val, str):
            try:
                return json.loads(val)
            except Exception:
                return None
        return val

    def render(self, url, timeout=20):
        with self._lock:
            if not self.ws or not self.session_id:
                return ""
            self._call("Page.navigate", {"url": url}, session_id=self.session_id, timeout=min(15, timeout))

            deadline = time.monotonic() + timeout
            complete_since = None
            last_text_len = -1
            stable_ticks = 0

            probe_expr = (
                "JSON.stringify({"
                "ready: document.readyState || '',"
                "textLen: (document.body && document.body.innerText) ? document.body.innerText.trim().length : 0,"
                "linkCount: document.querySelectorAll('a[href]').length"
                "})"
            )

            while time.monotonic() < deadline:
                time.sleep(0.25)
                state = self._eval_json(probe_expr, timeout=5) or {}
                ready = state.get("ready") == "complete"
                text_len = int(state.get("textLen") or 0)
                link_count = int(state.get("linkCount") or 0)

                if ready and complete_since is None:
                    complete_since = time.monotonic()

                if ready and (text_len > 120 or link_count >= 2):
                    if text_len == last_text_len:
                        stable_ticks += 1
                    else:
                        stable_ticks = 0
                        last_text_len = text_len
                    if stable_ticks >= 2 and (time.monotonic() - (complete_since or time.monotonic())) >= 0.45:
                        break
                elif complete_since is not None and (time.monotonic() - complete_since) >= 4.0:
                    break

            dom_res = self._call(
                "Runtime.evaluate",
                {
                    "expression": "document.documentElement ? document.documentElement.outerHTML : ''",
                    "returnByValue": True,
                },
                session_id=self.session_id,
                timeout=10,
            )
            return (dom_res.get("result") or {}).get("value") or ""

    def close(self):
        try:
            if self.ws is not None:
                self.ws.close()
        except Exception:
            pass
        self.ws = None
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        if self.profile_dir:
            shutil.rmtree(self.profile_dir, ignore_errors=True)
            self.profile_dir = None


@contextmanager
def _cdp_session_scope(exe):
    prev = getattr(_active_cdp_local, "scope", None)
    scope = {"exe": exe, "browser": None, "failed": False}
    _active_cdp_local.scope = scope
    try:
        yield scope
    finally:
        _active_cdp_local.scope = prev
        browser = scope.get("browser")
        if browser is not None:
            browser.close()


def _needs_browser_render(html, extracted_text, discovered_links):
    """Detect client-side JS-rendered pages (React, Vite, Next, Vue, etc.) whose raw HTML is an empty shell."""
    if not html:
        return False
    lower = html.lower()
    has_spa_marker = any(marker in lower for marker in _SPA_MARKERS)
    text_len = len((extracted_text or "").strip())
    if text_len < 450 and (has_spa_marker or not discovered_links):
        return True
    if has_spa_marker and not discovered_links and text_len < 1200:
        return True
    return False


def _fetch_rendered_dom(url, timeout=22):
    """Render a JS-driven page with persistent CDP session (or CLI subprocess fallback) and return DOM HTML."""
    scope = getattr(_active_cdp_local, "scope", None)
    if scope is not None and not scope.get("failed"):
        browser = scope.get("browser")
        if browser is None and scope.get("exe"):
            try:
                cand = _CDPBrowser(scope["exe"])
                cand.start()
                scope["browser"] = cand
                browser = cand
            except Exception as exc:
                logger.debug("Persistent CDP browser startup failed (%s); will use CLI fallback.", exc)
                cand.close()
                scope["failed"] = True
                browser = None
        if browser is not None:
            try:
                html = browser.render(url, timeout=timeout)
                if html and html.strip():
                    return html
            except Exception as exc:
                logger.debug("CDP render failed for %s: %s", url, exc)

    exe = _find_browser_executable()
    if not exe:
        return ""
    profile_dir = tempfile.mkdtemp(prefix="voicemate_crawl_")
    try:
        cmd = [
            exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--ignore-certificate-errors",
            f"--user-data-dir={profile_dir}",
            "--virtual-time-budget=5000",
            "--dump-dom",
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        if res.returncode != 0 and not res.stdout:
            cmd[1] = "--headless"
            res = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        return (res.stdout or b"").decode("utf-8", errors="ignore")
    except Exception as exc:
        logger.debug("Headless browser CLI render failed for %s: %s", url, exc)
        return ""
    finally:
        shutil.rmtree(profile_dir, ignore_errors=True)


def _dedupe_boilerplate_across_pages(page_records):
    """Remove repeated navigation/footer lines that appear identically across 3+ crawled pages."""
    if len(page_records) < 3:
        return page_records

    line_counts = Counter()
    for rec in page_records:
        unique_lines = {
            ln.strip()
            for ln in rec["raw_text"].splitlines()
            if ln.strip() and not ln.strip().startswith(("Page Title:", "URL:", "Email:", "Phone:", "## "))
        }
        for ln in unique_lines:
            line_counts[ln] += 1

    threshold = max(3, int(len(page_records) * 0.6))
    boilerplate = {ln for ln, cnt in line_counts.items() if cnt >= threshold and len(ln) < 120}
    if not boilerplate:
        return page_records

    for rec in page_records:
        kept = [ln for ln in rec["raw_text"].splitlines() if ln.strip() not in boilerplate]
        rec["raw_text"] = clean_extracted_text("\n".join(kept))
    return page_records


def _parse_html_page(final_url, html, ctype="text/html", root_url=None):
    """Parse HTML/text page into (text, links, pagination_links, images)."""
    if "text/plain" in ctype and "<html" not in html.lower():
        return clean_extracted_text(html), [], [], []
    parser = _StructuredHTMLParser(final_url, root_url=root_url)
    try:
        parser.feed(html)
        parser.close()
    except Exception as exc:
        logger.warning("HTML parse issue on %s: %s", final_url, exc)
    return parser.finalize(), parser.links, parser.pagination_links, parser.images


def _is_candidate_vision_image(img_meta, img_freq_counter):
    url = (img_meta.get("url") or "").strip()
    alt = (img_meta.get("alt") or "").strip()
    if not url or len(alt) >= 55:
        return False
    if img_freq_counter.get(url, 0) >= 2:
        return False
    lower = url.lower()
    path_lower = (urlparse(url).path or "").lower()
    if path_lower.endswith((".svg", ".ico")):
        return False
    if any(kw in path_lower or kw in lower.split("?")[0].rsplit("/", 1)[-1] for kw in _NON_CONTENT_IMG_KEYWORDS):
        return False
    return True


def _extract_vision_text_for_pages(page_records, methods_used):
    """
    For websites that display key diagrams, charts, or banners inside raster images without
    detailed alt text, run bounded Vision AI OCR/description on unique large content images.
    """
    if not Config.VISION_API_KEY:
        return

    max_vision_imgs = max(0, int(getattr(Config, "WEB_CRAWL_MAX_VISION_IMAGES", 6)))
    if max_vision_imgs == 0:
        return

    img_freq = Counter()
    for rec in page_records:
        for im in rec.get("images") or []:
            img_freq[im["url"]] += 1

    processed_imgs = 0
    seen_vision_urls = set()

    for rec in page_records:
        if processed_imgs >= max_vision_imgs:
            break
        candidates = [
            im for im in (rec.get("images") or [])
            if im["url"] not in seen_vision_urls and _is_candidate_vision_image(im, img_freq)
        ]
        if not candidates:
            continue

        extracted_snippets = []
        for im in candidates[:2]:
            if processed_imgs >= max_vision_imgs:
                break
            img_url = im["url"]
            seen_vision_urls.add(img_url)
            try:
                _assert_public_host(img_url)
                resp = _fetch_url(img_url, timeout=8)
                if resp.status_code != 200:
                    continue
                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ctype not in ("image/png", "image/jpeg", "image/jpg", "image/webp", "image/gif"):
                    continue
                raw_bytes = getattr(resp, "content", b"") or b""
                # Skip tiny icons / tracking pixels (< 15 KB) or huge assets (> 5 MB)
                if len(raw_bytes) < 15_000 or len(raw_bytes) > 5_000_000:
                    continue

                mime = "image/jpeg" if ctype == "image/jpg" else ctype
                vision_txt = _call_vision_ai(raw_bytes, mime, context_hint="figure")
                processed_imgs += 1
                if vision_txt and len(vision_txt.strip()) >= 12:
                    label = im.get("alt") or im.get("title") or posixpath.basename(urlparse(img_url).path) or "Image"
                    extracted_snippets.append(f"[Visual Content ({label})]: {vision_txt.strip()}")
            except Exception:
                continue

        if extracted_snippets:
            rec["raw_text"] = clean_extracted_text(
                rec["raw_text"] + "\n\n" + "\n\n".join(extracted_snippets)
            )
            if "vision_ai" not in methods_used:
                methods_used.append("vision_ai")


def _content_fingerprint(text):
    """Normalized SHA-256 fingerprint to detect duplicate SPA fallback/error pages."""
    norm = (text or "").lower()
    norm = re.sub(r"\b\d{1,2}:\d{2}\b", " ", norm)
    norm = re.sub(r"\s+", " ", norm).strip()
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def _is_soft_404(text):
    """Detect SPA or soft-404 error shells that return HTTP 200 with a 'Not Found' message."""
    if not text:
        return True
    lower = text.lower()
    markers = (
        "service not found",
        "page not found",
        "page you are looking for does not exist",
        "this page could not be found",
        "404 error",
        "error 404",
        "[ 404 ]",
    )
    if any(m in lower for m in markers) and len(lower) < 2800:
        return True
    return False


def crawl_website(raw_url, max_pages=None, progress_callback=None):
    """
    Validate, crawl all accessible internal pages (via sitemaps, recursive internal links,
    pagination, and headless browser rendering when needed), extract text & image content,
    deduplicate, and return structured pages + {discovered, crawled, failed, skipped} stats.
    """
    max_pages = int(max_pages or getattr(Config, "WEB_CRAWL_MAX_PAGES", 50))
    timeout = getattr(Config, "WEB_CRAWL_TIMEOUT", 15)

    root_url = _normalize_url(raw_url)
    _assert_public_host(root_url)

    def _emit(stage, message, current_page=0, total_pages=0, percent=8, stats=None, methods=None):
        if not progress_callback:
            return
        payload = {
            "stage": stage,
            "current_page": current_page,
            "total_pages": total_pages,
            "percent": percent,
            "methods_used": list(methods or ["web_crawler"]),
            "message": message,
        }
        if stats is not None:
            payload["stats"] = dict(stats)
        progress_callback(payload)

    _emit("crawling", f"Discovering pages and sitemaps for {root_url}…", 0, max_pages, 6)

    methods_used = ["web_crawler"]
    warnings = []
    discovered_set = {root_url}
    visited = set()
    queued = {root_url}
    queue = deque([root_url])
    pagination_counts = Counter()

    crawled_final_urls = set()
    seen_content_hashes = set()
    failed_count = 0
    skipped_count = 0
    use_browser = False
    browser_exe = _find_browser_executable()

    sitemap_urls = _discover_sitemap_urls(root_url, timeout=timeout)
    if sitemap_urls:
        methods_used.append("sitemap")
        for su in sorted(sitemap_urls, key=_score_url, reverse=True):
            series = _pagination_series_key(su)
            if series is not None:
                if pagination_counts[series] >= _MAX_PAGES_PER_PAGINATION_SERIES:
                    if su not in discovered_set:
                        discovered_set.add(su)
                        visited.add(su)
                        skipped_count += 1
                    continue
                pagination_counts[series] += 1
            discovered_set.add(su)
            if su not in queued:
                if len(queued) < max_pages * 5:
                    queued.add(su)
                    queue.append(su)

    page_records = []
    first_error = None

    def _process_single_url(cur_url, force_browser=False):
        if force_browser and browser_exe:
            rendered_html = _fetch_rendered_dom(cur_url, timeout=max(20, timeout + 8))
            if rendered_html.strip():
                text, links, pag_links, images = _parse_html_page(
                    cur_url, rendered_html, "text/html", root_url=root_url
                )
                return cur_url, text, links, pag_links, images, True, False

        resp = _fetch_url(cur_url, timeout=timeout)
        if resp.status_code >= 400:
            raise PDFError(
                f"Website returned HTTP {resp.status_code} for {cur_url}.",
                "crawl_failed",
            )
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/html" not in ctype and "application/xhtml+xml" not in ctype and "text/plain" not in ctype:
            return resp.url or cur_url, "", [], [], [], False, True
        if not resp.encoding or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = resp.apparent_encoding or "utf-8"
        html = resp.text or ""
        if not html.strip():
            return resp.url or cur_url, "", [], [], [], False, True

        final_url = _clean_crawl_url(resp.url or cur_url, resp.url or cur_url, root_url=root_url) or (resp.url or cur_url)
        extracted_text, discovered_links, pag_links, images = _parse_html_page(
            final_url, html, ctype, root_url=root_url
        )
        used_browser = False
        if browser_exe and _needs_browser_render(html, extracted_text, discovered_links):
            rendered_html = _fetch_rendered_dom(final_url, timeout=max(20, timeout + 8))
            if rendered_html.strip():
                r_text, r_links, r_pag, r_imgs = _parse_html_page(
                    final_url, rendered_html, "text/html", root_url=root_url
                )
                if len(r_text) > len(extracted_text) or len(r_links) > len(discovered_links):
                    extracted_text = r_text
                    discovered_links = r_links
                    pag_links = r_pag
                    images = r_imgs
                    used_browser = True
        return final_url, extracted_text, discovered_links, pag_links, images, used_browser, False

    def _run_crawl_loop():
        nonlocal use_browser, failed_count, skipped_count, first_error, queue

        while queue and len(page_records) < max_pages:
            cur_url = queue.popleft()
            if cur_url in visited:
                continue
            visited.add(cur_url)

            try:
                (
                    final_url,
                    extracted_text,
                    discovered_links,
                    pag_links,
                    images,
                    used_browser,
                    is_non_html_skip,
                ) = _process_single_url(cur_url, force_browser=use_browser)
            except PDFError as exc:
                failed_count += 1
                if not page_records and first_error is None:
                    first_error = exc
                continue
            except requests.Timeout:
                failed_count += 1
                if not page_records and first_error is None:
                    first_error = PDFError(f"Website '{cur_url}' took too long to respond.", "crawl_failed")
                continue
            except requests.RequestException as exc:
                failed_count += 1
                if not page_records and first_error is None:
                    first_error = PDFError(f"Could not connect to website: {exc}", "crawl_failed")
                continue
            except Exception as exc:
                failed_count += 1
                logger.warning("Unexpected error crawling %s: %s", cur_url, exc)
                if not page_records and first_error is None:
                    first_error = PDFError(f"Failed to crawl '{cur_url}': {exc}", "crawl_failed")
                continue

            visited.add(final_url)

            if used_browser:
                use_browser = True
                if "headless_browser" not in methods_used:
                    methods_used.append("headless_browser")

            if _is_soft_404(extracted_text):
                failed_count += 1
            elif is_non_html_skip or not extracted_text or len(extracted_text.strip()) < 40:
                skipped_count += 1
            elif final_url in crawled_final_urls:
                skipped_count += 1
            else:
                fp = _content_fingerprint(extracted_text)
                if fp in seen_content_hashes:
                    skipped_count += 1
                else:
                    seen_content_hashes.add(fp)
                    crawled_final_urls.add(final_url)
                    page_records.append({
                        "url": final_url,
                        "raw_text": extracted_text,
                        "images": images,
                    })

            # Enqueue newly discovered internal links & pagination links
            all_new_links = list(dict.fromkeys([*discovered_links, *pag_links]))
            for lnk in all_new_links:
                if lnk in discovered_set:
                    continue
                series = _pagination_series_key(lnk)
                if series is not None:
                    if pagination_counts[series] >= _MAX_PAGES_PER_PAGINATION_SERIES:
                        discovered_set.add(lnk)
                        visited.add(lnk)
                        skipped_count += 1
                        continue
                    pagination_counts[series] += 1
                discovered_set.add(lnk)
                if lnk not in visited and lnk not in queued:
                    if len(queued) < max_pages * 5:
                        queued.add(lnk)
                        queue.append(lnk)

            if queue:
                queue = deque(sorted(queue, key=_score_url, reverse=True))

            cur_stats = {
                "discovered": len(discovered_set),
                "crawled": len(page_records),
                "failed": failed_count,
                "skipped": skipped_count,
            }
            pct = 10 + int((len(page_records) / float(max(1, min(max_pages, len(discovered_set))))) * 65)
            _emit(
                "crawling",
                (
                    f"Discovered {cur_stats['discovered']} · Crawled {cur_stats['crawled']} "
                    f"· Skipped {cur_stats['skipped']} · Failed {cur_stats['failed']} ({final_url})"
                ),
                current_page=len(page_records),
                total_pages=min(max_pages, len(discovered_set)),
                percent=min(76, pct),
                stats=cur_stats,
                methods=methods_used,
            )

    # First page check determines whether persistent CDP browser is needed; start CDP only when needed
    if browser_exe:
        with _cdp_session_scope(browser_exe):
            _run_crawl_loop()
    else:
        _run_crawl_loop()

    # Count all discovered but unvisited URLs as skipped so discovered == crawled + failed + skipped
    unvisited_discovered = [u for u in discovered_set if u not in visited]
    if unvisited_discovered:
        skipped_count += len(unvisited_discovered)
        warnings.append(
            f"Reached page limit ({max_pages}); {len(unvisited_discovered)} additional discovered URL(s) were skipped."
        )

    if not page_records:
        if first_error:
            raise first_error
        raise PDFError(
            "No readable text could be extracted from that website. It may require JavaScript login or block automated access.",
            "empty_website",
        )

    # Run bounded Vision AI extraction on key informative images across crawled pages
    _extract_vision_text_for_pages(page_records, methods_used)

    page_records = _dedupe_boilerplate_across_pages(page_records)
    pages_out = []
    for idx, rec in enumerate(page_records, start=1):
        body = (rec.get("raw_text") or "").strip()
        if not body:
            skipped_count += 1
            continue
        pages_out.append({
            "page": idx,
            "text": f"Source URL: {rec['url']}\n\n{body}",
            "sources": list(methods_used),
        })

    if not pages_out:
        raise PDFError("No searchable content was found on that website.", "empty_website")

    if len(pages_out) == 1 and len(pages_out[0]["text"]) < 250:
        warnings.append("Only limited text was found on this site (some pages may require login).")

    stats = {
        "discovered": len(discovered_set),
        "crawled": len(pages_out),
        "failed": failed_count,
        "skipped": skipped_count,
    }

    return {
        "url": root_url,
        "page_count": len(pages_out),
        "pages": pages_out,
        "urls": [r["url"] for r in page_records if (r.get("raw_text") or "").strip()],
        "methods_used": methods_used,
        "warnings": warnings,
        "stats": stats,
    }
