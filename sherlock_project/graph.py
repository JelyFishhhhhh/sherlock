"""Sherlock Alias Graph Module

Merges results for several aliases of one person, gathers evidence linking
the found accounts to each other, and scores how strongly each account
relates to that person.

Scoring (noisy-OR, always within 0..1):

    score = 1 - (1 - base) * prod(1 - w) for every evidence item w on the account

    base = BASE_CLAIMED, or BASE_LOW_CONFIDENCE for "Possible false positive"
    w    = the evidence kind weight, multiplied by LOW_CONFIDENCE_FACTOR when it
           relies on a low-confidence page: for a link, the page doing the linking
           (a trusted page linking to a flagged account is real proof it exists);
           for avatar / name / same_site, either side.
"""
from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import socket
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Optional
from urllib.parse import urljoin, urlsplit

import requests

from sherlock_project.graph_render import write_outputs
from sherlock_project.result import QueryStatus

# --- Tunable weights -------------------------------------------------------
BASE_CLAIMED = 0.2           # Prior for a normal CLAIMED hit.
BASE_LOW_CONFIDENCE = 0.05   # Prior for a "Possible false positive" hit.
WEIGHT_LINK = 0.6            # Profile page links to another found account.
WEIGHT_AVATAR = 0.45         # Identical avatar image bytes.
WEIGHT_NAME = 0.3            # Same display name.
WEIGHT_SAME_SITE = 0.15      # Same site claimed by more than one alias.
LOW_CONFIDENCE_FACTOR = 0.5  # Evidence multiplier involving low-confidence pages.

LOW_CONFIDENCE_CONTEXT = "Possible false positive"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:129.0) Gecko/20100101 Firefox/129.0"
MAX_PAGE_BYTES = 2_000_000
MAX_IMAGE_BYTES = 5_000_000
MAX_TEXT_CHARS = 500_000    # Page text kept for link matching (O(n^2) scans).
READ_CHUNK_BYTES = 64 * 1024
MAX_REDIRECTS = 3
DEADLINE_FACTOR = 2         # Wall-clock limit per request = timeout * this.
FETCH_WORKERS = 10
MIN_NAME_LENGTH = 3
TOP_RANKED = 20

# Splits titles like "alias (Real Name) · Site", "Name on Site", "alias's profile".
NAME_SEPARATORS = re.compile(r"\s[|·•–—:-]\s|\s@|\(|\)|\son\s|['’]s\s")
GENERIC_NAMES = frozenset({
    "profile", "user", "overview", "home", "login", "log in", "sign in",
    "sign up", "page not found", "not found", "error", "welcome", "posts",
    "account", "member", "members", "user profile", "public profile",
    "user not found", "access denied", "forbidden", "403 forbidden",
    "just a moment", "attention required", "attention required cloudflare",
    "too many requests", "service unavailable", "bad gateway", "loading",
})
# Titles of block / error pages: never treat any part of them as a name.
ERROR_TITLE = re.compile(r"denied|forbidden|just a moment|captcha|cloudflare|"
                         r"not found|\b40[0-9]\b|\b5[0-9]{2}\b|not a bot", re.IGNORECASE)


@dataclass(frozen=True)
class Account:
    """One found account; merged when several aliases resolve to one URL."""
    id: str
    site: str
    url: str
    aliases: tuple[str, ...]
    low_confidence: bool


@dataclass(frozen=True)
class Profile:
    """Signals extracted from a fetched profile page."""
    text: str = ""
    names: frozenset[str] = frozenset()
    image_url: Optional[str] = None
    avatar_hash: Optional[str] = None


@dataclass(frozen=True)
class Evidence:
    source: str
    target: str
    kind: str
    weight: float
    detail: str


class _PageParser(HTMLParser):
    """Collects <title>, og:title/og:image and twitter:image from a page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.meta: dict[str, str] = {}
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        attributes = {key: value or "" for key, value in attrs}
        if tag == "title":
            self._in_title = True
            return
        if tag != "meta":
            return
        key = (attributes.get("property") or attributes.get("name") or "").lower()
        if key in ("og:title", "og:image", "twitter:image") and key not in self.meta:
            self.meta[key] = attributes.get("content", "")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title and not self.title:
            self.title = data.strip()


# --- Merging results -------------------------------------------------------

def normalize_url(url: str) -> str:
    """Lowercase, drop scheme, leading www. and trailing slash.

    Lowercasing the path merges case variants of an alias into one account; most
    sites treat usernames case-insensitively.
    """
    url = re.sub(r"^[a-z][a-z0-9+.-]*://", "", url.strip().lower())
    url = re.sub(r"^www\.", "", url)
    return url.rstrip("/")


def collect_accounts(results_by_alias: dict[str, dict]) -> list[Account]:
    """Turn {alias: sherlock() results} into CLAIMED accounts merged by URL."""
    merged: dict[str, dict] = {}
    for alias, results in results_by_alias.items():
        for site, info in results.items():
            status = info.get("status")
            if status is None or status.status != QueryStatus.CLAIMED:
                continue
            key = normalize_url(info["url_user"])
            entry = merged.setdefault(key, {
                "site": site, "url": info["url_user"], "aliases": (), "low": False,
            })
            merged[key] = {
                **entry,
                "aliases": entry["aliases"] + (alias,),
                "low": entry["low"] or status.context == LOW_CONFIDENCE_CONTEXT,
            }
    return [
        Account(id=key, site=e["site"], url=e["url"], aliases=e["aliases"], low_confidence=e["low"])
        for key, e in merged.items()
    ]


# --- Profile extraction ----------------------------------------------------

def normalize_name(name: str) -> str:
    name = unicodedata.normalize("NFKC", name).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", name).split())


def candidate_names(title: str) -> frozenset[str]:
    """Split a page title like 'alias (Real Name) · Site' into name candidates."""
    if ERROR_TITLE.search(title):
        return frozenset()
    parts = (normalize_name(part) for part in NAME_SEPARATORS.split(title))
    return frozenset(
        part for part in parts
        if len(part) >= MIN_NAME_LENGTH and part not in GENERIC_NAMES
    )


def parse_profile(html: str, base_url: str) -> Profile:
    """Extract searchable text, display-name candidates and avatar URL."""
    parser = _PageParser()
    try:
        parser.feed(html)
    except Exception:
        pass  # Malformed HTML: keep whatever was parsed so far.
    title = parser.meta.get("og:title") or parser.title
    image = parser.meta.get("og:image") or parser.meta.get("twitter:image")
    text = html[:MAX_TEXT_CHARS].replace("\\/", "/").lower()
    return Profile(
        text=text,
        names=candidate_names(title),
        image_url=urljoin(base_url, image) if image else None,
    )


def is_public_host(host: str) -> bool:
    """True only if every address the host resolves to is globally routable.

    Fetched URLs come from attacker-controlled pages (og:image, redirects), so
    loopback / private / link-local / metadata addresses are refused (SSRF).
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError, ValueError):
        return False
    # ponytail: checked before connect, not pinned; DNS rebinding between the
    # check and the connect is still possible. Pin via a custom adapter if needed.
    return bool(infos) and all(ipaddress.ip_address(info[4][0].split("%")[0]).is_global
                               for info in infos)


def _allowed_url(url: str, proxy: Optional[str]) -> bool:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    # With a proxy the proxy resolves names; resolving locally would leak DNS
    # (e.g. Tor), so only refuse literal non-public IPs and localhost.
    if proxy:
        try:
            return ipaddress.ip_address(parts.hostname).is_global
        except ValueError:
            return parts.hostname != "localhost"
    return is_public_host(parts.hostname)


def _read_capped(response: requests.Response, limit: int) -> bytes:
    body = b""
    for chunk in response.iter_content(chunk_size=READ_CHUNK_BYTES):
        body += chunk
        if len(body) >= limit:
            return body[:limit]
    return body


def _abort(response: requests.Response, expired: threading.Event) -> None:
    expired.set()
    # close() from another thread does not interrupt a blocked recv(); shutdown() does.
    # shutdown acts on the socket itself, so a dup of its fd is enough.
    try:
        with socket.socket(fileno=os.dup(response.raw.fileno())) as sock:
            sock.shutdown(socket.SHUT_RDWR)
    except (OSError, ValueError):
        pass  # Already closed or no socket.
    response.close()


def _get(url: str, timeout: int, proxy: Optional[str], limit: int) -> Optional[bytes]:
    """GET with SSRF checks on every redirect hop, a size cap and a wall-clock deadline."""
    proxies = {"http": proxy, "https": proxy} if proxy else None
    for _ in range(MAX_REDIRECTS + 1):
        if not _allowed_url(url, proxy):
            return None
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout,
                                    proxies=proxies, stream=True, allow_redirects=False)
        except requests.RequestException:
            return None
        # `timeout` is per socket read; a server trickling bytes would never trip it.
        # Shutting the socket down from a timer wakes the blocked read.
        expired = threading.Event()
        deadline = threading.Timer(timeout * DEADLINE_FACTOR, _abort, args=(response, expired))
        deadline.start()
        try:
            if response.is_redirect:
                url = urljoin(url, response.headers.get("Location", ""))
                continue
            if response.status_code >= 400:
                return None
            body = _read_capped(response, limit)
            return None if expired.is_set() else body or None  # Aborted = truncated.
        except (requests.RequestException, OSError, AttributeError, ValueError):
            return None  # Includes reads aborted by the deadline.
        finally:
            deadline.cancel()
            response.close()
    return None


def fetch_profile(account: Account, timeout: int, proxy: Optional[str] = None) -> Profile:
    """Fetch a profile page (and its avatar). Returns an empty Profile on failure."""
    page = _get(account.url, timeout, proxy, MAX_PAGE_BYTES)
    if page is None:
        return Profile()
    profile = parse_profile(page.decode("utf-8", errors="replace"), account.url)
    if not profile.image_url:
        return profile
    image = _get(profile.image_url, timeout, proxy, MAX_IMAGE_BYTES)
    if image is None:
        return profile
    return Profile(text=profile.text, names=profile.names, image_url=profile.image_url,
                   avatar_hash=hashlib.sha256(image).hexdigest())


def fetch_profiles(accounts: list[Account], timeout: int,
                   proxy: Optional[str] = None) -> dict[str, Profile]:
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        profiles = pool.map(lambda a: fetch_profile(a, timeout, proxy), accounts)
        return {account.id: profile for account, profile in zip(accounts, profiles)}


# --- Evidence ---------------------------------------------------------------

def _domain(url: str) -> str:
    return re.sub(r"^www\.", "", urlsplit(url).hostname or "")


def page_mentions(text: str, target: Account) -> Optional[str]:
    """Return the matched snippet if page text links to the target account."""
    # Page text is lowercased, so match lowercased; the left boundary stops
    # "notgithub.com/bob" or "gist.github.com/bob" from matching github.com/bob.
    left = r"(?<![\w.-])(?:www\.)?"
    exact = re.escape(normalize_url(target.url))
    match = re.search(left + "(" + exact + r")(?![\w-])", text)
    if match:
        return match.group(1)
    domain = re.escape(_domain(target.url))
    for alias in target.aliases:
        # At most one path segment before the alias (e.g. /user/alias, /@alias),
        # not any repo / file path that happens to end with it.
        pattern = (left + "(" + domain + r"/(?:[^\s\"'<>/]+/)?@?" + re.escape(alias.lower())
                   + r")(?![\w.-])")
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def _factor(*accounts: Account) -> float:
    return LOW_CONFIDENCE_FACTOR if any(a.low_confidence for a in accounts) else 1.0


def _link_evidence(a: Account, b: Account, profiles: dict[str, Profile]) -> list[Evidence]:
    found = []
    for src, dst in ((a, b), (b, a)):
        snippet = page_mentions(profiles.get(src.id, Profile()).text, dst)
        if snippet:
            found.append(Evidence(src.id, dst.id, "link", WEIGHT_LINK * _factor(src),
                                  f"{src.site} page links to {snippet}"))
    return found


def _avatar_evidence(a: Account, b: Account, pa: Profile, pb: Profile) -> list[Evidence]:
    if not pa.avatar_hash or pa.avatar_hash != pb.avatar_hash:
        return []
    if a.site == b.site and pa.image_url == pb.image_url:
        return []  # Same site-wide og:image, not a personal avatar.
    return [Evidence(a.id, b.id, "avatar", WEIGHT_AVATAR * _factor(a, b),
                     f"identical avatar sha256 {pa.avatar_hash[:12]}")]


def _name_evidence(a: Account, b: Account, pa: Profile, pb: Profile,
                   aliases: frozenset[str]) -> list[Evidence]:
    if a.site == b.site:
        return []  # Same-site titles are often a site-wide template.
    sites = (normalize_name(a.site), normalize_name(b.site))
    shared = sorted(
        name for name in pa.names & pb.names
        if name not in aliases and not any(site in name for site in sites)
    )
    if not shared:
        return []
    return [Evidence(a.id, b.id, "name", WEIGHT_NAME * _factor(a, b),
                     f"same display name '{shared[0]}'")]


def _same_site_evidence(a: Account, b: Account) -> list[Evidence]:
    if a.site != b.site or set(a.aliases) == set(b.aliases):
        return []
    return [Evidence(a.id, b.id, "same_site", WEIGHT_SAME_SITE * _factor(a, b),
                     f"{a.site} claimed by aliases {', '.join(a.aliases + b.aliases)}")]


def find_evidence(accounts: list[Account], profiles: dict[str, Profile]) -> list[Evidence]:
    aliases = frozenset(normalize_name(alias) for a in accounts for alias in a.aliases)
    evidence: list[Evidence] = []
    for i, a in enumerate(accounts):
        for b in accounts[i + 1:]:
            pa, pb = profiles.get(a.id, Profile()), profiles.get(b.id, Profile())
            evidence += _link_evidence(a, b, profiles)
            evidence += _avatar_evidence(a, b, pa, pb)
            evidence += _name_evidence(a, b, pa, pb, aliases)
            evidence += _same_site_evidence(a, b)
    return evidence


# --- Scoring and graph ------------------------------------------------------

def score_accounts(accounts: list[Account], evidence: list[Evidence]) -> dict[str, float]:
    """Noisy-OR of the account's base prior and every evidence item touching it."""
    scores = {}
    for account in accounts:
        miss = 1 - (BASE_LOW_CONFIDENCE if account.low_confidence else BASE_CLAIMED)
        for item in evidence:
            if account.id in (item.source, item.target):
                miss *= 1 - item.weight
        scores[account.id] = round(1 - miss, 3)
    return scores


def _evidence_edges(evidence: list[Evidence]) -> list[dict]:
    pairs: dict[tuple[str, str], list[Evidence]] = {}
    for item in evidence:
        key = tuple(sorted((item.source, item.target)))
        pairs[key] = pairs.get(key, []) + [item]
    edges = []
    for (source, target), items in pairs.items():
        miss = 1.0
        for item in items:
            miss *= 1 - item.weight
        edges.append({
            "source": source, "target": target, "kind": "evidence",
            "weight": round(1 - miss, 3),
            "evidence": [{"kind": e.kind, "weight": round(e.weight, 3), "detail": e.detail}
                         for e in items],
        })
    return edges


def build_graph(accounts: list[Account], profiles: dict[str, Profile]) -> dict:
    """Build the JSON-serialisable graph: nodes, edges, scores and weights."""
    evidence = find_evidence(accounts, profiles)
    scores = score_accounts(accounts, evidence)
    aliases = sorted({alias for a in accounts for alias in a.aliases})
    alias_nodes = [{"id": f"alias:{alias}", "type": "alias", "label": alias} for alias in aliases]
    account_nodes = [{
        "id": a.id, "type": "account", "label": a.site, "site": a.site, "url": a.url,
        "aliases": list(a.aliases), "low_confidence": a.low_confidence,
        "score": scores[a.id],
        "names": sorted(profiles.get(a.id, Profile()).names),
        "avatar": profiles.get(a.id, Profile()).image_url,
    } for a in accounts]
    alias_edges = [{"source": f"alias:{alias}", "target": a.id, "kind": "alias", "weight": 1.0,
                    "evidence": []} for a in accounts for alias in a.aliases]
    return {
        "aliases": aliases,
        "nodes": alias_nodes + sorted(account_nodes, key=lambda n: -n["score"]),
        "edges": alias_edges + _evidence_edges(evidence),
        "weights": {
            "BASE_CLAIMED": BASE_CLAIMED, "BASE_LOW_CONFIDENCE": BASE_LOW_CONFIDENCE,
            "WEIGHT_LINK": WEIGHT_LINK, "WEIGHT_AVATAR": WEIGHT_AVATAR,
            "WEIGHT_NAME": WEIGHT_NAME, "WEIGHT_SAME_SITE": WEIGHT_SAME_SITE,
            "LOW_CONFIDENCE_FACTOR": LOW_CONFIDENCE_FACTOR,
        },
    }


def format_ranking(graph: dict, limit: int = TOP_RANKED) -> str:
    accounts = [n for n in graph["nodes"] if n["type"] == "account"]
    kinds: dict[str, set] = {}
    for edge in graph["edges"]:
        for item in edge["evidence"]:
            for node_id in (edge["source"], edge["target"]):
                kinds.setdefault(node_id, set()).add(item["kind"])
    lines = [f"[*] Alias graph: top {min(limit, len(accounts))} of {len(accounts)} accounts"]
    for node in accounts[:limit]:
        flag = " (low confidence)" if node["low_confidence"] else ""
        signals = ", ".join(sorted(kinds.get(node["id"], ()))) or "-"
        lines.append(f"  {node['score']:.2f}  {node['site']:<20} {node['url']}  [{signals}]{flag}")
    return "\n".join(lines)


def write_graph_report(results_by_alias: dict[str, dict], html_path: str,
                       timeout: int = 60, proxy: Optional[str] = None) -> dict:
    """Fetch evidence, write OUTPUT.html + OUTPUT.json, print the ranking."""
    accounts = collect_accounts(results_by_alias)
    profiles = fetch_profiles(accounts, timeout, proxy)
    graph = build_graph(accounts, profiles)
    json_path = write_outputs(graph, html_path)
    print(format_ranking(graph))
    print(f"[*] Graph written to {html_path} and {json_path}")
    return graph
