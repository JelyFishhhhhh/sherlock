"""Sherlock Alias Graph Module

Merges results for several aliases of one person, gathers evidence linking
the found accounts to each other, and scores how strongly each account
relates to that person.

Scoring: Fellegi-Sunter record linkage (Fellegi & Sunter 1969, JASA) per PAIR
of accounts, then a heuristic per account.

Pair. Each pair has a binary comparison vector gamma, one entry per evidence
kind k. With m_k = P(gamma_k = 1 | same person) and u_k = P(gamma_k = 1 |
different people), agreement on k carries w_k = log2(m_k / u_k) bits. Under the
model's conditional-independence assumption (kinds independent given match
status) the weights of one pair add:

    logit P(pair is one person) = logit(FS_LAMBDA) + ln2 * sum of agreeing w_k

Account (heuristic, not part of Fellegi-Sunter): pairs sharing an account are
not independent (k accounts sharing one display name are k - 1 correlated
pairs, not k - 1 pieces of evidence), so pair weights are never summed across
pairs. An account scores max(its prior, the best posterior of any pair
touching it).

Parameters (devel/calibrate_graph_weights.py, details in
devel/graph_weights.json; nothing below is hand-tuned):
- FS_U = one-sided 95% Clopper-Pearson UPPER bound of the agreement rate over
  sampled pairs of accounts of different people; FS_M = the LOWER bound of the
  EM-estimated rate among matches (EM with u fixed over pairs of one person's
  accounts, using the EM expected counts as an effective binomial sample). So
  w_k = log2(FS_M / FS_U) is a lower confidence bound on the match weight. It
  is floored at 0 (noise never makes evidence count against a pair) and capped
  at WEIGHT_CAP_BITS: kinds never seen across different people get their u
  from the sample size alone, and common display names collide more often
  than a pooled u says (Splink-style term-frequency adjustment would be the
  principled upgrade).
- The weights are calibrated on one population: ordinary GitHub users (random
  user ids, <= 500 followers), some with a second alias taken from their
  profile's twitter_username. Other populations (public figures, shared
  generic usernames) may behave differently.
- gamma_k = 0 adds nothing: most absences mean "not observable" (page not
  fetchable, no avatar, no website field), and the calibrated disagreement
  weights are small next to the agreement weights.
- PRIOR_CLAIMED = sqrt(FS_LAMBDA), FS_LAMBDA being the lower bound of the
  within-username match proportion. Heuristic: if a fraction q of a username's
  hits belong to one dominant person, a random pair of them matches with
  probability q^2 = lambda.
- "Possible false positive" sites: f = FLAGGED_FP_RATE is the upper bound of
  P(CLAIMED | no account), measured with random control usernames (effective
  sample size = number of flagged sites, as checks cluster by site). Their
  prior PRIOR_CLAIMED * (1 - f) is a heuristic approximation of P(real |
  flagged hit). Evidence relying on such a page is a mixture (the page is real
  with probability 1 - f), so its likelihood ratio is (1 - f) * 2^w_k + f. It
  relies on the low-confidence page doing the linking for link and via_site (a
  trusted page linking to a flagged account is real proof it exists; the
  external site in a via_site hop is not a found account), and on either side
  for avatar / name / same_site / shared_link.
- Several items of one kind on one pair count once (gamma is binary), with the
  strongest weight. Evidence weighing 0 bits is dropped from the graph.
  Probabilities are clipped to [P_MIN, P_MAX].

Evidence kinds: link (page links to another found account), via_site (page links
to an external site, e.g. a personal homepage, which links to another found
account; one hop only; one item per pair, skipped when a direct link exists),
shared_link (two pages link to the same external URL whose host label or path
segment is an alias; one item per pair), avatar, name, same_site. Equivalent
domains (x.com / twitter.com, ...) count as the same site when matching links.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import unquote, urldefrag, urljoin, urlsplit

from sherlock_project.graph_fetch import (  # noqa: F401  (re-exported for callers/tests)
    DEADLINE_FACTOR,
    MAX_IMAGE_BYTES,
    MAX_PAGE_BYTES,
    _allowed_url,
    _get,
    is_public_host,
)
from sherlock_project.graph_render import write_outputs
from sherlock_project.result import QueryStatus

LOGGER = logging.getLogger(__name__)

# --- Fellegi-Sunter parameters ---------------------------------------------
# m / u per evidence kind: link (page links to another found account), via_site
# (page -> external site -> found account), shared_link (two pages link the same
# alias-bearing URL), avatar (identical image bytes), name (same display name),
# same_site (one site claimed by two aliases).
# BEGIN CALIBRATED CONSTANTS
# Generated by devel/calibrate_graph_weights.py on 2026-12-15: one-sided 95%
# Clopper-Pearson bounds (FS_M lower, FS_U upper, FS_LAMBDA lower,
# FLAGGED_FP_RATE upper). Inputs and sample sizes: devel/graph_weights.json.
FS_M = {
    "link": 0.0316503,
    "via_site": 0.0258109,
    "shared_link": 0.0315945,
    "avatar": 0.0033285,
    "name": 0.377716,
    "same_site": 3.11151e-61,
}
FS_U = {
    "link": 0.000172286,
    "via_site": 0.000127067,
    "shared_link": 4.90947e-05,
    "avatar": 0.000103176,
    "name": 4.90947e-05,
    "same_site": 0.0274612,
}
FS_LAMBDA = 0.103044
FLAGGED_FP_RATE = 1
# END CALIBRATED CONSTANTS
P_MIN, P_MAX = 0.001, 0.999
WEIGHT_CAP_BITS = 8.0  # Upper limit per kind; see the module docstring.


def _clip(p: float) -> float:
    return min(P_MAX, max(P_MIN, p))


def _logit(p: float) -> float:
    p = _clip(p)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def _bits(m: float, u: float) -> float:
    """log2(m / u) floored at 0 and capped at WEIGHT_CAP_BITS."""
    return min(WEIGHT_CAP_BITS, max(0.0, math.log2(m / u))) if m > 0 else 0.0


MATCH_WEIGHTS = {kind: _bits(FS_M[kind], FS_U[kind]) for kind in FS_M}  # Bits.
PRIOR_CLAIMED = _clip(math.sqrt(FS_LAMBDA))
PRIOR_LOW_CONFIDENCE = _clip(PRIOR_CLAIMED * (1 - FLAGGED_FP_RATE))

# Domains that serve the same profiles; data.json uses one, pages may link another.
DOMAIN_GROUPS = (
    frozenset({"x.com", "twitter.com", "mobile.twitter.com", "mobile.x.com"}),
    frozenset({"youtube.com", "m.youtube.com"}),  # youtu.be only serves videos.
    frozenset({"reddit.com", "old.reddit.com", "new.reddit.com", "np.reddit.com"}),
    frozenset({"instagram.com", "instagr.am"}),
    frozenset({"tiktok.com", "m.tiktok.com"}),
)
# Sites whose profiles also live at ALIAS.domain (medium.com/@bob == bob.medium.com).
SUBDOMAIN_PROFILE_DOMAINS = frozenset({"medium.com"})

LOW_CONFIDENCE_CONTEXT = "Possible false positive"
MAX_TEXT_CHARS = 500_000    # Text kept per page / script for link matching.
FETCH_WORKERS = 10
MIN_NAME_LENGTH = 3
TOP_RANKED = 20
MAX_HREFS = 2000            # <a href> values kept per page while parsing.
MAX_LINK_CANDIDATES = 50    # Alias / rel=me outbound links kept per page.
MAX_OUTBOUND_PER_PAGE = 5   # External links per profile followed for one hop.
MAX_EXTERNAL_FETCHES = 20   # External pages fetched in total (deduplicated).
MIN_ALIAS_URL_MATCH = 4     # Shorter aliases match too many unrelated URLs.
MAX_SCRIPTS_PER_SITE = 1    # Same-host <script src> read per one-hop page (SPA shells).
EXTERNAL_BUDGET_FACTOR = 3  # Wall-clock budget per one-hop target (page + scripts) * timeout.
MAX_DETAIL_URL = 200        # Characters of a page-derived URL kept in evidence detail.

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
    image_url: str | None = None
    avatar_hash: str | None = None
    links: tuple[str, ...] = ()  # Off-site http(s) links containing an alias or rel=me.


@dataclass(frozen=True)
class Evidence:
    source: str
    target: str
    kind: str
    weight: float  # Fellegi-Sunter match weight in bits (see match_weight).
    detail: str


class _PageParser(HTMLParser):
    """Collects <title>, og:title/og:image, twitter:image and <a href> from a page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.meta: dict[str, str] = {}
        self.hrefs: list[tuple[str, bool]] = []  # (href, has rel="me")
        self.scripts: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        attributes = {key: value or "" for key, value in attrs}
        if tag == "a" and attributes.get("href") and len(self.hrefs) < MAX_HREFS:
            self.hrefs.append((attributes["href"].strip(),
                               "me" in attributes.get("rel", "").lower().split()))
            return
        if tag == "script" and attributes.get("src") and len(self.scripts) < MAX_HREFS:
            self.scripts.append(attributes["src"].strip())
            return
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


def _canonical_domain(host: str) -> str:
    host = re.sub(r"^www\.", "", host.lower())
    for group in DOMAIN_GROUPS:
        if host in group:
            return min(group)
    return host


def _same_site(host_a: str, host_b: str) -> bool:
    """Same host, one a subdomain of the other, or equivalent domains."""
    a, b = (re.sub(r"^www\.", "", h.lower()) for h in (host_a, host_b))
    if not a or not b:
        return False
    return (a == b or a.endswith("." + b) or b.endswith("." + a)
            or _canonical_domain(a) == _canonical_domain(b))


def _url_tokens(url: str) -> frozenset[str]:
    """Host labels and path segments (decoded, lowercased, leading @ dropped)."""
    try:
        parts = urlsplit(url)
        labels = (parts.hostname or "").split(".")
    except ValueError:
        return frozenset()
    segments = (unquote(segment).lower().lstrip("@") for segment in parts.path.split("/"))
    return frozenset(token for token in (*labels, *segments) if token)


def _has_alias(url: str, aliases: frozenset[str]) -> bool:
    """An alias is a whole host label or path segment (not any substring, not the query)."""
    tokens = _url_tokens(url)
    return any(len(alias) >= MIN_ALIAS_URL_MATCH and alias in tokens for alias in aliases)


def _resolve(base_url: str, href: str) -> str | None:
    """Absolute http(s) URL without fragment, or None (malformed hrefs raise ValueError)."""
    try:
        url = urldefrag(urljoin(base_url, href))[0]
        parts = urlsplit(url)
        if parts.scheme in ("http", "https") and parts.hostname:
            return url
    except ValueError:
        pass  # e.g. "http://[::1" -> "Invalid IPv6 URL": not a usable link.
    return None


def _host(url: str) -> str:
    try:
        return urlsplit(url).hostname or ""
    except ValueError:
        return ""


def _link_candidates(hrefs: list[tuple[str, bool]], base_url: str,
                     aliases: frozenset[str]) -> tuple[str, ...]:
    """Off-site http(s) links that contain an alias or are marked rel="me".

    Profile pages carry many nav / footer / ad links; the alias-in-URL or
    rel="me" (the IndieWeb identity marker GitHub and Mastodon put on a user's
    website field) filter keeps the one-hop budget for personal links.
    """
    base_host = _host(base_url)
    found: list[str] = []
    for href, rel_me in hrefs:
        url = _resolve(base_url, href)
        if url is None or _same_site(_host(url), base_host) or url in found:
            continue
        if rel_me or _has_alias(url, aliases):
            found.append(url)
            if len(found) >= MAX_LINK_CANDIDATES:
                break
    return tuple(found)


def _parse_html(html: str) -> _PageParser:
    parser = _PageParser()
    try:
        parser.feed(html)
    except Exception:  # Hostile HTML must not abort the run.
        LOGGER.debug("HTML parse stopped early", exc_info=True)  # Keep what was parsed.
    return parser


def _page_text(html: str) -> str:
    return html[:MAX_TEXT_CHARS].replace("\\/", "/").lower()


def parse_profile(html: str, base_url: str, aliases: frozenset[str] = frozenset()) -> Profile:
    """Extract searchable text, display-name candidates, avatar URL and outbound links."""
    parser = _parse_html(html)
    title = parser.meta.get("og:title") or parser.title
    image = parser.meta.get("og:image") or parser.meta.get("twitter:image")
    return Profile(
        text=_page_text(html),
        names=candidate_names(title),
        image_url=_resolve(base_url, image) if image else None,
        links=_link_candidates(parser.hrefs, base_url,
                               frozenset(alias.lower() for alias in aliases)),
    )


def _all_aliases(accounts: list[Account]) -> frozenset[str]:
    return frozenset(alias.lower() for a in accounts for alias in a.aliases)


def _fetch_profile(account: Account, timeout: int, proxy: str | None,
                   aliases: frozenset[str]) -> Profile:
    page = _get(account.url, timeout, proxy, MAX_PAGE_BYTES)
    if page is None:
        return Profile()
    profile = parse_profile(page.decode("utf-8", errors="replace"), account.url, aliases)
    if not profile.image_url:
        return profile
    image = _get(profile.image_url, timeout, proxy, MAX_IMAGE_BYTES)
    if image is None:
        return profile
    return Profile(text=profile.text, names=profile.names, image_url=profile.image_url,
                   avatar_hash=hashlib.sha256(image).hexdigest(), links=profile.links)


def fetch_profile(account: Account, timeout: int, proxy: str | None = None,
                  aliases: frozenset[str] = frozenset()) -> Profile:
    """Fetch a profile page (and its avatar). Returns an empty Profile on failure."""
    try:
        return _fetch_profile(account, timeout, proxy, aliases)
    except Exception:  # One hostile page must never abort the whole run.
        LOGGER.debug("profile fetch failed for %s", account.site, exc_info=True)
        return Profile()


def fetch_profiles(accounts: list[Account], timeout: int,
                   proxy: str | None = None) -> dict[str, Profile]:
    aliases = _all_aliases(accounts)
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        profiles = pool.map(lambda a: fetch_profile(a, timeout, proxy, aliases), accounts)
        return {account.id: profile for account, profile in zip(accounts, profiles)}


def outbound_links(account: Account, profile: Profile,
                   accounts: list[Account]) -> tuple[str, ...]:
    """The profile's external links that are not on any found account's site, capped."""
    hosts = [_host(a.url) for a in accounts + [account]]
    links = [url for url in profile.links
             if _host(url) and not any(_same_site(_host(url), host) for host in hosts)]
    return tuple(links[:MAX_OUTBOUND_PER_PAGE])


def _external_targets(accounts: list[Account], profiles: dict[str, Profile]) -> list[str]:
    """Deduplicated external URLs to fetch: most-linked first, then first seen."""
    counts: dict[str, int] = {}
    for account in accounts:
        for url in outbound_links(account, profiles.get(account.id, Profile()), accounts):
            counts[url] = counts.get(url, 0) + 1
    ranked = sorted(counts, key=lambda url: -counts[url])  # Stable: keeps first-seen order.
    return ranked[:MAX_EXTERNAL_FETCHES]


def _same_host_scripts(html: str, base_url: str) -> list[str]:
    host = _host(base_url)
    urls: list[str] = []
    for src in _parse_html(html).scripts:
        url = _resolve(base_url, src)
        if url and _host(url) == host and url not in urls:
            urls.append(url)
    return urls[:MAX_SCRIPTS_PER_SITE]


def _fetch_external(url: str, timeout: int, proxy: str | None) -> str:
    """Page text plus its same-host scripts, under one wall-clock budget."""
    # ponytail: scripts resolve against the requested URL, not a post-redirect one.
    deadline = time.monotonic() + timeout * EXTERNAL_BUDGET_FACTOR
    page = _get(url, timeout, proxy, MAX_PAGE_BYTES, deadline=deadline)
    if page is None:
        return ""
    html = page.decode("utf-8", errors="replace")
    # Personal sites are often client-rendered: the HTML is an empty shell and the
    # links live in the bundle. Each part is truncated on its own so a large shell
    # cannot push the bundle out of the matched text.
    texts = [_page_text(html)]
    for script in _same_host_scripts(html, url):
        body = _get(script, timeout, proxy, MAX_PAGE_BYTES, deadline=deadline)
        if body:
            texts.append(_page_text(body.decode("utf-8", errors="replace")))
    return "\n".join(texts)


def fetch_external_pages(accounts: list[Account], profiles: dict[str, Profile], timeout: int,
                         proxy: str | None = None) -> dict[str, str]:
    """Fetch each one-hop external page once via _get; returns {url: page text}."""
    targets = _external_targets(accounts, profiles)

    def fetch(url: str) -> str:
        try:
            return _fetch_external(url, timeout, proxy)
        except Exception:  # One hostile page must never abort the whole run.
            LOGGER.debug("one-hop fetch failed", exc_info=True)
            return ""

    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        texts = pool.map(fetch, targets)
        return {url: text for url, text in zip(targets, texts) if text}


# --- Evidence ---------------------------------------------------------------

def _domain(url: str) -> str:
    return re.sub(r"^www\.", "", urlsplit(url).hostname or "")


def page_mentions(text: str, target: Account) -> str | None:
    """Return the matched snippet if page text links to the target account."""
    # Page text is lowercased, so match lowercased; the left boundary stops
    # "notgithub.com/bob" or "gist.github.com/bob" from matching github.com/bob.
    left = r"(?<![\w.-])(?:www\.)?"
    domain = _domain(target.url)
    if not any(d in text for d in _equivalent_domains(domain)):
        return None  # Every pattern below contains a domain literally; skip the regexes.
    domains = "(?:" + "|".join(re.escape(d) for d in _equivalent_domains(domain)) + ")"
    path = normalize_url(target.url).partition("/")[2]
    exact = domains + (re.escape("/" + path) if path else "")
    match = re.search(left + "(" + exact + r")(?![\w-])", text)
    if match:
        return match.group(1)
    for alias in target.aliases:
        # At most one path segment before the alias (e.g. /user/alias, /@alias),
        # not any repo / file path that happens to end with it.
        escaped = re.escape(alias.lower())
        pattern = left + "(" + domains + r"/(?:[^\s\"'<>/]+/)?@?" + escaped + r")(?![\w.-])"
        if domain in SUBDOMAIN_PROFILE_DOMAINS:
            pattern += "|" + left + "(" + escaped + r"\." + re.escape(domain) + r")(?![\w.-])"
        match = re.search(pattern, text)
        if match:
            return match.group(1) or match.group(2)
    return None


def _equivalent_domains(domain: str) -> tuple[str, ...]:
    for group in DOMAIN_GROUPS:
        if domain in group:
            return tuple(sorted(group, key=len, reverse=True))  # Longest first.
    return (domain,)


def match_weight(kind: str, low_confidence: bool = False) -> float:
    """Fellegi-Sunter agreement weight in bits, discounted for flagged pages."""
    ratio = 2.0 ** MATCH_WEIGHTS[kind]
    if low_confidence:  # The page is a site artefact with probability f.
        ratio = (1 - FLAGGED_FP_RATE) * ratio + FLAGGED_FP_RATE
    return math.log2(ratio)


def _weight(kind: str, *relied_on: Account) -> float:
    return match_weight(kind, any(a.low_confidence for a in relied_on))


def _link_evidence(a: Account, b: Account, profiles: dict[str, Profile]) -> list[Evidence]:
    found = []
    for src, dst in ((a, b), (b, a)):
        snippet = page_mentions(profiles.get(src.id, Profile()).text, dst)
        if snippet:
            found.append(Evidence(src.id, dst.id, "link", _weight("link", src),
                                  f"{src.site} page links to {snippet}"))
    return found


def _avatar_evidence(a: Account, b: Account, pa: Profile, pb: Profile) -> list[Evidence]:
    if not pa.avatar_hash or pa.avatar_hash != pb.avatar_hash:
        return []
    if a.site == b.site and pa.image_url == pb.image_url:
        return []  # Same site-wide og:image, not a personal avatar.
    return [Evidence(a.id, b.id, "avatar", _weight("avatar", a, b),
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
    return [Evidence(a.id, b.id, "name", _weight("name", a, b),
                     f"same display name '{shared[0]}'")]


def _same_site_evidence(a: Account, b: Account) -> list[Evidence]:
    if a.site != b.site or set(a.aliases) == set(b.aliases):
        return []
    return [Evidence(a.id, b.id, "same_site", _weight("same_site", a, b),
                     f"{a.site} claimed by aliases {', '.join(a.aliases + b.aliases)}")]


def _short(text: str) -> str:
    """Cap page-derived strings embedded in evidence detail."""
    return text if len(text) <= MAX_DETAIL_URL else text[:MAX_DETAIL_URL] + "..."


def _shared_link_evidence(a: Account, b: Account, links: dict[str, tuple[str, ...]],
                          aliases: frozenset[str]) -> list[Evidence]:
    """At most one item per pair: a shared external URL whose host/path names an alias."""
    normalized_b = {normalize_url(url.split("?")[0]) for url in links.get(b.id, ())}
    shared = sorted({normalize_url(url.split("?")[0]) for url in links.get(a.id, ())
                     if _has_alias(url, aliases)} & normalized_b)
    if not shared:
        return []
    return [Evidence(a.id, b.id, "shared_link", _weight("shared_link", a, b),
                     f"both pages link to {_short(shared[0])}")]


def _via_site_evidence(accounts: list[Account], links: dict[str, tuple[str, ...]],
                       external_pages: dict[str, str],
                       linked_pairs: set[frozenset[str]]) -> list[Evidence]:
    """At most one via_site item per unordered pair, none where a direct link exists."""
    linked_urls = {url for urls in links.values() for url in urls if external_pages.get(url)}
    # Each (external page, account) pair is scanned once, then fanned out to linkers.
    mentions = {url: [(dst, snippet) for dst in accounts
                      for snippet in (page_mentions(external_pages[url], dst),) if snippet]
                for url in linked_urls}
    best: dict[frozenset[str], Evidence] = {}
    for src in accounts:
        weight = _weight("via_site", src)
        for url in links.get(src.id, ()):
            for dst, snippet in mentions.get(url, ()):
                pair = frozenset((src.id, dst.id))
                if dst is src or pair in linked_pairs:
                    continue
                if pair not in best or weight > best[pair].weight:
                    best[pair] = Evidence(
                        src.id, dst.id, "via_site", weight,
                        f"{src.site} page links to {_short(normalize_url(url))}, "
                        f"which links to {_short(snippet)}")
    return list(best.values())


def find_evidence(accounts: list[Account], profiles: dict[str, Profile],
                  external_pages: dict[str, str] | None = None) -> list[Evidence]:
    aliases = frozenset(normalize_name(alias) for a in accounts for alias in a.aliases)
    raw_aliases = _all_aliases(accounts)
    links = {a.id: outbound_links(a, profiles.get(a.id, Profile()), accounts) for a in accounts}
    evidence: list[Evidence] = []
    for i, a in enumerate(accounts):
        for b in accounts[i + 1:]:
            pa, pb = profiles.get(a.id, Profile()), profiles.get(b.id, Profile())
            evidence += _link_evidence(a, b, profiles)
            evidence += _avatar_evidence(a, b, pa, pb)
            evidence += _name_evidence(a, b, pa, pb, aliases)
            evidence += _same_site_evidence(a, b)
            evidence += _shared_link_evidence(a, b, links, raw_aliases)
    linked_pairs = {frozenset((e.source, e.target)) for e in evidence if e.kind == "link"}
    return evidence + _via_site_evidence(accounts, links, external_pages or {}, linked_pairs)


# --- Scoring and graph ------------------------------------------------------

def _pair_kinds(evidence: list[Evidence]) -> dict[tuple[str, str], dict[str, float]]:
    """{(source, target): {kind: weight}}; gamma is binary, so the strongest item per kind."""
    pairs: dict[tuple[str, str], dict[str, float]] = {}
    for item in evidence:
        key = tuple(sorted((item.source, item.target)))
        kinds = pairs.get(key, {})
        pairs[key] = {**kinds, item.kind: max(kinds.get(item.kind, -math.inf), item.weight)}
    return pairs


def pair_probability(kinds: dict[str, float]) -> float:
    """Fellegi-Sunter posterior that a pair with these agreeing kinds is one person."""
    return _clip(_sigmoid(_logit(FS_LAMBDA) + math.log(2) * sum(kinds.values())))


def score_accounts(accounts: list[Account], evidence: list[Evidence]) -> dict[str, float]:
    """max(prior, best pair posterior touching the account); see the module docstring."""
    best: dict[str, float] = {}
    for pair, kinds in _pair_kinds(evidence).items():
        probability = pair_probability(kinds)
        for node_id in pair:
            best[node_id] = max(best.get(node_id, 0.0), probability)
    return {
        a.id: round(_clip(max(PRIOR_LOW_CONFIDENCE if a.low_confidence else PRIOR_CLAIMED,
                              best.get(a.id, 0.0))), 3)
        for a in accounts
    }


def _evidence_edges(evidence: list[Evidence]) -> list[dict]:
    items: dict[tuple[str, str], list[Evidence]] = {}
    for item in evidence:
        key = tuple(sorted((item.source, item.target)))
        items[key] = items.get(key, []) + [item]
    return [{
        "source": source, "target": target, "kind": "evidence",
        "weight": round(pair_probability(kinds), 3),
        "evidence": [{"kind": e.kind, "weight": round(e.weight, 2), "detail": e.detail}
                     for e in items[(source, target)]],
    } for (source, target), kinds in _pair_kinds(evidence).items()]


def build_graph(accounts: list[Account], profiles: dict[str, Profile],
                external_pages: dict[str, str] | None = None) -> dict:
    """Build the JSON-serialisable graph: nodes, edges, scores and weights."""
    # 0-bit items (uninformative kinds, fully discounted flagged pages) are not evidence.
    evidence = [e for e in find_evidence(accounts, profiles, external_pages) if e.weight > 0]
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
            "model": "fellegi-sunter", "unit": "bits",
            "FS_M": FS_M, "FS_U": FS_U, "FS_LAMBDA": FS_LAMBDA,
            "FLAGGED_FP_RATE": FLAGGED_FP_RATE, "MATCH_WEIGHTS": MATCH_WEIGHTS,
            "PRIOR_CLAIMED": PRIOR_CLAIMED, "PRIOR_LOW_CONFIDENCE": PRIOR_LOW_CONFIDENCE,
            "WEIGHT_CAP_BITS": WEIGHT_CAP_BITS,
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
                       timeout: int = 60, proxy: str | None = None) -> dict:
    """Fetch evidence, write OUTPUT.html + OUTPUT.json, print the ranking."""
    accounts = collect_accounts(results_by_alias)
    profiles = fetch_profiles(accounts, timeout, proxy)
    external_pages = fetch_external_pages(accounts, profiles, timeout, proxy)
    graph = build_graph(accounts, profiles, external_pages)
    json_path = write_outputs(graph, html_path)
    print(format_ranking(graph))
    print(f"[*] Graph written to {html_path} and {json_path}")
    return graph
