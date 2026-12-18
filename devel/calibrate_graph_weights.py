#!/usr/bin/env python
"""Calibrate the --graph evidence weights with the Fellegi-Sunter model.

Fellegi & Sunter (1969, JASA) score a pair of records by the likelihood ratio
of its comparison vector gamma under "match" (m) and "non-match" (u):

    m_k = P(gamma_k = 1 | match)      u_k = P(gamma_k = 1 | non-match)
    match weight w_k = log2(m_k / u_k)

Parameters are estimated the way Splink recommends
(estimate_u_using_random_sampling, then
estimate_parameters_using_expectation_maximisation; Winkler 1988), and then
made conservative with exact one-sided 95% Clopper-Pearson bounds (Clopper &
Pearson 1934; the "rule of three", Hanley & Lippman-Hand 1983, is its
zero-event approximation):

1. sample-github: ordinary GitHub users (random /users?since= offsets, type
   User, >= 1 public repo, <= MAX_FOLLOWERS followers, no bots). The user's own
   twitter_username and GET /users/{login}/social_accounts links whose URL
   matches a data.json profile template give extra usernames; a user with any
   that differ from the login is a labelled multi-alias person. --pool carries
   a previous sample over (same alias rule). Written to a JSON file (not to the
   repo); GitHub calls back off on 403 / 429 and wait for the rate-limit reset.
2. Each person's aliases are scanned with sherlock() (--local data, NSFW
   excluded) and profiles / one-hop pages fetched with the graph code, all
   cached in --cache-dir.
3. Comparison vectors (flagged "Possible false positive" accounts left out):
   within  = pairs of one alias's accounts           (unlabeled; same_site
             is unobservable because both share the alias)
   alias   = pairs across the two aliases of a labelled person (unlabeled,
             but same_site is observable)
   cross   = sampled pairs across different persons  (non-matches)
4. u_hi = Clopper-Pearson upper bound of the cross agreement rate (also the
   u held fixed inside EM: one rule, no additive smoothing anywhere).
5. m, lambda: EM with u fixed, m shared and one lambda per group (within,
   alias). m_lo = Clopper-Pearson lower bound on the EM expected counts
   (sum of posterior * gamma over sum of posterior: an effective binomial).
6. w_k = max(0, log2(m_lo / u_hi)); FS_LAMBDA = lower bound of lambda_within.
7. Flagged-site false-positive rate f = P(CLAIMED | no account): random
   control usernames that should exist nowhere. Checks cluster by site, so the
   effective sample size is the number of flagged sites; the upper bound f_hi
   is used, i.e. conservative toward "fake".
8. Held-out check: persons split in two halves; parameters fitted on one half
   score the other half's alias pairs (same person) vs cross pairs (different
   people); reports the AUC.
9. Cluster-level uncertainty: leave-one-person-out jackknife of lambda and m.

Usage:

    python devel/calibrate_graph_weights.py sample-github --out users.json [--pool old.json]
    python devel/calibrate_graph_weights.py calibrate --cache-dir DIR --usernames-file users.json
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

KINDS = ("link", "via_site", "shared_link", "avatar", "name", "same_site")
UNOBSERVABLE_WITHIN = frozenset({"same_site"})  # Both accounts share the alias.
GRAPH_PY = os.path.join(ROOT, "sherlock_project", "graph.py")
JSON_OUT = os.path.join(ROOT, "devel", "graph_weights.json")
BEGIN_MARK = "# BEGIN CALIBRATED CONSTANTS"
END_MARK = "# END CALIBRATED CONSTANTS"
CONFIDENCE = 0.95
EM_MAX_ITER = 5000
EM_TOL = 1e-10
CROSS_ACCOUNTS_PER_PERSON = 12
MAX_CROSS_PERSON_PAIRS = 800
MAX_GITHUB_ID = 190_000_000
MAX_FOLLOWERS = 500
GITHUB_PAGES = 30
MAX_DETAIL_CALLS = 2500  # GitHub API calls per sample-github run (--max-calls).
DETAIL_CHUNK = 40
GH_WORKERS = 8
GH_MAX_RETRIES = 6
GH_BACKOFF_SECONDS = 15
MAX_ALIASES = 4  # Usernames per person (login + up to 3 linked accounts).
SOCIAL_HOST_ALIASES = {"twitter.com": "x.com"}  # Old hosts still used in profile links.
MIN_VERDICT_RATIO = 0.5  # Below this a scan is treated as a network failure.
USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{4,39}$")


# --- Exact binomial bounds (pure, unit-tested) -------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta (modified Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for i in range(1, 1000):
        for num in (i * (b - i) * x / ((a + 2 * i - 1) * (a + 2 * i)),
                    -(a + i) * (a + b + i) * x / ((a + 2 * i) * (a + 2 * i + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def beta_inc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                 + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return math.exp(log_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(log_front) * _betacf(b, a, 1 - x) / b


def beta_ppf(q: float, a: float, b: float) -> float:
    """Inverse of I_x(a, b) in x, by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if beta_inc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def cp_upper(k: float, n: float, confidence: float = CONFIDENCE) -> float:
    """One-sided Clopper-Pearson upper bound of a binomial proportion."""
    return 1.0 if k >= n else beta_ppf(confidence, k + 1, n - k)


def cp_lower(k: float, n: float, confidence: float = CONFIDENCE) -> float:
    """One-sided Clopper-Pearson lower bound of a binomial proportion."""
    return 0.0 if k <= 0 or n <= 0 else beta_ppf(1 - confidence, k, n - k + 1)


# --- Fellegi-Sunter EM (pure, unit-tested) ---------------------------------

@dataclass(frozen=True)
class EMResult:
    lam: dict        # Match proportion per group.
    m: dict          # Point estimate per kind.
    agree: dict      # Expected agreements among matches (sum of posterior * gamma).
    mass: dict       # Expected matches where gamma_k was observed.
    group_mass: dict  # Expected matches and pair count per group.
    loglik: float
    iterations: int
    converged: bool
    start: float


def _pattern_likelihood(pattern: tuple, probs: dict, kinds: tuple) -> float:
    like = 1.0
    for kind, value in zip(kinds, pattern):
        if value is not None:  # Missing values are marginalised out.
            like *= probs[kind] if value else 1.0 - probs[kind]
    return like


def estimate_u(patterns: dict, kinds: tuple) -> dict:
    """Clopper-Pearson upper bound of the agreement rate per kind over known non-matches."""
    counts = agreement_counts(patterns, kinds)
    return {k: cp_upper(c["agree"], c["observed"]) for k, c in counts.items()}


def agreement_counts(patterns: dict, kinds: tuple) -> dict:
    return {kind: {"agree": sum(c for p, c in patterns.items() if p[i]),
                   "observed": sum(c for p, c in patterns.items() if p[i] is not None)}
            for i, kind in enumerate(kinds)}


def _e_step(groups: dict, lam: dict, m: dict, u: dict, kinds: tuple):
    rows, loglik = [], 0.0
    for group, patterns in groups.items():
        for pattern, count in patterns.items():
            pm = lam[group] * _pattern_likelihood(pattern, m, kinds)
            pu = (1 - lam[group]) * _pattern_likelihood(pattern, u, kinds)
            loglik += count * math.log(pm + pu)
            rows.append((group, pattern, count, pm / (pm + pu)))
    return rows, loglik


def _m_step(rows: list, groups: dict, m: dict, kinds: tuple):
    lam, group_mass = {}, {}
    for group in groups:
        mass = sum(c * post for g, _, c, post in rows if g == group)
        total = sum(c for g, _, c, _ in rows if g == group)
        lam[group] = min(max(mass / total, 1e-9), 1 - 1e-9)
        group_mass[group] = {"matches": mass, "pairs": total}
    agree, observed, new_m = {}, {}, {}
    for i, kind in enumerate(kinds):
        observed[kind] = sum(c * post for _, p, c, post in rows if p[i] is not None)
        agree[kind] = sum(c * post for _, p, c, post in rows if p[i])
        new_m[kind] = (min(max(agree[kind] / observed[kind], 1e-9), 1 - 1e-9)
                       if observed[kind] > 0 else m[kind])
    return lam, new_m, agree, observed, group_mass


def _em_once(groups: dict, u: dict, kinds: tuple, start: float,
             max_iter: int, tol: float) -> EMResult:
    lam = {group: start for group in groups}
    m = {k: min(0.9, max(0.5, 10 * u[k])) for k in kinds}
    previous = -math.inf
    for iteration in range(1, max_iter + 1):
        rows, loglik = _e_step(groups, lam, m, u, kinds)
        lam, m, agree, mass, group_mass = _m_step(rows, groups, m, kinds)
        if abs(loglik - previous) < tol:
            return EMResult(lam, m, agree, mass, group_mass, loglik, iteration, True, start)
        previous = loglik
    return EMResult(lam, m, agree, mass, group_mass, loglik, max_iter, False, start)


def run_em(groups: dict, u: dict, kinds: tuple, starts: tuple = (0.01, 0.05, 0.2, 0.5),
           max_iter: int = EM_MAX_ITER, tol: float = EM_TOL) -> EMResult:
    """Fellegi-Sunter EM: u fixed, m shared, one lambda per group; best of several starts.

    groups maps a name to {comparison pattern (tuple of 0 / 1 / None): count}.
    """
    groups = {g: p for g, p in groups.items() if p}
    return max((_em_once(groups, u, kinds, s, max_iter, tol) for s in starts),
               key=lambda r: r.loglik)


def conservative_weights(em: EMResult, cross: dict, kinds: tuple) -> dict:
    """m_lo, u_hi and w = max(0, log2(m_lo / u_hi)) per kind (graph.py also caps w)."""
    counts = agreement_counts(cross, kinds)
    u = estimate_u(cross, kinds)
    weights = {}
    for kind in kinds:
        u_hi = u[kind]
        m_lo = cp_lower(em.agree.get(kind, 0.0), em.mass.get(kind, 0.0))
        weights[kind] = {
            "m_lo": m_lo, "u_hi": u_hi, "m_point": em.m.get(kind),
            "m_effective_agree": em.agree.get(kind, 0.0), "m_effective_n": em.mass.get(kind, 0.0),
            "u_agree": counts[kind]["agree"], "u_n": counts[kind]["observed"],
            "w_bits": max(0.0, math.log2(m_lo / u_hi)) if m_lo > 0 else 0.0,
        }
    return weights


# --- GitHub sampling --------------------------------------------------------

class GitHubNotFound(RuntimeError):
    """404: deleted, suspended or renamed account."""


def _sleep_until_reset() -> None:
    try:
        core = json.loads(subprocess.run(["gh", "api", "/rate_limit"], capture_output=True,
                                         text=True, check=True, timeout=60).stdout)
        reset = core["resources"]["core"]["reset"]
    except (subprocess.SubprocessError, json.JSONDecodeError, KeyError):
        reset = time.time() + 60
    wait = max(5.0, reset - time.time() + 5)
    print(f"  rate limited: sleeping {wait:.0f}s", flush=True)
    time.sleep(wait)


def _gh(path: str):
    """gh api GET with back-off on 403 / 429 / 5xx; raises GitHubNotFound on 404."""
    for attempt in range(GH_MAX_RETRIES):
        proc = subprocess.run(["gh", "api", path], capture_output=True, text=True,
                              check=False, timeout=60)
        if proc.returncode == 0:
            return json.loads(proc.stdout)
        error = proc.stderr + proc.stdout
        if "HTTP 404" in error:
            raise GitHubNotFound(path)
        if "rate limit" in error.lower() and "secondary" not in error.lower():
            _sleep_until_reset()
        elif any(f"HTTP {code}" in error for code in (403, 429, 500, 502, 503, 504)):
            time.sleep(GH_BACKOFF_SECONDS * 2 ** attempt)
        else:
            raise subprocess.CalledProcessError(proc.returncode, ["gh", "api", path], error)
    raise subprocess.SubprocessError(f"gh api {path}: still failing after {GH_MAX_RETRIES} tries")


def _gh_remaining() -> int:
    try:
        return int(_gh("/rate_limit")["resources"]["core"]["remaining"])
    except (subprocess.SubprocessError, KeyError, ValueError):
        return 0


def _gh_user(login: str) -> dict | None:
    try:
        return _gh(f"/users/{login}")
    except (GitHubNotFound, subprocess.SubprocessError, json.JSONDecodeError):
        return None


def _gh_social(login: str) -> list:
    try:
        return _gh(f"/users/{login}/social_accounts")
    except (GitHubNotFound, subprocess.SubprocessError, json.JSONDecodeError):
        return []


def _eligible(user: dict) -> bool:
    login = user.get("login", "")
    return (user.get("type") == "User" and not login.endswith("[bot]")
            and bool(USERNAME_RE.match(login)) and (user.get("public_repos") or 0) >= 1
            and (user.get("followers") or 0) <= MAX_FOLLOWERS)


def site_url_patterns(site_data: dict) -> list:
    """(site, regex) per data.json profile URL template; the regex captures the username."""
    patterns = []
    for name, info in site_data.items():
        template = (info.get("url") or "").strip()
        scheme = re.match(r"^https?://", template)
        if not scheme or template.count("{}") != 1:
            continue
        rest = template[scheme.end():].rstrip("/")
        rest = rest.removeprefix("www.")
        if not re.sub(r"[./]", "", rest.replace("{}", "")):
            continue  # No literal host: would match any URL.
        in_host = "{}" in rest.split("/", 1)[0]
        body = re.escape(rest).replace(re.escape("{}"), r"([^/?#.]+)" if in_host else r"([^/?#]+)")
        patterns.append((name, re.compile(
            rf"^https?://(?:www\.|m\.|mobile\.)?{body}/?(?:[?#].*)?$", re.IGNORECASE)))
    return patterns


def username_from_url(url: str, patterns: list) -> tuple | None:
    """(site, username) for a profile URL of a site sherlock checks, else None."""
    url = (url or "").strip()
    for host, canonical in SOCIAL_HOST_ALIASES.items():
        url = re.sub(rf"^(https?://)(?:www\.)?{re.escape(host)}(?=/)", rf"\g<1>{canonical}",
                     url, flags=re.IGNORECASE)
    for site, regex in patterns:
        match = regex.match(url)
        if match and USERNAME_RE.match(match.group(1)):
            return site, match.group(1)
    return None


def social_aliases(user: dict, social: list, patterns: list) -> list:
    """Usernames the user links from their own profile, other than the login.

    Sources: twitter_username, and GET /users/{login}/social_accounts URLs that
    match a profile URL template of a site sherlock checks. Case-insensitive
    duplicates and implausible usernames are dropped; at most MAX_ALIASES - 1.
    """
    login = user["login"]
    found = [((user.get("twitter_username") or "").strip(), "Twitter")]
    for account in social or []:
        parsed = username_from_url(account.get("url", ""), patterns)
        if parsed:
            found.append((parsed[1], parsed[0]))
    seen, aliases = {login.lower()}, []
    for name, site in found:
        if name and USERNAME_RE.match(name) and name.lower() not in seen:
            seen.add(name.lower())
            aliases.append((name, site))
    return aliases[:MAX_ALIASES - 1]


def _lookup(login: str, patterns: list):
    """(eligible user or None, aliases, GitHub calls used)."""
    user = _gh_user(login)
    if user is None or not _eligible(user):
        return None, [], 1
    return user, social_aliases(user, _gh_social(login), patterns), 2


def _relabel_pool(pool: list, patterns: list, tally: dict, sources: dict) -> list:
    """Apply the alias rule to pooled persons; persons that fail the filters stay as they were.

    sources[login][alias] = the site the alias was linked on (see alias_sources).
    """
    with ThreadPoolExecutor(max_workers=GH_WORKERS) as pool_exec:
        looked_up = list(pool_exec.map(lambda p: _lookup(p[0], patterns), pool))
    persons = []
    for person, (user, aliases, _) in zip(pool, looked_up):
        if user is None:
            persons.append(list(person))
            continue
        known = {a.lower() for a in person}
        extra = [name for name, site in aliases if name.lower() not in known]
        for name, site in aliases:
            if name.lower() not in known:
                tally[site] = tally.get(site, 0) + 1
        merged = (list(person) + extra)[:MAX_ALIASES]
        linked = {name: site for name, site in aliases if name in merged}
        if linked:
            sources[merged[0]] = linked
        persons.append(merged)
    return persons


def alias_sources(persons: list) -> dict:
    """{login: {alias: site}} for labelled persons, looked up again on GitHub.

    For samples written before alias_sources was recorded; same rule as sampling.
    """
    from sherlock_project.sites import SitesInformation
    sites = SitesInformation(os.path.join(ROOT, "sherlock_project", "resources", "data.json"),
                             honor_exclusions=False)
    patterns = site_url_patterns({site.name: site.information for site in sites})
    sources: dict = {}
    _relabel_pool([tuple(p) for p in persons if len(p) > 1], patterns, {}, sources)
    return sources


def sample_github(out: str, n: int, labelled: int, seed: int, pool_file: str | None = None,
                  max_calls: int = MAX_DETAIL_CALLS) -> None:
    from sherlock_project.sites import SitesInformation
    sites = SitesInformation(os.path.join(ROOT, "sherlock_project", "resources", "data.json"),
                             honor_exclusions=False)
    patterns = site_url_patterns({site.name: site.information for site in sites})
    rng = random.Random(seed)
    tally: dict = {}
    sources: dict = {}
    pool, pool_meta = [], None
    if pool_file:
        with open(pool_file, "rb") as f:
            raw = f.read()
        previous = json.loads(raw)
        pool = _relabel_pool([tuple(p) for p in previous["persons"]], patterns, tally, sources)
        pool_meta = {"procedure": previous.get("procedure"), "seed": previous.get("seed"),
                     "persons": len(pool), "sha256": hashlib.sha256(raw).hexdigest()}
    taken = {a.lower() for p in pool for a in p}
    pairs = [p for p in pool if len(p) > 1]
    singles = [p for p in pool if len(p) == 1]
    pages = candidates = calls = 0
    while calls < max_calls and not (len(pairs) >= labelled and len(pairs) + len(singles) >= n):
        batch = []
        for _ in range(GITHUB_PAGES):
            since = rng.randrange(1, MAX_GITHUB_ID)
            batch += [u["login"] for u in _gh(f"/users?since={since}&per_page=100")
                      if u.get("type") == "User" and u["login"].lower() not in taken]
            pages += 1
        rng.shuffle(batch)
        candidates += len(batch)
        for chunk_start in range(0, len(batch), DETAIL_CHUNK):
            if calls >= max_calls or (len(pairs) >= labelled and len(pairs) + len(singles) >= n):
                break
            if _gh_remaining() < 3 * DETAIL_CHUNK:
                _sleep_until_reset()
            chunk = batch[chunk_start:chunk_start + DETAIL_CHUNK]
            with ThreadPoolExecutor(max_workers=GH_WORKERS) as pool_exec:
                looked_up = list(pool_exec.map(lambda login: _lookup(login, patterns), chunk))
            for user, aliases, used in looked_up:  # In candidate order: deterministic.
                calls += used
                if user is None or user["login"].lower() in taken:
                    continue  # Deleted / suspended (404), filtered out or already sampled.
                person = [user["login"]] + [name for name, _ in aliases]
                if any(a.lower() in taken for a in person):
                    continue  # Overlaps a person already in the sample.
                if aliases and len(pairs) < labelled:
                    pairs.append(person)
                elif not aliases and len(pairs) + len(singles) < n - max(0, labelled - len(pairs)):
                    singles.append(person)
                else:
                    continue
                taken.update(a.lower() for a in person)
                if aliases:
                    sources[user["login"]] = dict(aliases)
                for _, site in aliases:
                    tally[site] = tally.get(site, 0) + 1
            print(f"  {calls} calls: {len(pairs)} labelled, {len(singles)} single", flush=True)
    persons = pairs + singles
    report = {"procedure": (f"gh api /users?since=<uniform 1..{MAX_GITHUB_ID}>&per_page=100 in "
                            f"batches of {GITHUB_PAGES} random offsets, each batch shuffled; kept "
                            f"type=User, not a bot, login {USERNAME_RE.pattern}, public_repos>=1, "
                            f"followers<={MAX_FOLLOWERS}; aliases = twitter_username plus "
                            f"GET /users/{{login}}/social_accounts URLs matching a data.json "
                            f"profile URL template, username {USERNAME_RE.pattern}, != login "
                            f"(case-insensitive), at most {MAX_ALIASES} aliases per person; "
                            f"a person with >= 1 alias is labelled (until {labelled} labelled), "
                            f"otherwise single-alias (until {n} persons)"
                            + ("; the pooled previous sample is carried over with the same "
                               "alias rule applied to its persons that pass the filters"
                               if pool_meta else "")),
              "seed": seed, "pages": pages, "candidates": candidates, "github_calls": calls,
              "alias_sites": dict(sorted(tally.items(), key=lambda kv: -kv[1])),
              "pool": pool_meta, "persons": persons, "alias_sources": sources}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[*] {len(pairs)} labelled + {len(singles)} single persons -> {out}")


# --- Data collection --------------------------------------------------------

class ScanFailed(RuntimeError):
    """Most sites gave no verdict; the scan is not usable."""


def _cache_path(cache_dir: str, kind: str, key: str) -> str:
    return os.path.join(cache_dir, f"{kind}_{re.sub(r'[^A-Za-z0-9_.+-]', '_', key)}.pkl.gz")


def _load(path: str):
    with gzip.open(path, "rb") as f:
        # Only files this script wrote into --cache-dir; never point it at foreign data.
        return pickle.load(f)


def _dump(path: str, data) -> None:
    with gzip.open(path + ".tmp", "wb") as f:
        pickle.dump(data, f)
    os.replace(path + ".tmp", path)


def load_site_data() -> dict:
    from sherlock_project.sites import SitesInformation
    sites = SitesInformation(os.path.join(ROOT, "sherlock_project", "resources", "data.json"),
                             honor_exclusions=False)
    sites.remove_nsfw_sites()
    return {site.name: site.information for site in sites}


def scan(username: str, site_data: dict, timeout: int, cache_dir: str) -> dict:
    """sherlock() results without response bodies, cached per username."""
    path = _cache_path(cache_dir, "scan", username)
    if os.path.exists(path):
        return _load(path)
    from sherlock_project.notify import QueryNotify
    from sherlock_project.sherlock import sherlock
    started = time.monotonic()
    from sherlock_project.result import QueryStatus
    raw = sherlock(username, site_data, QueryNotify(), timeout=timeout)
    results = {site: {"url_user": info.get("url_user"), "status": info.get("status")}
               for site, info in raw.items()}
    verdicts = sum(1 for info in results.values() if info["status"] is not None
                   and info["status"].status in (QueryStatus.CLAIMED, QueryStatus.AVAILABLE))
    if verdicts < MIN_VERDICT_RATIO * len(results):
        # Network trouble (most sites errored): never cache, the person is skipped.
        raise ScanFailed(f"{username}: only {verdicts}/{len(results)} sites gave a verdict")
    _dump(path, results)
    print(f"  scanned {username} in {time.monotonic() - started:.0f}s", flush=True)
    return results


def collect(aliases: tuple, site_data: dict, timeout: int, cache_dir: str) -> dict:
    """Accounts, profiles and one-hop pages for one person (all aliases at once), cached."""
    path = _cache_path(cache_dir, "graph", "+".join(aliases))
    if os.path.exists(path):
        return _load(path)
    from sherlock_project import graph
    results = {alias: scan(alias, site_data, timeout, cache_dir) for alias in aliases}
    started = time.monotonic()
    accounts = graph.collect_accounts(results)
    profiles = graph.fetch_profiles(accounts, timeout)
    pages = graph.fetch_external_pages(accounts, profiles, timeout)
    data = {"accounts": accounts, "profiles": profiles, "pages": pages}
    _dump(path, data)
    print(f"  fetched {len(accounts)} profiles, {len(pages)} one-hop pages for "
          f"{'+'.join(aliases)} in {time.monotonic() - started:.0f}s", flush=True)
    return data


# --- Comparison vectors -----------------------------------------------------

def _kinds_by_pair(evidence: list) -> dict:
    pairs: dict = {}
    for item in evidence:
        key = frozenset((item.source, item.target))
        pairs[key] = pairs.get(key, frozenset()) | {item.kind}
    return pairs


def _pattern(kinds_present: frozenset, unobservable: frozenset = frozenset()) -> tuple:
    return tuple(None if k in unobservable else int(k in kinds_present) for k in KINDS)


def _merge(*counters: dict) -> dict:
    merged: dict = {}
    for counts in counters:
        for pattern, count in counts.items():
            merged[pattern] = merged.get(pattern, 0) + count
    return merged


def _trusted(data: dict) -> list:
    return [a for a in data["accounts"] if not a.low_confidence]


def _known_pairs(accounts: list, login: str, linked: dict) -> list:
    """(GitHub account of the login, account it links to) pairs: true matches by label.

    linked = {alias: site} from the login's own GitHub profile (alias_sources).
    """
    by_key = {(a.site, a.aliases[0]): a for a in accounts}
    github = by_key.get(("GitHub", login))
    if github is None:
        return []
    return [(github, by_key[(site, alias)]) for alias, site in linked.items()
            if (site, alias) in by_key]


def person_patterns(data: dict, login: str = "", linked: dict | None = None) -> dict:
    """{"within", "alias", "known"} patterns for one person's account pairs.

    "known" holds the labelled true matches (see _known_pairs); it is only used
    by the held-out check, never by the fit.
    """
    from sherlock_project import graph
    accounts = [a for a in _trusted(data) if len(set(a.aliases)) == 1]
    found = _kinds_by_pair(graph.find_evidence(accounts, data["profiles"], data["pages"]))
    groups: dict = {"within": {}, "alias": {}}
    for a, b in combinations(accounts, 2):
        kinds = found.get(frozenset((a.id, b.id)), frozenset())
        if a.aliases[0] == b.aliases[0]:
            groups["within"] = _merge(groups["within"], {_pattern(kinds, UNOBSERVABLE_WITHIN): 1})
        else:
            groups["alias"] = _merge(groups["alias"], {_pattern(kinds): 1})
    groups["known"] = _merge(*({_pattern(found.get(frozenset((a.id, b.id)), frozenset())): 1}
                               for a, b in _known_pairs(accounts, login, linked or {})))
    return groups


def cross_patterns(data_u: dict, data_v: dict, rng: random.Random,
                   per_person: int = CROSS_ACCOUNTS_PER_PERSON) -> dict:
    """Comparison patterns of sampled pairs across two persons (non-matches)."""
    from sherlock_project import graph

    def sample(data):
        trusted = _trusted(data)
        return rng.sample(trusted, min(per_person, len(trusted)))

    sub_u, sub_v = sample(data_u), sample(data_v)
    ids_u = {a.id for a in sub_u}
    sub_v = [b for b in sub_v if b.id not in ids_u]
    found = _kinds_by_pair(graph.find_evidence(
        sub_u + sub_v, {**data_u["profiles"], **data_v["profiles"]},
        {**data_u["pages"], **data_v["pages"]}))
    return _merge(*({_pattern(found.get(frozenset((a.id, b.id)), frozenset())): 1}
                    for a in sub_u for b in sub_v))


def flagged_fp_rate(control_scans: list, site_data: dict) -> dict:
    """CLAIMED rate of random usernames on flagged / other sites, with CP upper bound."""
    from sherlock_project.result import QueryStatus
    flagged = {name for name, info in site_data.items() if info.get("possibleFalsePositive")}
    tally = {"flagged": [0, 0], "other": [0, 0]}
    for results in control_scans:
        for site, info in results.items():
            status = info["status"].status if info.get("status") else None
            if status not in (QueryStatus.CLAIMED, QueryStatus.AVAILABLE):
                continue  # Errors / WAF blocks are not a verdict.
            group = "flagged" if site in flagged else "other"
            tally[group] = [tally[group][0] + (status == QueryStatus.CLAIMED), tally[group][1] + 1]
    sites = {"flagged": len(flagged), "other": len(site_data) - len(flagged)}
    return {group: {"claimed": c, "checks": n, "rate": c / n if n else None,
                    "effective_n": sites[group],
                    "upper": cp_upper(sites[group] * c / n, sites[group]) if n else 1.0}
            for group, (c, n) in tally.items()}


# --- Fitting and the held-out check -----------------------------------------

def fit(persons: list, per_person: dict, cross: dict, starts: tuple | None = None) -> dict:
    """EM + conservative bounds on the given persons' pairs."""
    keys = {"+".join(p) for p in persons}
    within = _merge(*(per_person[k]["within"] for k in keys))
    alias = _merge(*(per_person[k]["alias"] for k in keys))
    cross_pairs = _merge(*(c for (a, b), c in cross.items() if a in keys and b in keys))
    em = run_em({"within": within, "alias": alias}, estimate_u(cross_pairs, KINDS), KINDS,
                **({"starts": starts} if starts else {}))
    within_n = em.group_mass["within"]["pairs"]
    return {"em": em, "weights": conservative_weights(em, cross_pairs, KINDS),
            "lambda_lo": cp_lower(em.lam["within"] * within_n, within_n),
            "pairs": {"within": sum(within.values()), "alias": sum(alias.values()),
                      "cross": sum(cross_pairs.values())}}


def _score(pattern: tuple, weights: dict) -> float:
    return sum(weights[k]["w_bits"] for k, v in zip(KINDS, pattern) if v)


def auc(positive: dict, negative: dict, weights: dict) -> float:
    """P(score of a random positive pair > a random negative pair), ties count half."""
    wins = ties = 0.0
    for p, cp in positive.items():
        for n, cn in negative.items():
            sp, sn = _score(p, weights), _score(n, weights)
            wins += cp * cn * (sp > sn)
            ties += cp * cn * (sp == sn)
    total = sum(positive.values()) * sum(negative.values())
    return (wins + ties / 2) / total if total else float("nan")


def _without(patterns: dict, kind: str) -> dict:
    """Patterns with one kind marked unobserved (scores as absent)."""
    index = KINDS.index(kind)
    return _merge(*({p[:index] + (None,) + p[index + 1:]: c} for p, c in patterns.items()))


def held_out_check(persons: list, per_person: dict, cross: dict, rng: random.Random) -> dict:
    """Fit on half the persons, score the other half.

    Two positive sets. "alias pairs" are all cross-alias pairs of a labelled
    person; most of them are different people who share a username, so their
    AUC stays near 0.5 by construction. "known matches" are the GitHub account
    and the profile it links to (true by label). Their GitHub page links that
    profile, so `link` is masked on both sides for an unbiased comparison.
    """
    labelled = [p for p in persons if len(p) > 1]
    singles = [p for p in persons if len(p) == 1]
    rng.shuffle(labelled)
    rng.shuffle(singles)
    train = labelled[::2] + singles[::2]
    test = labelled[1::2] + singles[1::2]
    fitted = fit(train, per_person, cross)
    keys = {"+".join(p) for p in test}
    positive = _merge(*(per_person[k]["alias"] for k in keys))
    negative = _merge(*(c for (a, b), c in cross.items() if a in keys and b in keys))
    w = fitted["weights"]
    known = _without(_merge(*(per_person[k]["known"] for k in keys)), "link")
    negative_masked = _without(negative, "link")
    known_check = {
        "pairs": sum(known.values()),
        "auc_without_link": auc(known, negative_masked, w),
        "with_evidence_without_link": sum(c for p, c in known.items() if _score(p, w) > 0),
        "cross_with_evidence_without_link":
            sum(c for p, c in negative_masked.items() if _score(p, w) > 0),
    }
    return {"train_persons": len(train), "test_persons": len(test), "known_matches": known_check,
            "test_alias_pairs": sum(positive.values()), "test_cross_pairs": sum(negative.values()),
            "auc": auc(positive, negative, w),
            "alias_pairs_with_evidence": sum(c for p, c in positive.items() if _score(p, w) > 0),
            "cross_pairs_with_evidence": sum(c for p, c in negative.items() if _score(p, w) > 0)}


def jackknife(persons: list, per_person: dict, cross: dict, final: dict) -> dict:
    """Leave-one-person-out estimates: mean, standard error and a 95% normal interval."""
    start = (final["em"].start,)
    fits = [fit(persons[:i] + persons[i + 1:], per_person, cross, start)
            for i in range(len(persons))]
    values = {f"lambda_{g}": [f["em"].lam.get(g, math.nan) for f in fits]
              for g in final["em"].lam}
    values.update({f"m_{k}": [f["em"].m[k] for f in fits] for k in KINDS})
    full = {f"lambda_{g}": v for g, v in final["em"].lam.items()}
    full.update({f"m_{k}": final["em"].m[k] for k in KINDS})
    n, out = len(fits), {}
    for name, series in values.items():
        mean = sum(series) / n
        se = math.sqrt((n - 1) / n * sum((x - mean) ** 2 for x in series))
        out[name] = {"estimate": full[name], "jackknife_se": se,
                     "interval95": [full[name] - 1.96 * se, full[name] + 1.96 * se]}
    return out


# --- Output -----------------------------------------------------------------

def constants_block(m: dict, u: dict, lam: float, fp: float, date: str) -> str:
    def fmt(values):
        return "{\n" + "".join(f'    "{k}": {values[k]:.6g},\n' for k in KINDS) + "}"
    return (f"{BEGIN_MARK}\n"
            f"# Generated by devel/calibrate_graph_weights.py on {date}: one-sided 95%\n"
            f"# Clopper-Pearson bounds (FS_M lower, FS_U upper, FS_LAMBDA lower,\n"
            f"# FLAGGED_FP_RATE upper). Inputs and sample sizes: devel/graph_weights.json.\n"
            f"FS_M = {fmt(m)}\n"
            f"FS_U = {fmt(u)}\n"
            f"FS_LAMBDA = {lam:.6g}\n"
            f"FLAGGED_FP_RATE = {fp:.6g}\n"
            f"{END_MARK}")


def write_constants(block: str, path: str = GRAPH_PY) -> None:
    with open(path, encoding="utf-8") as f:
        source = f.read()
    pattern = re.compile(re.escape(BEGIN_MARK) + ".*?" + re.escape(END_MARK), re.DOTALL)
    if not pattern.search(source):
        raise SystemExit(f"constants markers not found in {path}")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(pattern.sub(lambda _: block, source))
    os.replace(path + ".tmp", path)  # Atomic: graph.py is never half-written.


def _random_controls(count: int, rng: random.Random) -> list:
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"
    return ["".join(rng.choice(alphabet) for _ in range(16)) for _ in range(count)]


def _report(args, sample: dict, persons: list, data: dict, final: dict, extra: dict,
            raw_file: bytes) -> dict:
    em, fp = final["em"], extra["fp"]
    return {
        "model": "Fellegi-Sunter; u from cross-person pairs; m and lambda by EM (u fixed, "
                 "groups within/alias); one-sided 95% Clopper-Pearson bounds",
        "date": datetime.date.today().isoformat(), "timeout": args.timeout, "seed": args.seed,
        "sampling": {"procedure": sample.get("procedure"), "seed": sample.get("seed"),
                     "persons": len(persons), "labelled_persons": sum(len(p) > 1 for p in persons),
                     "usernames_file_sha256": hashlib.sha256(raw_file).hexdigest(),
                     "note": "usernames of private individuals are kept out of the repo"},
        "accounts": {"claimed": sum(len(d["accounts"]) for d in data.values()),
                     "trusted": sum(len(_trusted(d)) for d in data.values())},
        "pairs": final["pairs"],
        "em": {"lambda": em.lam, "lambda_within_lower": final["lambda_lo"],
               "loglik": em.loglik, "iterations": em.iterations, "converged": em.converged,
               "best_start_lambda": em.start, "group_mass": em.group_mass},
        "weights": final["weights"],
        "jackknife": extra["jackknife"],
        "held_out_check": extra["check"],
        "false_positive_rates": fp,
        "prior_claimed": math.sqrt(final["lambda_lo"]),
        "prior_low_confidence": math.sqrt(final["lambda_lo"]) * (1 - fp["flagged"]["upper"]),
    }


def calibrate(args: argparse.Namespace) -> None:
    os.makedirs(args.cache_dir, exist_ok=True)
    rng = random.Random(args.seed)
    with open(args.usernames_file, "rb") as f:
        raw_file = f.read()
    sample = json.loads(raw_file)
    persons = [tuple(p) for p in sample["persons"]]
    site_data = load_site_data()
    print(f"[*] {len(site_data)} sites; {len(persons)} persons", flush=True)
    data = {}
    for person in persons:
        try:
            data["+".join(person)] = collect(person, site_data, args.timeout, args.cache_dir)
        except ScanFailed as error:
            print(f"  skipping person: {error}", flush=True)
    persons = [p for p in persons if "+".join(p) in data]
    controls = [scan(c, site_data, args.timeout, args.cache_dir)
                for c in _random_controls(args.controls, rng)]
    linked = sample.get("alias_sources")
    if linked is None:
        print("[*] names file has no alias_sources; looking them up on GitHub", flush=True)
        linked = alias_sources(persons)
    per_person = {"+".join(p): person_patterns(data["+".join(p)], p[0], linked.get(p[0]))
                  for p in persons}
    person_pairs = list(combinations(sorted(data), 2))
    person_pairs = rng.sample(person_pairs, min(MAX_CROSS_PERSON_PAIRS, len(person_pairs)))
    cross = {(a, b): cross_patterns(data[a], data[b], rng) for a, b in person_pairs}

    check = held_out_check(list(persons), per_person, cross, random.Random(args.seed))
    final = fit(persons, per_person, cross)
    fp = flagged_fp_rate(controls, site_data)
    extra = {"check": check, "fp": fp, "jackknife": jackknife(persons, per_person, cross, final)}
    report = _report(args, sample, persons, data, final, extra, raw_file)
    print(json.dumps({k: report[k] for k in ("accounts", "pairs", "em", "weights", "jackknife",
                                             "held_out_check", "false_positive_rates",
                                             "prior_claimed", "prior_low_confidence")},
                     indent=2, default=str))
    if args.no_write:
        return
    with open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    w = final["weights"]
    write_constants(constants_block({k: w[k]["m_lo"] for k in KINDS},
                                    {k: w[k]["u_hi"] for k in KINDS},
                                    final["lambda_lo"], fp["flagged"]["upper"],
                                    report["date"]))
    print(f"[*] Wrote {JSON_OUT} and the constants block in {GRAPH_PY}")


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample-github", help="Sample ordinary GitHub users.")
    sample.add_argument("--out", required=True)
    sample.add_argument("-n", type=int, default=60, help="Persons in total (default 60).")
    sample.add_argument("--labelled", type=int, default=20, help="Two-alias persons wanted.")
    sample.add_argument("--seed", type=int, default=1969)
    sample.add_argument("--pool", help="Previous usernames file to carry over (and relabel).")
    sample.add_argument("--max-calls", type=int, default=MAX_DETAIL_CALLS,
                        help="GitHub API call budget for user lookups.")
    run = sub.add_parser("calibrate", help="Scan, fit and write the constants.")
    run.add_argument("--cache-dir", required=True, help="Where scans / profiles are cached.")
    run.add_argument("--usernames-file", required=True, help="Output of sample-github.")
    run.add_argument("--controls", type=int, default=3, help="Random control usernames.")
    run.add_argument("--timeout", type=int, default=15)
    run.add_argument("--seed", type=int, default=1969)
    run.add_argument("--no-write", action="store_true", help="Do not touch graph.py / JSON.")
    return parser.parse_args(argv)


def main(argv: list | None = None) -> None:
    args = parse_args(argv)
    if args.command == "sample-github":
        sample_github(args.out, args.n, args.labelled, args.seed, args.pool, args.max_calls)
    else:
        calibrate(args)


if __name__ == "__main__":
    main()
