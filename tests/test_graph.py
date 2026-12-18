"""Offline tests for the alias graph (no network)."""
import ast
import json
import math
import sys
from typing import ClassVar

from sherlock_project import graph, graph_fetch
from sherlock_project.graph import Account, Profile
from sherlock_project.graph_render import render_html, write_outputs
from sherlock_project.result import QueryResult, QueryStatus

GITHUB_HTML = """<html><head>
<title>JelyFishhhhhh (Jely Fish) &middot; GitHub</title>
<meta property="og:image" content="https://avatars.example/u/1.png">
</head><body>
<a href="https://twitter.com/JelyF1shhhhhh">twitter</a>
<script>{"blog":"https:\\/\\/www.reddit.com\\/user\\/JelyFishhhhhh\\/"}</script>
</body></html>"""


def _result(site, alias, url, status=QueryStatus.CLAIMED, context=None):
    return {"url_user": url, "status": QueryResult(alias, site, url, status, context=context)}


def _account(site, url, aliases=("alias",), low=False):
    return Account(id=graph.normalize_url(url), site=site, url=url, aliases=aliases, low_confidence=low)


def test_collect_accounts_merges_aliases_and_skips_non_claimed():
    results = {
        "JelyF1shhhhhh": {
            "GitHub": _result("GitHub", "JelyF1shhhhhh", "https://github.com/JelyF1shhhhhh"),
            "Flaky": _result("Flaky", "JelyF1shhhhhh", "https://flaky.io/x", context="Possible false positive"),
            "Gone": _result("Gone", "JelyF1shhhhhh", "https://gone.io/x", QueryStatus.AVAILABLE),
        },
        "jelyf1shhhhhh": {
            "GitHub": _result("GitHub", "jelyf1shhhhhh", "https://github.com/jelyf1shhhhhh"),
        },
    }

    accounts = {a.site: a for a in graph.collect_accounts(results)}

    assert set(accounts) == {"GitHub", "Flaky"}
    assert accounts["GitHub"].aliases == ("JelyF1shhhhhh", "jelyf1shhhhhh")
    assert accounts["Flaky"].low_confidence is True
    assert accounts["GitHub"].low_confidence is False


def test_parse_profile_extracts_names_and_avatar():
    profile = graph.parse_profile(GITHUB_HTML, "https://github.com/JelyFishhhhhh")

    assert "jely fish" in profile.names
    assert "jelyfishhhhhh" in profile.names
    assert profile.image_url == "https://avatars.example/u/1.png"


def test_page_mentions_matches_href_and_json_escaped_bio():
    text = graph.parse_profile(GITHUB_HTML, "https://github.com/x").text
    twitter = _account("Twitter", "https://x.com/JelyF1shhhhhh", ("JelyF1shhhhhh",))
    reddit = _account("Reddit", "https://www.reddit.com/user/JelyFishhhhhh", ("JelyFishhhhhh",))
    other = _account("Twitter", "https://twitter.com/JelyF1shhhhhh2", ("JelyF1shhhhhh2",))

    assert graph.page_mentions(text, reddit) == "reddit.com/user/jelyfishhhhhh"
    assert graph.page_mentions(text, other) is None
    # data.json uses x.com, the page links twitter.com: equivalent domains match.
    assert graph.page_mentions(text, twitter) == "twitter.com/jelyf1shhhhhh"


def test_find_evidence_signals():
    gh = _account("GitHub", "https://github.com/JelyFishhhhhh", ("JelyFishhhhhh",))
    rd = _account("Reddit", "https://www.reddit.com/user/JelyFishhhhhh", ("JelyFishhhhhh",))
    gl = _account("GitLab", "https://gitlab.com/JelyF1shhhhhh", ("JelyF1shhhhhh",))
    gh2 = _account("GitHub", "https://github.com/JelyF1shhhhhh", ("JelyF1shhhhhh",))
    profiles = {
        gh.id: graph.parse_profile(GITHUB_HTML, gh.url),
        gl.id: Profile(names=frozenset({"jely fish", "jelyf1shhhhhh"}), avatar_hash="abc",
                       image_url="https://gitlab.example/a.png"),
        rd.id: Profile(avatar_hash="abc", image_url="https://reddit.example/a.png"),
    }

    kinds = {(e.kind, e.source, e.target) for e in graph.find_evidence([gh, rd, gl, gh2], profiles)}

    assert ("link", gh.id, rd.id) in kinds
    assert ("name", gh.id, gl.id) in kinds
    assert ("avatar", rd.id, gl.id) in kinds
    assert ("same_site", gh.id, gh2.id) in kinds
    # The alias itself is never counted as a shared display name.
    assert not any(k[0] == "name" and rd.id in k for k in kinds)


def test_same_site_logo_is_not_avatar_evidence():
    a = _account("Site", "https://site.io/a", ("a",))
    b = _account("Site", "https://site.io/b", ("b",))
    logo = Profile(avatar_hash="logo", image_url="https://site.io/logo.png")

    evidence = graph.find_evidence([a, b], {a.id: logo, b.id: logo})

    assert [e.kind for e in evidence] == ["same_site"]


def test_score_fellegi_sunter_and_low_confidence_down_weighting():
    # Replaces the noisy-OR test: an account scores max(prior, best pair posterior).
    strong = _account("A", "https://a.io/x")
    linked = _account("B", "https://b.io/x")
    flaky = _account("C", "https://c.io/x", low=True)
    lonely = _account("D", "https://d.io/x")
    evidence = [graph.Evidence(strong.id, linked.id, "link", graph.match_weight("link"), "")]

    scores = graph.score_accounts([strong, linked, flaky, lonely], evidence)

    pair = graph.pair_probability({"link": graph.MATCH_WEIGHTS["link"]})
    expected = round(max(graph.PRIOR_CLAIMED, pair), 3)
    assert scores[strong.id] == scores[linked.id] == expected
    assert scores[lonely.id] == round(graph.PRIOR_CLAIMED, 3)
    assert scores[flaky.id] == round(graph.PRIOR_LOW_CONFIDENCE, 3)
    assert all(graph.P_MIN <= s <= graph.P_MAX for s in scores.values())


def test_low_confidence_page_link_is_down_weighted():
    flaky = _account("Flaky", "https://flaky.io/x", ("x",), low=True)
    real = _account("Real", "https://real.io/x", ("x",))
    profiles = {flaky.id: Profile(text="see real.io/x")}

    [link] = [e for e in graph.find_evidence([flaky, real], profiles) if e.kind == "link"]

    f = graph.FLAGGED_FP_RATE
    ratio = 2 ** graph.MATCH_WEIGHTS["link"]
    assert link.weight == math.log2((1 - f) * ratio + f)
    assert abs(link.weight) <= abs(graph.MATCH_WEIGHTS["link"])


def test_build_graph_and_outputs(tmp_path):
    gh = _account("GitHub", "https://github.com/JelyFishhhhhh", ("JelyFishhhhhh",))
    rd = _account("Reddit", "https://www.reddit.com/user/JelyFishhhhhh", ("JelyFishhhhhh",))
    profiles = {gh.id: graph.parse_profile(GITHUB_HTML, gh.url)}

    result = graph.build_graph([gh, rd], profiles)
    json_path = write_outputs(result, str(tmp_path / "g.html"))

    assert result["aliases"] == ["JelyFishhhhhh"]
    assert {e["kind"] for e in result["edges"]} == {"alias", "evidence"}
    with open(json_path) as f:
        assert json.load(f)["nodes"] == result["nodes"]
    assert "GitHub" in graph.format_ranking(result)


def test_render_html_escapes_script_breakout():
    hostile = {"nodes": [{"label": "</script><script>alert(1)</script>"}], "edges": []}

    html = render_html(hostile)

    assert "</script><script>alert(1)" not in html


def test_page_mentions_requires_boundaries():
    gh = _account("GitHub", "https://github.com/bob", ("bob",))

    assert graph.page_mentions("see https://www.github.com/bob/", gh) == "github.com/bob"
    assert graph.page_mentions("github.com/user/bob", gh) == "github.com/user/bob"
    for text in ("notgithub.com/bob", "gist.github.com/bob", "github.com/org/repos/bob", "github.com/bobby"):
        assert graph.page_mentions(text, gh) is None, text


def test_error_page_titles_give_no_names():
    for title in ("Access Denied", "Just a moment...", "Attention Required! | Cloudflare", "403 Forbidden"):
        assert graph.candidate_names(title) == frozenset(), title


def test_non_public_urls_are_refused():
    for host in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "0.0.0.0"):
        assert graph.is_public_host(host) is False, host
    assert graph._allowed_url("file:///etc/passwd", None) is False
    assert graph._allowed_url("ftp://example.com/x", None) is False
    # With a proxy, names are not resolved locally (no DNS leak) but literal IPs are checked.
    assert graph._allowed_url("http://169.254.169.254/latest", "socks5://127.0.0.1:9050") is False
    assert graph._allowed_url("http://localhost/x", "socks5://127.0.0.1:9050") is False
    assert graph._allowed_url("https://example.com/x", "socks5://127.0.0.1:9050") is True


def _serve(handler_body):
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        hits: ClassVar[list] = []

        def log_message(self, *args):
            pass

        def do_GET(self):
            Handler.hits.append(self.path)
            handler_body(self)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, Handler.hits


def test_get_refuses_redirect_to_internal_host(monkeypatch):
    def body(handler):
        if handler.path == "/redir":
            handler.send_response(302)
            handler.send_header("Location", f"http://127.0.0.1:{handler.server.server_port}/secret")
            handler.end_headers()
        else:
            handler.send_response(200)
            handler.end_headers()
            handler.wfile.write(b"secret")

    server, hits = _serve(body)
    # Pretend "localhost" is a public site; 127.0.0.1 stays internal.
    monkeypatch.setattr(graph_fetch, "is_public_host", lambda host: host == "localhost")

    assert graph._get(f"http://localhost:{server.server_port}/redir", 2, None, 1000) is None
    assert hits == ["/redir"]
    server.shutdown()


def test_get_aborts_slow_responses_at_deadline(monkeypatch):
    import time

    def body(handler):
        handler.send_response(200)
        handler.end_headers()
        try:
            for _ in range(20):
                handler.wfile.write(b"a")
                handler.wfile.flush()
                time.sleep(0.3)
        except OSError:
            pass

    server, _ = _serve(body)
    monkeypatch.setattr(graph_fetch, "is_public_host", lambda host: True)

    started = time.monotonic()
    assert graph._get(f"http://127.0.0.1:{server.server_port}/", 1, None, 1000) is None
    assert time.monotonic() - started < 4  # timeout 1s * DEADLINE_FACTOR, not 6s of trickle
    server.shutdown()


def test_page_mentions_equivalent_domains_keep_boundaries():
    tw = _account("Twitter", "https://x.com/bob", ("bob",))
    rd = _account("Reddit", "https://www.reddit.com/user/bob", ("bob",))
    md = _account("Medium", "https://medium.com/@bob", ("bob",))

    assert graph.page_mentions("https://mobile.twitter.com/bob", tw) == "mobile.twitter.com/bob"
    assert graph.page_mentions("old.reddit.com/u/bob", rd) == "old.reddit.com/u/bob"
    assert graph.page_mentions("https://bob.medium.com/", md) == "bob.medium.com"
    for text in ("nottwitter.com/bob", "api.twitter.com/bob", "twitter.com/bobby",
                 "evilx.com/bob", "notbob.medium.com", "bob.medium.com.evil.io"):
        assert graph.page_mentions(text, tw if "medium" not in text else md) is None, text


PERSONAL_SITE = "https://jelyf1shhhhhh.w1nter.cc/"
GH_ONEHOP_HTML = f"""<html><head><title>JelyFishhhhhh</title></head><body>
<a href="/features">features</a>
<a href="https://docs.github.com/JelyF1shhhhhh">same site</a>
<a rel="nofollow me" href="{PERSONAL_SITE}">blog</a>
<a href="https://x.com/JelyF1shhhhhh">found account</a>
<a href="https://ads.example/promo">unrelated</a>
</body></html>"""


def _onehop_accounts():
    gh = _account("GitHub", "https://github.com/JelyFishhhhhh", ("JelyFishhhhhh",))
    tw = _account("Twitter", "https://x.com/JelyF1shhhhhh", ("JelyF1shhhhhh",))
    im = _account("Imgur", "https://imgur.com/user/JelyF1shhhhhh", ("JelyF1shhhhhh",))
    return gh, tw, im


def test_outbound_links_skip_same_site_found_accounts_and_unrelated():
    gh, tw, im = _onehop_accounts()
    aliases = frozenset({"jelyfishhhhhh", "jelyf1shhhhhh"})

    profile = graph.parse_profile(GH_ONEHOP_HTML, gh.url, aliases)

    assert graph.outbound_links(gh, profile, [gh, tw, im]) == (PERSONAL_SITE,)


def test_shared_link_between_accounts_linking_same_personal_site():
    gh, tw, im = _onehop_accounts()
    profiles = {gh.id: Profile(links=(PERSONAL_SITE,)),
                im.id: Profile(links=("https://JelyF1shhhhhh.w1nter.cc",))}

    evidence = [e for e in graph.find_evidence([gh, tw, im], profiles) if e.kind == "shared_link"]

    assert [(e.source, e.target, e.weight) for e in evidence] == [
        (gh.id, im.id, graph.MATCH_WEIGHTS["shared_link"])]


def test_shared_link_needs_alias_in_url():
    gh, tw, im = _onehop_accounts()
    rel_me_only = "https://example.org/"
    profiles = {gh.id: Profile(links=(rel_me_only,)), im.id: Profile(links=(rel_me_only,))}

    assert not [e for e in graph.find_evidence([gh, tw, im], profiles) if e.kind == "shared_link"]


def test_via_site_through_monkeypatched_get(monkeypatch):
    gh, tw, im = _onehop_accounts()
    flaky = _account("Flaky", "https://flaky.io/JelyF1shhhhhh", ("JelyF1shhhhhh",), low=True)
    calls = []

    def fake_get(url, timeout, proxy, limit, deadline=None):
        calls.append((url, limit))
        return b'<a href="https://twitter.com/JelyF1shhhhhh">me</a>'

    monkeypatch.setattr(graph, "_get", fake_get)
    profiles = {gh.id: Profile(links=(PERSONAL_SITE,)), flaky.id: Profile(links=(PERSONAL_SITE,))}

    pages = graph.fetch_external_pages([gh, tw, im, flaky], profiles, timeout=5)
    via = {(e.source, e.target): e for e in graph.find_evidence([gh, tw, im, flaky], profiles, pages)
           if e.kind == "via_site"}

    assert calls == [(PERSONAL_SITE, graph.MAX_PAGE_BYTES)]  # Fetched once, via _get.
    assert via[(gh.id, tw.id)].weight == graph.MATCH_WEIGHTS["via_site"]
    assert "jelyf1shhhhhh.w1nter.cc" in via[(gh.id, tw.id)].detail
    # A low-confidence page doing the linking is down-weighted.
    assert via[(flaky.id, tw.id)].weight == graph.match_weight("via_site", low_confidence=True)
    expected = max(graph.PRIOR_CLAIMED, graph.pair_probability({"via_site": graph.MATCH_WEIGHTS["via_site"]}))
    assert graph.score_accounts([gh, tw], [via[(gh.id, tw.id)]])[gh.id] == round(expected, 3)


def test_one_hop_caps_are_honored(monkeypatch):
    calls = []
    monkeypatch.setattr(graph, "_get", lambda url, *a, **kw: calls.append(url) or None)
    monkeypatch.setattr(graph, "MAX_EXTERNAL_FETCHES", 7)
    accounts = [_account(f"S{i}", f"https://s{i}.io/bobalias", ("bobalias",)) for i in range(5)]
    profiles = {a.id: Profile(links=tuple(f"https://ext{i}-{j}.io/bobalias" for j in range(9)))
                for i, a in enumerate(accounts)}

    assert len(graph.outbound_links(accounts[0], profiles[accounts[0].id], accounts)) \
        == graph.MAX_OUTBOUND_PER_PAGE
    assert graph.fetch_external_pages(accounts, profiles, timeout=5) == {}
    assert len(calls) == len(set(calls)) == 7


def test_link_candidates_are_capped_and_http_only():
    hrefs = "".join(f'<a href="https://e{i}.io/bobalias">x</a>' for i in range(200))
    html = hrefs + '<a href="javascript:bobalias()">x</a><a href="ftp://f.io/bobalias">x</a>'

    links = graph.parse_profile(html, "https://site.io/bobalias", frozenset({"bobalias"})).links

    assert len(links) == graph.MAX_LINK_CANDIDATES
    assert all(link.startswith("https://") for link in links)


def test_via_site_reads_same_host_scripts_of_spa_shell(monkeypatch):
    gh, tw, _ = _onehop_accounts()
    hm = _account("HackMD", "https://hackmd.io/@JelyFishhhhhh", ("JelyFishhhhhh",))
    shell = (b'<div id="root"></div><script src="https://cdn.example/lib.js"></script>'
             b'<script type="module" src="/assets/a.js"></script>'
             b'<script src="/assets/b.js"></script><script src="/assets/c.js"></script>')
    bodies = {PERSONAL_SITE: shell,
              PERSONAL_SITE + "assets/a.js": b'href:"https://hackmd.io/@JelyFishhhhhh"'}
    calls = []

    def fake_get(url, timeout, proxy, limit, deadline=None):
        calls.append(url)
        return bodies.get(url)

    monkeypatch.setattr(graph, "_get", fake_get)
    profiles = {gh.id: Profile(links=(PERSONAL_SITE,))}

    pages = graph.fetch_external_pages([gh, tw, hm], profiles, timeout=5)
    kinds = {(e.kind, e.source, e.target) for e in graph.find_evidence([gh, tw, hm], profiles, pages)}

    assert ("via_site", gh.id, hm.id) in kinds
    # Off-host scripts are never fetched; same-host scripts are capped.
    assert calls == [PERSONAL_SITE, PERSONAL_SITE + "assets/a.js"]
    assert graph.MAX_SCRIPTS_PER_SITE == 1


# --- Review fixes -----------------------------------------------------------

def test_allowed_url_rejects_parser_differentials(monkeypatch):
    monkeypatch.setattr(graph_fetch, "is_public_host", lambda host: host == "example.com")

    assert graph._allowed_url("https://example.com/x", None) is True
    for url in ("http://127.0.0.1:80\\@example.com/x", "http://example.com\\@127.0.0.1/",
                "http://exa mple.com/", "http://example.com/\x00", "http://ex\tample.com/"):
        assert graph._allowed_url(url, None) is False, url


def test_allowed_url_proxy_rejects_non_canonical_ipv4_and_localhost():
    proxy = "socks5://127.0.0.1:9050"
    for url in ("http://127.1/", "http://0x7f.1/", "http://2130706433/", "http://0177.0.0.1/",
                "http://localhost./", "http://a.localhost/", "http://[::1]/"):
        assert graph._allowed_url(url, proxy) is False, url
    for url in ("https://8.8.8.8/", "https://cafe.de/", "https://1password.com/"):
        assert graph._allowed_url(url, proxy) is True, url


def test_backslash_url_never_reaches_internal_server_via_one_hop(monkeypatch):
    def body(handler):
        handler.send_response(200)
        handler.end_headers()
        handler.wfile.write(b"secret")

    server, hits = _serve(body)
    # Only DNS is faked: example.com is "public"; 127.0.0.1 keeps the real check.
    monkeypatch.setattr(graph_fetch, "is_public_host", lambda host: host == "example.com")
    hostile = f"http://127.0.0.1:{server.server_port}\\@example.com/bobalias"
    gh = _account("GitHub", "https://github.com/bobalias", ("bobalias",))

    pages = graph.fetch_external_pages([gh], {gh.id: Profile(links=(hostile,))}, timeout=2)

    assert graph._external_targets([gh], {gh.id: Profile(links=(hostile,))}) == [hostile]
    assert pages == {}
    assert hits == []
    server.shutdown()


def test_malformed_urls_do_not_abort_fetch_profiles(monkeypatch):
    page = (b'<meta property="og:image" content="http://[x"><a rel="me" href="http://[::1">a</a>'
            b'<a href="//[x">b</a><a href="https://a.b]/x">c</a><script src="http://[y"></script>'
            b'<a rel="me" href="https://ok.example/">ok</a>')
    monkeypatch.setattr(graph, "_get", lambda *a, **kw: page)
    acct = _account("Site", "https://site.io/bobalias", ("bobalias",))

    [profile] = graph.fetch_profiles([acct], timeout=1).values()

    assert profile.image_url is None
    assert profile.links == ("https://ok.example/",)
    assert graph._same_host_scripts(page.decode(), "https://site.io/") == []


def test_fetch_profile_swallows_unexpected_errors(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("hostile")

    monkeypatch.setattr(graph, "_get", boom)
    acct = _account("Site", "https://site.io/x")

    assert graph.fetch_profiles([acct], timeout=1) == {acct.id: Profile()}
    assert graph.fetch_external_pages([acct], {acct.id: Profile(links=("https://e.io/",))}, 1) == {}


def test_via_site_collapses_to_one_item_per_pair():
    gh, tw, im = _onehop_accounts()
    sites = tuple(f"https://site{i}.example/" for i in range(5))
    pages = {url: "twitter.com/jelyf1shhhhhh" for url in sites}
    profiles = {gh.id: Profile(links=sites)}

    via = [e for e in graph.find_evidence([gh, tw, im], profiles, pages) if e.kind == "via_site"]

    assert [(e.source, e.target, e.weight) for e in via] == \
        [(gh.id, tw.id, graph.MATCH_WEIGHTS["via_site"])]


def test_via_site_skipped_when_direct_link_exists():
    gh, tw, im = _onehop_accounts()
    profiles = {gh.id: Profile(text="x.com/jelyf1shhhhhh", links=(PERSONAL_SITE,))}
    pages = {PERSONAL_SITE: "twitter.com/jelyf1shhhhhh"}

    kinds = [e.kind for e in graph.find_evidence([gh, tw, im], profiles, pages)
             if {e.source, e.target} == {gh.id, tw.id}]

    assert kinds == ["link"]


def test_shared_link_is_one_item_per_pair():
    gh, tw, im = _onehop_accounts()
    links = ("https://jelyf1shhhhhh.w1nter.cc/", "https://blog.example/jelyf1shhhhhh")
    profiles = {gh.id: Profile(links=links), im.id: Profile(links=links)}

    shared = [e for e in graph.find_evidence([gh, tw, im], profiles) if e.kind == "shared_link"]

    assert len(shared) == 1


def test_has_alias_matches_whole_label_or_segment_only():
    aliases = frozenset({"john", "bob1"})

    for url in ("https://john.example.com/", "https://e.io/@John", "https://e.io/u/john/",
                "https://e.io/%40john"):
        assert graph._has_alias(url, aliases), url
    for url in ("https://johnson.com/", "https://e.io/?r=bob1", "https://e.io/johnny",
                "https://e.io/#bob1", "https://e.io/x-john"):
        assert not graph._has_alias(url, aliases), url


def test_shared_link_requires_whole_token_alias():
    gh, tw, im = _onehop_accounts()
    substring = ("https://myjelyf1shhhhhhfans.example/",)
    profiles = {gh.id: Profile(links=substring), im.id: Profile(links=substring)}

    assert not [e for e in graph.find_evidence([gh, tw, im], profiles) if e.kind == "shared_link"]


def test_external_text_truncates_shell_and_script_separately(monkeypatch):
    shell = '<script src="/a.js"></script>' + "x" * (graph.MAX_TEXT_CHARS + 10)
    bodies = {"https://s.example/": shell.encode(),
              "https://s.example/a.js": b"twitter.com/jelyf1shhhhhh"}
    monkeypatch.setattr(graph, "_get", lambda url, *a, **kw: bodies.get(url))

    text = graph._fetch_external("https://s.example/", 5, None)

    assert "twitter.com/jelyf1shhhhhh" in text


def test_evidence_detail_caps_long_urls():
    gh, tw, im = _onehop_accounts()
    long_url = "https://jelyf1shhhhhh.example/" + "a" * 500
    pages = {long_url: "twitter.com/jelyf1shhhhhh"}

    [via] = [e for e in graph.find_evidence([gh, tw, im], {gh.id: Profile(links=(long_url,))}, pages)
             if e.kind == "via_site"]

    assert len(via.detail) < 2 * graph.MAX_DETAIL_URL + 100


def test_get_deadline_covers_trickled_headers(monkeypatch):
    import time

    def body(handler):
        try:
            for byte in b"HTTP/1.1 200 OK\r\nX-Slow: " + b"a" * 30:
                handler.wfile.write(bytes([byte]))
                handler.wfile.flush()
                time.sleep(0.3)
        except OSError:
            pass

    server, _ = _serve(body)
    monkeypatch.setattr(graph_fetch, "is_public_host", lambda host: True)

    started = time.monotonic()
    assert graph._get(f"http://127.0.0.1:{server.server_port}/", 1, None, 1000) is None
    assert time.monotonic() - started < 1 * graph.DEADLINE_FACTOR + 1
    server.shutdown()


# --- Fellegi-Sunter calibration and scoring --------------------------------

def _calibration_module(monkeypatch):
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parent.parent / "devel" / "calibrate_graph_weights.py"
    spec = importlib.util.spec_from_file_location("calibrate_graph_weights", path)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve their module by name; monkeypatch removes it again afterwards.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _synthetic_patterns(rng, n, lam, m, u, missing=()):
    counts = {}
    for _ in range(n):
        probs = m if rng.random() < lam else u
        pattern = tuple(None if i in missing else int(rng.random() < p) for i, p in enumerate(probs))
        counts[pattern] = counts.get(pattern, 0) + 1
    return counts


def test_clopper_pearson_bounds_match_reference_values(monkeypatch):
    calib = _calibration_module(monkeypatch)

    # Zero events: exact bound 1 - 0.05^(1/n), the rule of three gives ~3/n.
    assert math.isclose(calib.cp_upper(0, 15696), 1 - 0.05 ** (1 / 15696), rel_tol=1e-9)
    assert abs(calib.cp_upper(0, 15696) - 3 / 15696) < 0.01 * 3 / 15696
    # Textbook one-sided 95% values for 1/10 and 9/10.
    assert math.isclose(calib.cp_upper(1, 10), 0.39416, abs_tol=1e-4)
    assert math.isclose(calib.cp_lower(9, 10), 0.60584, abs_tol=1e-4)
    # Independent reference: the binomial tail at the bound equals alpha.
    p = calib.cp_upper(3, 50)
    assert math.isclose(sum(math.comb(50, i) * p ** i * (1 - p) ** (50 - i) for i in range(4)),
                        0.05, abs_tol=1e-9)
    p = calib.cp_lower(7, 40)
    assert math.isclose(sum(math.comb(40, i) * p ** i * (1 - p) ** (40 - i) for i in range(7, 41)),
                        0.05, abs_tol=1e-9)
    assert calib.cp_lower(0, 100) == 0.0 and calib.cp_upper(5, 5) == 1.0


def test_em_recovers_known_parameters_on_synthetic_data(monkeypatch):
    import random

    calib = _calibration_module(monkeypatch)
    kinds = ("a", "b", "c", "d")
    true_m, true_u = (0.6, 0.4, 0.3, 0.5), (0.01, 0.02, 0.05, 0.01)
    rng = random.Random(1969)
    non_matches = _synthetic_patterns(rng, 200_000, 0.0, true_m, true_u)
    # Group "within" never observes kind "d" (like same_site); "alias" does.
    groups = {"within": _synthetic_patterns(rng, 20_000, 0.2, true_m, true_u, missing=(3,)),
              "alias": _synthetic_patterns(rng, 5_000, 0.05, true_m, true_u)}

    u = calib.estimate_u(non_matches, kinds)
    result = calib.run_em(groups, u, kinds)

    assert result.converged
    assert abs(result.lam["within"] - 0.2) < 0.02
    assert abs(result.lam["alias"] - 0.05) < 0.02
    for kind, expected in zip(kinds, true_m):
        assert abs(result.m[kind] - expected) < 0.06, kind
    for kind, expected in zip(kinds, true_u):
        assert expected <= u[kind] < expected * 1.15, kind  # Upper bounds, close to truth.
    weights = calib.conservative_weights(result, non_matches, kinds)
    for kind in kinds:
        assert weights[kind]["m_lo"] <= result.m[kind]
        assert 0 <= weights[kind]["w_bits"] <= math.log2(weights[kind]["m_lo"] / weights[kind]["u_hi"]) + 1e-9


def test_estimate_u_is_an_upper_bound_and_skips_missing(monkeypatch):
    calib = _calibration_module(monkeypatch)

    u = calib.estimate_u({(0, None): 15_694, (0, 1): 2}, ("never", "partly"))

    assert math.isclose(u["never"], calib.cp_upper(0, 15_696))  # ~3 / n, never 0.
    assert u["partly"] == calib.cp_upper(2, 2) == 1.0  # Only the 2 observed pairs count.


def test_social_account_urls_become_aliases_only_for_checked_sites(monkeypatch):
    calib = _calibration_module(monkeypatch)
    patterns = calib.site_url_patterns({
        "Twitter": {"url": "https://x.com/{}"},
        "Instagram": {"url": "https://www.instagram.com/{}/"},
        "Itch.io": {"url": "https://{}.itch.io/"},
        "Anything": {"url": "https://{}"},  # No literal host: never used.
    })
    user = {"login": "octo_cat", "twitter_username": "Octo_Cat"}
    social = [{"provider": "twitter", "url": "https://twitter.com/octo_alt"},
              {"provider": "instagram", "url": "https://instagram.com/octo.cat?hl=en"},
              {"provider": "generic", "url": "https://octoart.itch.io"},
              {"provider": "generic", "url": "https://example.com/octo_other"},
              {"provider": "facebook", "url": "https://www.facebook.com/profile.php?id=1"}]

    aliases = calib.social_aliases(user, social, patterns)

    # Same login in another case is not an alias; "octo.cat" fails USERNAME_RE;
    # example.com and facebook.com are not checked sites here.
    assert aliases == [("octo_alt", "Twitter"), ("octoart", "Itch.io")]
    assert calib.username_from_url("https://www.instagram.com/octo_cat2/", patterns) == (
        "Instagram", "octo_cat2")


def test_calibration_constants_block_round_trips(tmp_path, monkeypatch):
    calib = _calibration_module(monkeypatch)
    target = tmp_path / "g.py"
    target.write_text(f"x = 1\n{calib.BEGIN_MARK}\nold\n{calib.END_MARK}\ny = 2\n")
    m = {kind: 0.5 for kind in calib.KINDS}
    u = {kind: 0.01 for kind in calib.KINDS}

    calib.write_constants(calib.constants_block(m, u, 0.25, 0.9, "2026-01-01"), str(target))
    namespace = {node.targets[0].id: ast.literal_eval(node.value)
                 for node in ast.parse(target.read_text()).body if isinstance(node, ast.Assign)}

    assert namespace["FS_M"] == m and namespace["FS_U"] == u
    assert namespace["FS_LAMBDA"] == 0.25 and namespace["y"] == 2


def test_match_weights_are_floored_capped_log2_m_over_u_and_match_json():
    import pathlib

    for kind, weight in graph.MATCH_WEIGHTS.items():
        m, u = graph.FS_M[kind], graph.FS_U[kind]
        raw = math.log2(m / u) if m > 0 else 0.0
        assert weight == min(graph.WEIGHT_CAP_BITS, max(0.0, raw))
        assert 0 <= m < 1 and 0 < u <= 1
    report = json.loads((pathlib.Path(__file__).resolve().parent.parent
                         / "devel" / "graph_weights.json").read_text())
    for kind, values in report["weights"].items():
        assert math.isclose(values["m_lo"], graph.FS_M[kind], rel_tol=1e-5, abs_tol=1e-12)
        assert math.isclose(values["u_hi"], graph.FS_U[kind], rel_tol=1e-5)
    assert math.isclose(report["em"]["lambda_within_lower"], graph.FS_LAMBDA, rel_tol=1e-5)
    assert math.isclose(report["false_positive_rates"]["flagged"]["upper"],
                        graph.FLAGGED_FP_RATE, rel_tol=1e-5)


def test_weight_cap_and_floor(monkeypatch):
    monkeypatch.setattr(graph, "WEIGHT_CAP_BITS", 8.0)

    assert graph._bits(0.5, 1e-9) == 8.0
    assert graph._bits(0.01, 0.02) == 0.0  # Never negative from noise.
    assert graph._bits(0.0, 0.02) == 0.0
    assert graph._bits(0.4, 0.1) == 2.0
    assert all(0 <= w <= graph.WEIGHT_CAP_BITS for w in graph.MATCH_WEIGHTS.values())


def test_flagged_page_evidence_is_a_mixture(monkeypatch):
    monkeypatch.setitem(graph.MATCH_WEIGHTS, "name", 6.0)
    for f, expected in ((0.0, 6.0), (1.0, 0.0), (0.5, math.log2(0.5 * 64 + 0.5))):
        monkeypatch.setattr(graph, "FLAGGED_FP_RATE", f)
        assert math.isclose(graph.match_weight("name", low_confidence=True), expected)
    assert graph.match_weight("name") == 6.0


def test_name_clique_does_not_saturate_beyond_one_pair():
    accounts = [_account(f"S{i}", f"https://s{i}.io/x") for i in range(10)]
    weight = graph.MATCH_WEIGHTS["name"]
    clique = [graph.Evidence(a.id, b.id, "name", weight, "")
              for i, a in enumerate(accounts) for b in accounts[i + 1:]]
    linked = _account("L", "https://l.io/x")
    strong = [graph.Evidence(accounts[0].id, linked.id, "name", weight, ""),
              graph.Evidence(accounts[0].id, linked.id, "via_site", graph.MATCH_WEIGHTS["via_site"], "")]

    scores = graph.score_accounts(accounts + [linked], clique + strong)

    one_pair = round(max(graph.PRIOR_CLAIMED, graph.pair_probability({"name": weight})), 3)
    assert all(scores[a.id] == one_pair for a in accounts[1:])  # 9 pairs != 9x the evidence.
    if graph.MATCH_WEIGHTS["via_site"] > 0 and one_pair < graph.P_MAX:
        assert scores[linked.id] > one_pair  # Two kinds on one pair still rank higher.


def test_score_is_monotonic_in_positive_evidence():
    accounts = [_account(f"S{i}", f"https://s{i}.io/x") for i in range(4)]
    positive = [k for k, w in graph.MATCH_WEIGHTS.items() if w > 0]
    evidence, previous = [], graph.score_accounts(accounts[:1], [])[accounts[0].id]
    for i, kind in enumerate(positive):
        partner = accounts[1 + i % 3]
        evidence = evidence + [graph.Evidence(accounts[0].id, partner.id, kind,
                                              graph.match_weight(kind), "")]
        score = graph.score_accounts(accounts, evidence)[accounts[0].id]
        assert score >= previous, kind
        previous = score
    assert positive  # The calibration found at least one informative kind.


def test_prior_only_without_evidence_and_flagged_sites_lower():
    normal = _account("A", "https://a.io/x")
    flagged = _account("B", "https://b.io/x", low=True)

    scores = graph.score_accounts([normal, flagged], [])

    assert scores[normal.id] == round(graph.PRIOR_CLAIMED, 3)
    assert scores[flagged.id] == round(graph.PRIOR_LOW_CONFIDENCE, 3)
    assert graph.PRIOR_LOW_CONFIDENCE < graph.PRIOR_CLAIMED
    for kind in graph.FS_M:
        assert abs(graph.match_weight(kind, low_confidence=True)) <= abs(graph.MATCH_WEIGHTS[kind])


def test_probabilities_are_clipped_and_one_kind_counts_once_per_pair():
    a, b = _account("A", "https://a.io/x"), _account("B", "https://b.io/x")
    huge = [graph.Evidence(a.id, b.id, "link", 1000.0, ""), graph.Evidence(b.id, a.id, "link", 1.0, "")]
    tiny = [graph.Evidence(a.id, b.id, "name", -1000.0, "")]

    assert graph.score_accounts([a, b], huge)[a.id] == graph.P_MAX
    assert graph.pair_probability({"name": -1000.0}) == graph.P_MIN
    assert graph.score_accounts([a, b], tiny)[a.id] == round(graph.PRIOR_CLAIMED, 3)
    [edge] = graph._evidence_edges(huge)
    assert edge["weight"] == graph.P_MAX and len(edge["evidence"]) == 2
    one = [graph.Evidence(a.id, b.id, "via_site", 1.0, "")]
    assert graph.score_accounts([a, b], one * 3) == graph.score_accounts([a, b], one)


def test_edge_weight_is_pairwise_fellegi_sunter_posterior():
    a, b = _account("A", "https://a.io/x"), _account("B", "https://b.io/x")
    evidence = [graph.Evidence(a.id, b.id, "name", graph.match_weight("name"), "")]

    [edge] = graph._evidence_edges(evidence)

    odds = graph.FS_LAMBDA / (1 - graph.FS_LAMBDA) * 2 ** graph.MATCH_WEIGHTS["name"]
    assert edge["weight"] == round(min(graph.P_MAX, max(graph.P_MIN, odds / (1 + odds))), 3)


def test_zero_weight_evidence_is_not_shown(monkeypatch):
    monkeypatch.setitem(graph.MATCH_WEIGHTS, "same_site", 0.0)
    a = _account("Imgur", "https://imgur.com/user/a", ("a",))
    b = _account("Imgur", "https://imgur.com/user/b", ("b",))

    result = graph.build_graph([a, b], {})

    assert [e.kind for e in graph.find_evidence([a, b], {})] == ["same_site"]  # Still observed.
    assert [e for e in result["edges"] if e["kind"] == "evidence"] == []
    assert {n["score"] for n in result["nodes"] if n["type"] == "account"} == {round(graph.PRIOR_CLAIMED, 3)}


def test_known_matches_pair_github_with_linked_profile_and_mask_link(monkeypatch):
    calib = _calibration_module(monkeypatch)
    github = _account("GitHub", "https://github.com/octo", ("octo",))
    linkedin = _account("LinkedIn", "https://linkedin.com/in/octo-cat", ("octo-cat",))
    other = _account("Twitter", "https://x.com/octo-cat", ("octo-cat",))
    pairs = calib._known_pairs([github, linkedin, other], "octo", {"octo-cat": "LinkedIn"})
    # Only the profile the login linked counts, not every account of the alias.
    assert pairs == [(github, linkedin)]
    assert calib._known_pairs([linkedin], "octo", {"octo-cat": "LinkedIn"}) == []

    link_only = (1,) + (0,) * (len(calib.KINDS) - 1)
    masked = calib._without({link_only: 3}, "link")
    assert masked == {(None,) + (0,) * (len(calib.KINDS) - 1): 3}
    weights = {k: {"w_bits": 8.0} for k in calib.KINDS}
    assert calib._score(next(iter(masked)), weights) == 0
