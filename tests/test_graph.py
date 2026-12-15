"""Offline tests for the alias graph (no network)."""
import json

from sherlock_project import graph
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
    # Different domain in data.json than in the page: no false match.
    assert graph.page_mentions(text, twitter) is None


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


def test_score_noisy_or_and_low_confidence_down_weighting():
    strong = _account("A", "https://a.io/x")
    linked = _account("B", "https://b.io/x")
    flaky = _account("C", "https://c.io/x", low=True)
    lonely = _account("D", "https://d.io/x")
    evidence = [graph.Evidence(strong.id, linked.id, "link", graph.WEIGHT_LINK, "")]

    scores = graph.score_accounts([strong, linked, flaky, lonely], evidence)

    expected = round(1 - (1 - graph.BASE_CLAIMED) * (1 - graph.WEIGHT_LINK), 3)
    assert scores[strong.id] == scores[linked.id] == expected
    assert scores[lonely.id] == graph.BASE_CLAIMED
    assert scores[flaky.id] == graph.BASE_LOW_CONFIDENCE
    assert all(0 <= s <= 1 for s in scores.values())


def test_low_confidence_page_link_is_down_weighted():
    flaky = _account("Flaky", "https://flaky.io/x", ("x",), low=True)
    real = _account("Real", "https://real.io/x", ("x",))
    profiles = {flaky.id: Profile(text="see real.io/x")}

    [link] = [e for e in graph.find_evidence([flaky, real], profiles) if e.kind == "link"]

    assert link.weight == graph.WEIGHT_LINK * graph.LOW_CONFIDENCE_FACTOR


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
        hits = []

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
    monkeypatch.setattr(graph, "is_public_host", lambda host: host == "localhost")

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
    monkeypatch.setattr(graph, "is_public_host", lambda host: True)

    started = time.monotonic()
    assert graph._get(f"http://127.0.0.1:{server.server_port}/", 1, None, 1000) is None
    assert time.monotonic() - started < 4  # timeout 1s * DEADLINE_FACTOR, not 6s of trickle
    server.shutdown()
