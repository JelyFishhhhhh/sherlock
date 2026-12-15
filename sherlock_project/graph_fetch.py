"""Sherlock Alias Graph Fetching

SSRF-safe HTTP GET for the alias graph. Every URL fetched here comes from
attacker-controlled pages (hrefs, og:image, script src, redirects), so each hop
is checked, bodies are size-capped and each call has one wall-clock deadline.
"""
from __future__ import annotations

import ipaddress
import logging
import re
import socket
import threading
import time
from urllib.parse import urljoin, urlsplit

import requests
from urllib3.util import parse_url

LOGGER = logging.getLogger(__name__)
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64; rv:129.0) Gecko/20100101 Firefox/129.0"
MAX_PAGE_BYTES = 2_000_000
MAX_IMAGE_BYTES = 5_000_000
READ_CHUNK_BYTES = 64 * 1024
MAX_REDIRECTS = 3
DEADLINE_FACTOR = 2         # Wall-clock limit per _get call = timeout * this.

# Backslashes, whitespace and control characters are parsed differently by
# urllib.parse and by requests/urllib3 (e.g. "http://127.0.0.1\\@example.com").
UNSAFE_URL_CHARS = re.compile(r"[\\\s\x00-\x1f\x7f]")
# A label of an IPv4 literal in any notation inet_aton accepts (127.1, 0x7f.1, 2130706433).
NUMERIC_LABEL = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)$")


def is_public_host(host: str) -> bool:
    """True only if every address the host resolves to is globally routable.

    Loopback / private / link-local / metadata addresses are refused (SSRF).
    """
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError, ValueError):
        return False
    # ponytail: checked before connect, not pinned; DNS rebinding between the
    # check and the connect is still possible. Pin via a custom adapter if needed.
    return bool(infos) and all(ipaddress.ip_address(info[4][0].split("%")[0]).is_global
                               for info in infos)


def _client_host(url: str) -> str | None:
    """The host requests/urllib3 will actually connect to, lowercased."""
    try:
        prepared = requests.Request("GET", url).prepare().url
        host = parse_url(prepared).host
    except (requests.RequestException, ValueError, UnicodeError, TypeError):
        return None
    return host.lower().strip("[]") if host else None


def _proxy_host_allowed(host: str) -> bool:
    """With a proxy, names are resolved by the proxy: only literals can be checked."""
    bare = host.rstrip(".")
    if bare == "localhost" or bare.endswith(".localhost"):
        return False
    try:
        return ipaddress.ip_address(host).is_global
    except ValueError:
        pass
    # Non-canonical IPv4 forms would be resolved by the proxy to any address.
    return not all(NUMERIC_LABEL.match(label) for label in bare.split("."))


def _allowed_url(url: str, proxy: str | None) -> bool:
    if UNSAFE_URL_CHARS.search(url):
        return False
    try:
        parts = urlsplit(url)
        split_host = parts.hostname
    except ValueError:
        return False
    if parts.scheme not in ("http", "https") or not split_host:
        return False
    client_host = _client_host(url)
    if client_host is None or client_host != split_host.lower():
        return False  # Parser differential: refuse rather than guess.
    # With a proxy, resolving locally would leak DNS (e.g. Tor).
    return _proxy_host_allowed(client_host) if proxy else is_public_host(client_host)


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
    # Wrap the existing handle and detach() so it is never closed twice. Not
    # os.dup(): on Windows sockets are SOCKET handles, not CRT fds, and dup fails.
    try:
        sock = socket.socket(fileno=response.raw.fileno())
    except (OSError, ValueError, AttributeError):
        sock = None  # Already closed or no socket.
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # Peer already gone.
        finally:
            sock.detach()
    response.close()


def _request(url: str, timeout: float, proxies: dict | None,
             remaining: float) -> requests.Response | None:
    """requests.get that gives up after `remaining` seconds, headers included.

    The read timeout is per recv(), so a server trickling header bytes would
    never trip it, and the socket is not reachable before requests returns.
    The request runs in a daemon thread; on expiry it is abandoned and its
    response closed as soon as it arrives.
    """
    lock = threading.Lock()
    state: dict = {"abandoned": False}
    done = threading.Event()

    def run() -> None:
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout,
                                    proxies=proxies, stream=True, allow_redirects=False)
        except Exception:  # Any failure in the worker thread means "no response".
            LOGGER.debug("request failed", exc_info=True)
            response = None
        with lock:
            if state["abandoned"] and response is not None:
                response.close()
            else:
                state["response"] = response
        done.set()

    threading.Thread(target=run, daemon=True).start()
    if done.wait(remaining):
        return state.get("response")
    with lock:
        state["abandoned"] = True
        response = state.pop("response", None)
    if response is not None:
        response.close()
    return None


def _get(url: str, timeout: int, proxy: str | None, limit: int,
         deadline: float | None = None) -> bytes | None:
    """GET with SSRF checks on every redirect hop, a size cap and one wall-clock deadline.

    `deadline` is an absolute time.monotonic() value; by default timeout * DEADLINE_FACTOR
    from now. It covers every hop, headers and body.
    """
    end = deadline if deadline is not None else time.monotonic() + timeout * DEADLINE_FACTOR
    proxies = {"http": proxy, "https": proxy} if proxy else None
    for _ in range(MAX_REDIRECTS + 1):
        remaining = end - time.monotonic()
        if remaining <= 0 or not _allowed_url(url, proxy):
            return None
        response = _request(url, min(timeout, remaining), proxies, remaining)
        if response is None:
            return None
        expired = threading.Event()
        timer = threading.Timer(max(end - time.monotonic(), 0), _abort, args=(response, expired))
        timer.start()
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
            timer.cancel()
            response.close()
    return None
