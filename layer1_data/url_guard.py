"""
URL safety checks for server-side fetching (SSRF protection).

The /ingest/url endpoint fetches arbitrary user-supplied URLs from the server.
Without checks, that lets a caller reach localhost services, the cloud metadata
endpoint (169.254.169.254) or other internal hosts. Every hop of a redirect
chain is validated, not only the first URL.
"""
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx

from config import ALLOW_PRIVATE_URLS

MAX_REDIRECTS = 5
MAX_BYTES = 10 * 1024 * 1024


class UnsafeURLError(ValueError):
    pass


def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


def validate_url(url: str) -> str:
    """Raise UnsafeURLError unless ``url`` is http(s) and resolves only to public IPs."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsafeURLError("Only http and https URLs are allowed")
    if not parsed.hostname:
        raise UnsafeURLError("URL has no host")
    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs with embedded credentials are not allowed")
    if ALLOW_PRIVATE_URLS:
        return url

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise UnsafeURLError(f"Could not resolve host {parsed.hostname}") from e
    for info in infos:
        if not _is_public_ip(info[4][0]):
            raise UnsafeURLError("URL resolves to a private or reserved address")
    return url


async def safe_fetch(url: str, timeout: float = 30.0) -> httpx.Response:
    """GET a URL, validating the target and every redirect hop, with a size cap."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"}
    async with httpx.AsyncClient(follow_redirects=False, timeout=timeout) as client:
        for _ in range(MAX_REDIRECTS + 1):
            validate_url(url)
            async with client.stream("GET", url, headers=headers) as resp:
                if resp.is_redirect:
                    url = urljoin(url, resp.headers.get("location", ""))
                    continue
                resp.raise_for_status()
                body = bytearray()
                async for chunk in resp.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > MAX_BYTES:
                        raise UnsafeURLError("Response is larger than 10 MB")
                return httpx.Response(resp.status_code, headers=resp.headers,
                                      content=bytes(body), request=resp.request)
    raise UnsafeURLError("Too many redirects")
