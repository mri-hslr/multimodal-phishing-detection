import ipaddress
import socket
import time
from urllib.parse import urlparse

_cache = {}  # host -> (is_public, time checked)


def _resolve_public(host):
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError):
        return False
    if not infos:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified):
            return False
    return True


def _host_is_public(host):
    now = time.time()
    hit = _cache.get(host)
    if hit and now - hit[1] < 300:  # remember for 5 minutes
        return hit[0]
    ok = _resolve_public(host)
    _cache[host] = (ok, now)
    return ok


def is_public_url(url):
    """True only for http(s) URLs whose host resolves to public internet addresses."""
    try:
        p = urlparse(url)
        host = p.hostname
    except ValueError:
        return False
    if p.scheme not in ("http", "https") or not host:
        return False
    return _host_is_public(host)