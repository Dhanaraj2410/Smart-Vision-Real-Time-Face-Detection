import base64
import hashlib
import hmac
import secrets
import time

from aiortc import RTCConfiguration, RTCIceServer
from django.conf import settings
from django.core.exceptions import ImproperlyConfigured


def new_ice_configuration():
    servers = []
    browser_servers = []

    if settings.WEBRTC_STUN_SERVER:
        stun_urls = _urls(settings.WEBRTC_STUN_SERVER)
        servers.append(RTCIceServer(urls=stun_urls))
        browser_servers.append({"urls": stun_urls})

    if settings.WEBRTC_TURN_SERVER:
        if not settings.WEBRTC_TURN_SECRET:
            raise ImproperlyConfigured(
                "WEBRTC_TURN_SECRET is required when a TURN server is configured."
            )
        turn_urls = _urls(settings.WEBRTC_TURN_SERVER)
        username = (
            f"{int(time.time()) + settings.WEBRTC_TURN_TTL}:"
            f"{secrets.token_urlsafe(8)}"
        )
        digest = hmac.new(
            settings.WEBRTC_TURN_SECRET.encode(),
            username.encode(),
            hashlib.sha1,
        ).digest()
        credential = base64.b64encode(digest).decode()
        server = {
            "urls": turn_urls,
            "username": username,
            "credential": credential,
        }
        servers.append(RTCIceServer(**server))
        browser_servers.append(server)

    return RTCConfiguration(iceServers=servers), browser_servers


def _urls(value):
    urls = [url.strip() for url in value.split(",") if url.strip()]
    return urls[0] if len(urls) == 1 else urls
