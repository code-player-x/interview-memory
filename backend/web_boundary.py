"""HTTP protections shared by API routes, static pages and optional articles."""
import base64
import binascii
import hashlib
import hmac
import json
import os
import secrets
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from PIL import Image, UnidentifiedImageError
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import PlainTextResponse

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMPORT_BYTES = 16 * 1024 * 1024
MOBILE_APP_ORIGINS = ("http://localhost", "https://localhost", "capacitor://localhost")
_PUBLIC_MOBILE_ROUTES = {
    ("GET", "/api/mobile/ping"),
    ("POST", "/api/mobile/login"),
}
_TOKEN_VERSION = "im1"
_IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".gif": "GIF", ".webp": "WEBP", ".bmp": "BMP"}


def auth_is_configured() -> bool:
    """Return True when both APP_AUTH_USER and APP_AUTH_PASSWORD are configured."""
    return bool(os.getenv("APP_AUTH_USER", "") and os.getenv("APP_AUTH_PASSWORD", ""))


def verify_app_credentials(username: str, password: str) -> bool:
    """Constant-time credential verification against APP_AUTH_USER / APP_AUTH_PASSWORD."""
    expected_user = os.getenv("APP_AUTH_USER", "")
    expected_password = os.getenv("APP_AUTH_PASSWORD", "")
    if not expected_user or not expected_password:
        return False
    if not isinstance(username, str) or not isinstance(password, str):
        return False
    user_ok = secrets.compare_digest(username.encode("utf-8"), expected_user.encode("utf-8"))
    pass_ok = secrets.compare_digest(password.encode("utf-8"), expected_password.encode("utf-8"))
    return user_ok and pass_ok


def _mobile_token_key(
    user: Optional[str] = None,
    password: Optional[str] = None,
    secret: Optional[str] = None,
) -> bytes:
    u = os.getenv("APP_AUTH_USER", "") if user is None else user
    p = os.getenv("APP_AUTH_PASSWORD", "") if password is None else password
    s = os.getenv("MOBILE_TOKEN_SECRET", "") if secret is None else secret
    return hashlib.sha256(f"{s}:{u}:{p}".encode("utf-8")).digest()


def issue_mobile_token(username: str, ttl_seconds: int = 30 * 24 * 3600) -> tuple[str, str]:
    """Issue a stateless HMAC-SHA256 mobile Bearer token and its UTC ISO expiry."""
    now_ts = int(time.time())
    exp_ts = now_ts + int(ttl_seconds)
    payload = {
        "u": username,
        "iat": now_ts,
        "exp": exp_ts,
        "n": secrets.token_hex(8),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload_bytes).rstrip(b"=").decode("ascii")
    signing_input = f"{_TOKEN_VERSION}.{payload_b64}".encode("ascii")
    sig_hex = hmac.new(_mobile_token_key(), signing_input, hashlib.sha256).hexdigest()
    expires_at_iso = datetime.fromtimestamp(exp_ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    return f"{_TOKEN_VERSION}.{payload_b64}.{sig_hex}", expires_at_iso


def verify_mobile_token(
    token: str,
    *,
    user: Optional[str] = None,
    password: Optional[str] = None,
    secret: Optional[str] = None,
) -> bool:
    """Verify format, HMAC-SHA256 signature, user match and expiry of a mobile token."""
    expected_user = os.getenv("APP_AUTH_USER", "") if user is None else user
    expected_password = os.getenv("APP_AUTH_PASSWORD", "") if password is None else password
    if not expected_user or not expected_password:
        return False
    if not isinstance(token, str) or not token:
        return False
    parts = token.split(".")
    if len(parts) != 3:
        return False
    version, payload_b64, sig_hex = parts
    if version != _TOKEN_VERSION or not payload_b64 or len(sig_hex) != 64:
        return False
    try:
        signing_input = f"{version}.{payload_b64}".encode("ascii")
        sig_bytes = sig_hex.encode("ascii")
    except UnicodeEncodeError:
        return False
    expected_sig = hmac.new(
        _mobile_token_key(user=expected_user, password=expected_password, secret=secret),
        signing_input,
        hashlib.sha256,
    ).hexdigest().encode("ascii")
    if not secrets.compare_digest(sig_bytes, expected_sig):
        return False
    try:
        padded = payload_b64 + ("=" * ((-len(payload_b64)) % 4))
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except (ValueError, binascii.Error, UnicodeDecodeError, TypeError):
        return False
    if not isinstance(payload, dict):
        return False
    token_user = payload.get("u")
    exp = payload.get("exp")
    if not isinstance(token_user, str) or isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return False
    if not secrets.compare_digest(token_user.encode("utf-8"), expected_user.encode("utf-8")):
        return False
    return exp > time.time()


def validate_image(content, filename):
    expected = _IMAGE_FORMATS.get(Path(filename or "").suffix.lower())
    if not expected:
        raise HTTPException(415, "请选择 PNG、JPEG、GIF、WebP 或 BMP 图片")
    try:
        with Image.open(BytesIO(content), formats=[expected]) as image:
            if image.width * image.height > 24_000_000:
                raise HTTPException(413, "图片像素过多")
            image.verify()
        with Image.open(BytesIO(content), formats=[expected]) as image:
            image.load()
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(415, "图片内容无效或与扩展名不符") from exc
    return Image.MIME[expected]


class WebBoundary:
    def __init__(self, app, origins):
        self.app = app
        self.origins = set(origins)
        user = os.getenv("APP_AUTH_USER", "")
        password = os.getenv("APP_AUTH_PASSWORD", "")
        if bool(user) != bool(password):
            raise ValueError("APP_AUTH_USER 和 APP_AUTH_PASSWORD 必须同时配置")
        self.user = user
        self.password = password
        self.token_secret = os.getenv("MOBILE_TOKEN_SECRET", "")
        self.credentials = (user + ":" + password).encode() if password else None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        path = scope["path"]
        method = scope["method"]
        normalized_path = path.rstrip("/") or "/"
        is_public_mobile = (method, normalized_path) in _PUBLIC_MOBILE_ROUTES
        if self.credentials and method != "OPTIONS" and not is_public_mobile:
            scheme, _, value = headers.get("authorization", "").partition(" ")
            scheme_lower = scheme.lower()
            value = value.strip()
            authorized = False
            if scheme_lower == "basic":
                try:
                    supplied = base64.b64decode(value, validate=True)
                except (ValueError, binascii.Error):
                    supplied = b""
                authorized = secrets.compare_digest(supplied, self.credentials)
            elif scheme_lower == "bearer":
                authorized = verify_mobile_token(
                    value,
                    user=self.user,
                    password=self.password,
                    secret=self.token_secret,
                )
            if not authorized:
                challenge = (
                    'Bearer realm="Interview Memory", error="invalid_token"'
                    if scheme_lower == "bearer"
                    else 'Basic realm="Interview Memory", charset="UTF-8"'
                )
                return await PlainTextResponse("需要登录", 401, headers={"WWW-Authenticate": challenge})(scope, receive, send)
        origin = headers.get("origin")
        own_origin = scope["scheme"] + "://" + headers.get("host", "")
        if method not in {"GET", "HEAD", "OPTIONS"}:
            if (origin and origin != own_origin and origin not in self.origins) or (
                not origin and headers.get("sec-fetch-site") == "cross-site"
            ):
                return await PlainTextResponse("不允许此来源的写请求", 403)(scope, receive, send)
        # Bound the multipart body before Starlette spools the upload to disk.
        if path.rstrip("/") == "/api/images/upload" and method == "POST":
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > MAX_IMAGE_BYTES + 65536:
                    return await PlainTextResponse("上传内容过大", 413)(scope, receive, send)
                body.extend(chunk)
                if not message.get("more_body"):
                    break
            original_receive = receive
            async def receive_body():
                nonlocal body
                if body is None:
                    return await original_receive()
                data, body = bytes(body), None
                return {"type": "http.request", "body": data, "more_body": False}
            receive = receive_body

        async def send_headers(message):
            if message["type"] == "http.response.start":
                response = MutableHeaders(scope=message)
                response["X-Content-Type-Options"] = "nosniff"
                if path.startswith(("/articles/", "/data/images/")):
                    response["Content-Security-Policy"] = "sandbox allow-same-origin; script-src 'none'; object-src 'none'; form-action 'none'"
            await send(message)
        await self.app(scope, receive, send_headers)
