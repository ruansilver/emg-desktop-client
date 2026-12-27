"""Authenticated HTTP client for the EMG Data Management Platform.

The client keeps the refresh token in the operating system keyring and handles
expired access tokens in one place.  It is deliberately synchronous so upload
workers can use it without introducing an event loop into the acquisition GUI.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

import httpx


class CredentialStore(Protocol):
    def get_password(self, service: str, username: str) -> str | None: ...

    def set_password(self, service: str, username: str, password: str) -> None: ...

    def delete_password(self, service: str, username: str) -> None: ...


class ApiError(RuntimeError):
    """An RFC 7807 or HTTP error returned by the platform."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str | None = None,
        trace_id: str | None = None,
        retry_after: float | None = None,
        payload: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.trace_id = trace_id
        self.retry_after = retry_after
        self.payload = payload


@dataclass(frozen=True, slots=True)
class AuthTokens:
    access_token: str
    refresh_token: str
    token_type: str = "Bearer"
    expires_in: int = 0

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> AuthTokens:
        access = str(payload.get("access_token") or payload.get("accessToken") or "")
        refresh = str(payload.get("refresh_token") or payload.get("refreshToken") or "")
        if not access or not refresh:
            raise ValueError("auth response must include access_token and refresh_token")
        return cls(
            access_token=access,
            refresh_token=refresh,
            token_type=str(payload.get("token_type") or payload.get("tokenType") or "Bearer"),
            expires_in=int(payload.get("expires_in") or payload.get("expiresIn") or 0),
        )


@dataclass(frozen=True, slots=True)
class UserProfile:
    id: int | None = None
    username: str = ""
    role: str = "USER"
    email: str | None = None
    real_name: str | None = None
    group_id: int | None = None
    last_login_at: str | None = None

    @property
    def display_name(self) -> str:
        return (self.real_name or "").strip() or self.username.strip() or "研究员"

    @classmethod
    def placeholder(cls) -> UserProfile:
        return cls()


class KeyringCredentialStore:
    def __init__(self, module: Any) -> None:
        self._module = module
        self._fallback: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        try:
            value = self._module.get_password(service, username)
        except Exception:
            value = None
        return value if value is not None else self._fallback.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self._fallback[(service, username)] = password
        try:
            self._module.set_password(service, username, password)
        except Exception:
            return

    def delete_password(self, service: str, username: str) -> None:
        self._fallback.pop((service, username), None)
        try:
            self._module.delete_password(service, username)
        except Exception:  # keyring backends vary in their missing-entry error
            return


def _default_credentials() -> CredentialStore:
    import keyring

    return KeyringCredentialStore(keyring)


class AuthClient:
    """Lazy platform API client with single-flight refresh and device identity headers.

    Local collection must not depend on usable proxy/TLS configuration. Construct
    HTTP resources only for a cloud operation and preserve HTTPX's environment
    policy; invalid configuration never silently switches to direct networking.
    """

    def __init__(
        self,
        base_url: str,
        *,
        device_label: str = "emg-desktop-client",
        credentials: CredentialStore | None = None,
        credential_service: str | None = None,
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        normalized = base_url.rstrip("/")
        self.base_url = normalized if normalized.endswith("/api/v1") else f"{normalized}/api/v1"
        self.device_label = device_label.strip() or "emg-desktop-client"
        # Keep the original device name in the keyring, even if HTTP cannot carry it.
        self._header_label = (
            self.device_label if self.device_label.isascii() and self.device_label.isprintable()
            else "emg-desktop-client"
        )
        self.credentials = credentials or _default_credentials()
        # Pre-upgrade entries have no platform identity. Never replay them to a new server.
        platform_id = hashlib.sha256(self.base_url.encode()).hexdigest()
        self.credential_service = credential_service or f"emg-desktop-client:{platform_id}"
        self._http = http_client
        self._transport = transport
        self._http_lock = threading.Lock()
        self._closed = False
        self._tokens: AuthTokens | None = None
        self._token_version = 0
        self._refresh_lock = threading.Condition(threading.RLock())
        self._refreshing = False
        self._session_version = 0
        self._profile: UserProfile | None = None
        self._listeners: set[Callable[[], None]] = set()
        self._credential_lock = threading.Lock()

    @property
    def profile(self) -> UserProfile | None:
        with self._refresh_lock:
            return self._profile

    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        with self._refresh_lock:
            self._listeners.add(callback)

        def unsubscribe() -> None:
            with self._refresh_lock:
                self._listeners.discard(callback)

        return unsubscribe

    def _notify(self) -> None:
        # Subscribers only enqueue UI notifications; never perform I/O here.
        for callback in tuple(self._listeners):
            callback()

    def _clear_session(self) -> None:
        self._tokens = None
        self._profile = None
        self._token_version += 1
        self._session_version += 1
        self._refresh_lock.notify_all()
        self._notify()

    def _save_session(self) -> None:
        # Serialize keyring writes without holding the state lock used by the GUI.
        with self._credential_lock:
            tokens = self.tokens
            if tokens:
                self._persist(tokens)
            else:
                self.credentials.delete_password(self.credential_service, self.device_label)

    def _require_session(self, version: int) -> None:
        if self._session_version != version:
            raise ApiError(0, "账号状态已变更，请重试", code="SESSION_CHANGED")

    def _get_http(self) -> httpx.Client:
        with self._http_lock:
            if self._closed:
                raise ApiError(0, "平台网络客户端已关闭", code="CLIENT_CLOSED")
            if self._http is None:
                try:
                    self._http = httpx.Client(
                        transport=self._transport, timeout=30.0,
                        limits=httpx.Limits(max_connections=20, max_keepalive_connections=20),
                    )
                except (ValueError, ImportError, OSError):
                    # Exception text may contain proxy credentials. Show an actionable
                    # configuration error without exposing URLs or bypassing the proxy.
                    raise ApiError(
                        0, "平台网络客户端初始化失败：请检查代理地址格式、代理依赖或证书设置。"
                           "本地采集仍可使用。",
                        code="NETWORK_CONFIGURATION_INVALID",
                    ) from None
            return self._http

    @property
    def session_version(self) -> int:
        """Identity generation, unchanged by access-token refresh."""
        with self._refresh_lock:
            return self._session_version

    def require_session(self, version: int) -> None:
        with self._refresh_lock:
            self._require_session(version)

    @property
    def tokens(self) -> AuthTokens | None:
        with self._refresh_lock:
            return self._tokens

    @property
    def access_token(self) -> str | None:
        tokens = self.tokens
        return tokens.access_token if tokens else None

    def _persist(self, tokens: AuthTokens) -> None:
        encoded = json.dumps(
            {"access_token": tokens.access_token, "refresh_token": tokens.refresh_token,
             "token_type": tokens.token_type, "expires_in": tokens.expires_in},
            separators=(",", ":"),
        )
        self.credentials.set_password(self.credential_service, self.device_label, encoded)

    def _load(self) -> AuthTokens | None:
        value = self.credentials.get_password(self.credential_service, self.device_label)
        if not value:
            return None
        payload = json.loads(value)
        if not isinstance(payload, dict):
            raise ValueError("Saved credentials must be an object")
        return AuthTokens.from_payload(payload)

    def login(self, username: str, password: str) -> AuthTokens:
        with self._refresh_lock:
            self._session_version += 1
            self._token_version += 1
            version = self._session_version
        response = self._get_http().request(
            "POST", self._url("/auth/login"), json={"username": username, "password": password},
            headers={"X-Device-Label": self._header_label},
        )
        payload = self._decode(response)
        tokens = AuthTokens.from_payload(payload)
        with self._refresh_lock:
            self._require_session(version)
            self._session_version += 1
            self._tokens = tokens
            self._profile = UserProfile.placeholder()
            self._token_version += 1
            self._refresh_lock.notify_all()
            self._notify()
        self._save_session()
        return tokens

    def load_saved_session(self) -> AuthTokens | None:
        with self._refresh_lock:
            if self._session_version:
                return self._tokens
            observed_version = self._token_version
        invalid = False
        try:
            tokens = self._load()
        except (ValueError, TypeError):
            tokens, invalid = None, True
        with self._refresh_lock:
            # A slow keyring read must not replace a newer login or logout.
            if self._token_version != observed_version:
                return self._tokens
            self._tokens = tokens
            if tokens:
                self._token_version += 1
                self._session_version += 1
                self._profile = UserProfile.placeholder()
                self._notify()
        if invalid:
            self._save_session()
        return tokens

    def logout(self) -> None:
        with self._refresh_lock:
            tokens = self._tokens
            self._clear_session()
        self._save_session()
        if tokens:
            try:
                self._get_http().request(
                    "POST", self._url("/auth/logout"),
                    json={"refresh_token": tokens.refresh_token},
                    headers={"Authorization": f"Bearer {tokens.access_token}",
                             "X-Device-Label": self._header_label},
                )
            except (ApiError, httpx.HTTPError):
                pass

    def me(self) -> UserProfile:
        with self._refresh_lock:
            version = self._session_version
        try:
            payload = self._decode(self.request("GET", "/auth/me"))
        except ApiError as exc:
            with self._refresh_lock:
                if self._session_version == version and exc.status_code in (401, 403):
                    self._clear_session()
            if exc.status_code in (401, 403):
                self._save_session()
            raise
        profile = UserProfile(**{key: payload[key] for key in UserProfile.__dataclass_fields__
                                 if key in payload})
        with self._refresh_lock:
            self._require_session(version)
            self._profile = profile
            self._notify()
        return profile

    def change_password(self, old_password: str, new_password: str) -> None:
        # Build the body for EACH attempt: refresh rotation changes currentRefreshToken.
        def body() -> dict:
            tokens = self.tokens
            return {"oldPassword": old_password, "newPassword": new_password,
                    "currentRefreshToken": tokens.refresh_token if tokens else None}

        self.request("POST", "/users/me/password", json_factory=body,
                     business_401_codes={"INVALID_CREDENTIALS"})

    def list_devices(self) -> list[dict[str, Any]]:
        payload = self.request("GET", "/users/me/devices").json()
        return payload if isinstance(payload, list) else list(payload.get("items", []))

    def revoke_device(self, token_id: int | str) -> None:
        self.request("DELETE", f"/users/me/devices/{token_id}")

    def close(self) -> None:
        with self._http_lock:
            if self._closed:
                return
            self._closed = True
            if self._http is not None:
                self._http.close()
            elif self._transport is not None:
                self._transport.close()

    def refresh(self, *, observed_version: int | None = None,
                session_version: int | None = None,
                before_send: Callable[[], None] | None = None) -> AuthTokens:
        with self._refresh_lock:
            version = self._session_version if session_version is None else session_version
            observed = self._token_version if observed_version is None else observed_version
        while True:
            with self._refresh_lock:
                self._require_session(version)
                if self._token_version != observed and self._tokens:
                    return self._tokens
                if not self._refreshing:
                    current = self._tokens
                    if current is None:
                        raise ApiError(401, "No saved refresh token", code="TOKEN_MISSING")
                    self._refreshing = True
                    break
                self._refresh_lock.wait(timeout=0.1)
            # A follower can cancel independently of a frozen/in-flight leader.
            # The gate must never be waited on while holding the auth state lock.
            if before_send:
                before_send()
        try:
            if before_send:
                before_send()
            self.require_session(version)
            response = self._get_http().request(
                "POST", self._url("/auth/refresh"),
                json={"refresh_token": current.refresh_token},
                headers={"X-Device-Label": self._header_label},
            )
            payload = self._decode(response)
            tokens = AuthTokens.from_payload(payload)
            with self._refresh_lock:
                self._require_session(version)
                self._tokens = tokens
                self._token_version += 1
            self._save_session()
            return tokens
        except ApiError as exc:
            with self._refresh_lock:
                if self._session_version == version and exc.status_code in (401, 403):
                    self._clear_session()
            if exc.status_code in (401, 403):
                self._save_session()
            raise
        finally:
            with self._refresh_lock:
                self._refreshing = False
                self._refresh_lock.notify_all()

    def request(
        self, method: str, path: str, *, retry_auth: bool = True,
        business_401_codes: set[str] | None = None,
        json_factory: Callable[[], dict] | None = None,
        session_version: int | None = None,
        before_send: Callable[[], None] | None = None, **kwargs: Any,
    ) -> httpx.Response:
        with self._refresh_lock:
            version = self._session_version if session_version is None else session_version
            self._require_session(version)

        def send() -> tuple[httpx.Response, int]:
            if before_send:
                before_send()
            with self._refresh_lock:
                self._require_session(version)
                observed = self._token_version
                payload = dict(kwargs)
                headers = dict(payload.pop("headers", {}) or {})
                headers["X-Device-Label"] = self._header_label
                tokens = self._tokens
                if tokens:
                    scheme = ("Bearer" if tokens.token_type.lower() == "bearer"
                              else tokens.token_type)
                    headers.setdefault("Authorization", f"{scheme} {tokens.access_token}")
                if json_factory:
                    payload["json"] = json_factory()
            # Snapshot identity and body together; never hold the state lock during HTTP.
            response = self._get_http().request(method, self._url(path), headers=headers, **payload)
            with self._refresh_lock:
                self._require_session(version)
            return response, observed

        response, observed = send()
        business_error = (response.status_code == 401 and business_401_codes
                          and self._error(response).code in business_401_codes)
        if response.status_code == 401 and retry_auth and not business_error:
            self.refresh(
                observed_version=observed, session_version=version, before_send=before_send,
            )
            response, _ = send()
        if response.status_code >= 400:
            raise self._error(response)
        return response

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    @staticmethod
    def _decode(response: httpx.Response) -> dict[str, Any]:
        if response.status_code >= 400:
            raise AuthClient._error(response)
        try:
            payload = response.json()
        except ValueError as exc:
            raise ApiError(response.status_code, "Platform returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ApiError(response.status_code, "Platform returned a non-object JSON response")
        return payload

    @staticmethod
    def _error(response: httpx.Response) -> ApiError:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        payload = payload if isinstance(payload, dict) else {}
        retry_after = response.headers.get("Retry-After")
        try:
            retry_seconds = float(retry_after) if retry_after is not None else None
        except ValueError:
            try:
                retry_seconds = (
                    parsedate_to_datetime(retry_after) - datetime.now(UTC)
                ).total_seconds()
            except (TypeError, ValueError, OverflowError):
                retry_seconds = None
        if retry_seconds is not None:
            retry_seconds = max(0.0, retry_seconds) if math.isfinite(retry_seconds) else None
        message = str(
            payload.get("detail")
            or payload.get("message")
            or response.text
            or response.reason_phrase
        )
        return ApiError(
            response.status_code, message, code=payload.get("code"),
            trace_id=payload.get("traceId") or payload.get("trace_id"),
            retry_after=retry_seconds, payload=payload,
        )


PlatformAuthClient = AuthClient

__all__ = [
    "ApiError", "AuthClient", "AuthTokens", "CredentialStore", "KeyringCredentialStore",
    "PlatformAuthClient", "UserProfile",
]
