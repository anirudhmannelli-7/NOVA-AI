"""Supabase Authentication service using GoTrue REST API (zero heavy SDK needed).

Reads SUPABASE_URL and SUPABASE_ANON_KEY strictly from environment variables.
Never exposes API keys or logs plain-text passwords or tokens.
"""

from __future__ import annotations

from typing import Any, Optional
from urllib.parse import urlencode

import httpx

from config import settings


class AuthServiceError(Exception):
    """Structured error raised when Supabase authentication fails."""

    def __init__(self, message: str, status_code: int = 400, code: str = "auth_error") -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def sanitize_user(raw_user: dict[str, Any]) -> dict[str, Any]:
    """Extract only safe, display-ready fields from a Supabase user object."""
    metadata = raw_user.get("user_metadata") or {}
    app_meta = raw_user.get("app_metadata") or {}
    email = str(raw_user.get("email") or "").strip()
    full_name = (
        metadata.get("full_name")
        or metadata.get("name")
        or (email.split("@")[0].replace(".", " ").replace("_", " ").title() if email else "NOVA User")
    )
    avatar_url = metadata.get("avatar_url") or metadata.get("picture") or ""
    provider = app_meta.get("provider") or "email"
    return {
        "id": str(raw_user.get("id") or ""),
        "email": email,
        "full_name": str(full_name).strip()[:120],
        "avatar_url": str(avatar_url).strip() if str(avatar_url).startswith("https://") else "",
        "provider": str(provider),
        "email_verified": bool(raw_user.get("email_confirmed_at") or raw_user.get("confirmed_at")),
        "created_at": str(raw_user.get("created_at") or ""),
    }


def _extract_error_message(response: httpx.Response, fallback: str) -> str:
    try:
        data = response.json()
    except Exception:
        return fallback
    for key in ("msg", "message", "error_description", "error"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:240]
    return fallback


class SupabaseAuthService:
    """Thin async wrapper over Supabase Auth (/auth/v1/*) REST endpoints."""

    @property
    def configured(self) -> bool:
        return bool(settings.SUPABASE_URL and settings.SUPABASE_ANON_KEY)

    @property
    def auth_enforced(self) -> bool:
        mode = settings.AUTH_REQUIRED
        if mode in ("false", "0", "no", "off"):
            return False
        if mode in ("true", "1", "yes", "on"):
            return True
        return self.configured

    def public_config(self) -> dict[str, Any]:
        """Safe frontend configuration — NEVER includes any API keys."""
        return {
            "configured": self.configured,
            "auth_required": self.auth_enforced,
            "google_oauth_enabled": bool(self.configured and settings.AUTH_GOOGLE_ENABLED),
            "password_min_length": 8,
        }

    def _require_configured(self) -> None:
        if not self.configured:
            raise AuthServiceError(
                "Authentication is not configured yet. Add SUPABASE_URL and SUPABASE_ANON_KEY to your environment variables.",
                status_code=503,
                code="supabase_not_configured",
            )

    def _headers(self, access_token: Optional[str] = None) -> dict[str, str]:
        headers = {
            "apikey": settings.SUPABASE_ANON_KEY,
            "Content-Type": "application/json",
        }
        if access_token:
            headers["Authorization"] = f"Bearer {access_token}"
        return headers

    def _url(self, path: str) -> str:
        return f"{settings.SUPABASE_URL}/auth/v1{path}"

    def build_google_oauth_url(self, redirect_to: str) -> str:
        self._require_configured()
        params = urlencode(
            {
                "provider": "google",
                "redirect_to": redirect_to,
            }
        )
        return f"{self._url('/authorize')}?{params}"

    async def signup(
        self,
        full_name: str,
        email: str,
        password: str,
        redirect_to: Optional[str] = None,
    ) -> dict[str, Any]:
        self._require_configured()
        payload: dict[str, Any] = {
            "email": email,
            "password": password,
            "data": {"full_name": full_name},
        }
        params = {"redirect_to": redirect_to} if redirect_to else None
        try:
            async with httpx.AsyncClient(timeout=settings.SUPABASE_TIMEOUT_SECONDS) as client:
                response = await client.post(
                    self._url("/signup"),
                    headers=self._headers(),
                    params=params,
                    json=payload,
                )
        except httpx.TimeoutException as exc:
            raise AuthServiceError(
                "Authentication server timed out. Please try again.",
                status_code=504,
                code="auth_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise AuthServiceError(
                f"Unable to reach authentication service: {exc}",
                status_code=502,
                code="auth_network_error",
            ) from exc

        if response.status_code >= 400:
            msg = _extract_error_message(response, "Unable to create account.")
            lower = msg.lower()
            if "already registered" in lower or "already exists" in lower:
                raise AuthServiceError("An account with this email already exists. Try signing in instead.", 409, "email_exists")
            if "rate limit" in lower:
                raise AuthServiceError("Too many requests. Please wait a moment and try again.", 429, "rate_limited")
            raise AuthServiceError(msg, status_code=400, code="signup_failed")

        data = response.json()
        raw_user = data.get("user") if isinstance(data.get("user"), dict) else data
        access_token = data.get("access_token")
        refresh_token = data.get("refresh_token")

        return {
            "user": sanitize_user(raw_user) if raw_user else None,
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_in": data.get("expires_in", 3600),
            "requires_email_confirmation": not bool(access_token),
        }

    async def login(self, email: str, password: str) -> dict[str, Any]:
        self._require_configured()
        try:
            async with httpx.AsyncClient(timeout=settings.SUPABASE_TIMEOUT_SECONDS) as client:
                response = await client.post(
                    self._url("/token"),
                    headers=self._headers(),
                    params={"grant_type": "password"},
                    json={"email": email, "password": password},
                )
        except httpx.TimeoutException as exc:
            raise AuthServiceError(
                "Authentication server timed out. Please try again.",
                status_code=504,
                code="auth_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            raise AuthServiceError(
                f"Unable to reach authentication service: {exc}",
                status_code=502,
                code="auth_network_error",
            ) from exc

        if response.status_code >= 400:
            msg = _extract_error_message(response, "Invalid email or password.")
            lower = msg.lower()
            if "email not confirmed" in lower:
                raise AuthServiceError(
                    "Please verify your email address before signing in. Check your inbox for the confirmation link.",
                    status_code=403,
                    code="email_not_confirmed",
                )
            if "invalid login credentials" in lower or response.status_code in (400, 401):
                raise AuthServiceError("Invalid email or password.", status_code=401, code="invalid_credentials")
            raise AuthServiceError(msg, status_code=401, code="login_failed")

        data = response.json()
        raw_user = data.get("user") or {}
        access_token = data.get("access_token")
        if not access_token:
            raise AuthServiceError("Authentication failed to return a session token.", 502, "missing_token")

        return {
            "user": sanitize_user(raw_user),
            "access_token": access_token,
            "refresh_token": data.get("refresh_token"),
            "expires_in": data.get("expires_in", 3600),
        }

    async def get_user(self, access_token: str) -> dict[str, Any]:
        self._require_configured()
        try:
            async with httpx.AsyncClient(timeout=settings.SUPABASE_TIMEOUT_SECONDS) as client:
                response = await client.get(
                    self._url("/user"),
                    headers=self._headers(access_token=access_token),
                )
        except httpx.HTTPError as exc:
            raise AuthServiceError(
                "Unable to verify session right now.",
                status_code=502,
                code="auth_network_error",
            ) from exc

        if response.status_code in (401, 403):
            raise AuthServiceError("Session expired or invalid.", status_code=401, code="invalid_session")
        if response.status_code >= 400:
            raise AuthServiceError("Could not validate session.", status_code=401, code="invalid_session")

        return sanitize_user(response.json())

    async def refresh_session(self, refresh_token: str) -> dict[str, Any]:
        self._require_configured()
        try:
            async with httpx.AsyncClient(timeout=settings.SUPABASE_TIMEOUT_SECONDS) as client:
                response = await client.post(
                    self._url("/token"),
                    headers=self._headers(),
                    params={"grant_type": "refresh_token"},
                    json={"refresh_token": refresh_token},
                )
        except httpx.HTTPError as exc:
            raise AuthServiceError("Unable to refresh session.", status_code=502, code="auth_network_error") from exc

        if response.status_code >= 400:
            raise AuthServiceError("Session expired. Please sign in again.", status_code=401, code="refresh_failed")

        data = response.json()
        access_token = data.get("access_token")
        if not access_token:
            raise AuthServiceError("Session refresh failed.", status_code=401, code="refresh_failed")

        return {
            "user": sanitize_user(data.get("user") or {}),
            "access_token": access_token,
            "refresh_token": data.get("refresh_token") or refresh_token,
            "expires_in": data.get("expires_in", 3600),
        }

    async def logout(self, access_token: Optional[str]) -> None:
        if not self.configured or not access_token:
            return
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                await client.post(
                    self._url("/logout"),
                    headers=self._headers(access_token=access_token),
                )
        except httpx.HTTPError:
            # Always let client clear cookies even if remote logout fails
            return

    async def send_password_reset(self, email: str, redirect_to: str) -> None:
        self._require_configured()
        try:
            async with httpx.AsyncClient(timeout=settings.SUPABASE_TIMEOUT_SECONDS) as client:
                response = await client.post(
                    self._url("/recover"),
                    headers=self._headers(),
                    params={"redirect_to": redirect_to},
                    json={"email": email},
                )
        except httpx.TimeoutException as exc:
            raise AuthServiceError("Request timed out. Please try again.", 504, "auth_timeout") from exc
        except httpx.HTTPError as exc:
            raise AuthServiceError("Unable to send reset email right now.", 502, "auth_network_error") from exc

        if response.status_code == 429:
            raise AuthServiceError("Too many reset requests. Please wait a minute before trying again.", 429, "rate_limited")
        if response.status_code >= 500:
            raise AuthServiceError("Email recovery service is temporarily unavailable.", 502, "recover_failed")
        # For 2xx or user-not-found style 4xx, return silently so we don't leak registered emails.

    async def update_password(self, access_token: str, new_password: str) -> dict[str, Any]:
        self._require_configured()
        try:
            async with httpx.AsyncClient(timeout=settings.SUPABASE_TIMEOUT_SECONDS) as client:
                response = await client.put(
                    self._url("/user"),
                    headers=self._headers(access_token=access_token),
                    json={"password": new_password},
                )
        except httpx.TimeoutException as exc:
            raise AuthServiceError("Request timed out. Please try again.", 504, "auth_timeout") from exc
        except httpx.HTTPError as exc:
            raise AuthServiceError("Unable to update password right now.", 502, "auth_network_error") from exc

        if response.status_code in (401, 403):
            raise AuthServiceError("Reset link is invalid or has expired. Request a new link.", 401, "invalid_recovery_token")
        if response.status_code >= 400:
            msg = _extract_error_message(response, "Could not update password.")
            raise AuthServiceError(msg, status_code=400, code="password_update_failed")

        return sanitize_user(response.json())


auth_service = SupabaseAuthService()
