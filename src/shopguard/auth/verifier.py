"""Verifying permission tickets. Plugs into the MCP SDK as its token verifier."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import jwt
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from mcp.server.auth.provider import AccessToken

from shopguard.auth.principal import ALL_SCOPES, GUEST_PREFIX, ORDERS_READ_OWN
from shopguard.auth.revocation import RevocationList

logger = logging.getLogger(__name__)

_REQUIRED_CLAIMS = ["exp", "iat", "nbf", "iss", "aud", "sub", "jti"]


class TicketVerifier:
    """Checks a bearer token is a valid, unrevoked ticket from our issuer. Never raises."""

    def __init__(
        self,
        jwks: Mapping[str, Any],
        *,
        issuer: str,
        audience: str,
        revocations: RevocationList | None = None,
        leeway_seconds: int = 5,
        max_lifetime_seconds: int = 3600,
    ) -> None:
        self._issuer = issuer
        self._audience = audience
        self._revocations = revocations
        self._leeway = leeway_seconds
        self._max_lifetime = max_lifetime_seconds
        self._keys: dict[str, RSAPublicKey] = {}
        for jwk in jwks.get("keys", []):
            if not isinstance(jwk, dict) or jwk.get("kty") != "RSA" or jwk.get("alg", "RS256") != "RS256":
                continue
            kid = jwk.get("kid")
            if not isinstance(kid, str) or not kid:
                continue
            key = jwt.algorithms.RSAAlgorithm.from_jwk(jwk)
            if isinstance(key, RSAPublicKey):
                self._keys[kid] = key

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            return self._verify(token)
        except Exception as exc:  # fail closed, whatever went wrong
            logger.debug("ticket rejected: unexpected %s", type(exc).__name__)
            return None

    def _verify(self, token: str) -> AccessToken | None:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError:
            _reject("malformed")
            return None
        kid = header.get("kid")
        if not isinstance(kid, str):
            _reject("missing_kid")
            return None
        key = self._keys.get(kid)
        if key is None:
            _reject("unknown_kid")
            return None
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                key,
                algorithms=["RS256"],
                audience=self._audience,
                issuer=self._issuer,
                leeway=self._leeway,
                options={"require": _REQUIRED_CLAIMS},
            )
        except jwt.PyJWTError as exc:
            _reject(type(exc).__name__)
            return None

        try:
            lifetime = int(claims["exp"]) - int(claims["iat"])
        except (TypeError, ValueError):
            _reject("bad_lifetime")
            return None
        if lifetime > self._max_lifetime:
            _reject("lifetime_too_long")
            return None

        subject = claims["sub"]
        ticket_id = claims["jti"]
        store = claims.get("store")
        scope = claims.get("scope")
        if not isinstance(subject, str) or not subject:
            _reject("bad_sub")
            return None
        if not isinstance(ticket_id, str) or not ticket_id:
            _reject("bad_jti")
            return None
        if not isinstance(store, str) or not store:
            _reject("bad_store")
            return None
        if not isinstance(scope, str):
            _reject("bad_scope")
            return None
        scopes = set(scope.split())
        if not scopes or not scopes <= ALL_SCOPES:
            _reject("unknown_scope")
            return None
        if subject.startswith(GUEST_PREFIX) and ORDERS_READ_OWN in scopes:
            _reject("guest_orders_scope")
            return None
        if self._revocations is not None and self._revocations.is_revoked(ticket_id):
            _reject("revoked")
            return None
        return AccessToken(
            token=token,
            client_id=str(claims.get("azp", "shopguard")),
            scopes=sorted(scopes),
            expires_at=int(claims["exp"]),
            resource=self._audience,
            subject=subject,
            claims=claims,
        )


def _reject(reason: str) -> None:
    logger.debug("ticket rejected: %s", reason)
