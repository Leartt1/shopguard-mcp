"""Issuing permission tickets: short-lived RS256 JWTs that carry who the caller is and what they may do."""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey

from shopguard.auth.principal import ALL_SCOPES, CATALOG_READ, GUEST_PREFIX, ORDERS_READ_OWN


@dataclass(frozen=True)
class IssuedTicket:
    token: str
    ticket_id: str
    expires_at: int


def new_guest_subject() -> str:
    """A random subject for an anonymous visitor. Starts with GUEST_PREFIX."""
    return GUEST_PREFIX + secrets.token_hex(8)


class TicketIssuer:
    """Signs tickets with a private key and publishes the matching public key as a JWKS."""

    def __init__(
        self,
        private_key: RSAPrivateKey,
        *,
        issuer: str,
        audience: str,
        key_id: str,
        ttl_seconds: int = 600,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._key = private_key
        self._issuer = issuer
        self._audience = audience
        self._key_id = key_id
        self._ttl = ttl_seconds
        self._clock = clock

    @classmethod
    def generate(
        cls,
        *,
        issuer: str,
        audience: str,
        key_id: str = "demo-1",
        ttl_seconds: int = 600,
        clock: Callable[[], float] = time.time,
    ) -> TicketIssuer:
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        return cls(key, issuer=issuer, audience=audience, key_id=key_id, ttl_seconds=ttl_seconds, clock=clock)

    @classmethod
    def from_pem(
        cls,
        pem: bytes,
        *,
        issuer: str,
        audience: str,
        key_id: str = "demo-1",
        ttl_seconds: int = 600,
        clock: Callable[[], float] = time.time,
    ) -> TicketIssuer:
        key = serialization.load_pem_private_key(pem, password=None)
        if not isinstance(key, RSAPrivateKey):
            raise ValueError("the signing key must be an RSA private key")
        return cls(key, issuer=issuer, audience=audience, key_id=key_id, ttl_seconds=ttl_seconds, clock=clock)

    def private_pem(self) -> bytes:
        """The private key as unencrypted PKCS8 PEM, so a demo can persist it."""
        return self._key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )

    def issue(self, *, subject: str, store: str, scopes: Iterable[str]) -> IssuedTicket:
        scope_set = set(scopes)
        if not subject:
            raise ValueError("subject must not be empty")
        if not store:
            raise ValueError("store must not be empty")
        if not scope_set:
            raise ValueError("at least one scope is required")
        unknown = scope_set - ALL_SCOPES
        if unknown:
            raise ValueError(f"unknown scope: {sorted(unknown)[0]}")
        if subject.startswith(GUEST_PREFIX) and ORDERS_READ_OWN in scope_set:
            raise ValueError("guests cannot hold the orders:read:own scope")
        iat = int(self._clock())
        exp = iat + self._ttl
        ticket_id = secrets.token_urlsafe(16)
        claims: dict[str, Any] = {
            "iss": self._issuer,
            "aud": self._audience,
            "sub": subject,
            "store": store,
            "scope": " ".join(sorted(scope_set)),
            "iat": iat,
            "nbf": iat,
            "exp": exp,
            "jti": ticket_id,
        }
        token = jwt.encode(claims, self._key, algorithm="RS256", headers={"kid": self._key_id})
        return IssuedTicket(token=token, ticket_id=ticket_id, expires_at=exp)

    def issue_guest(self, *, store: str) -> IssuedTicket:
        return self.issue(subject=new_guest_subject(), store=store, scopes=[CATALOG_READ])

    def jwks(self) -> dict[str, Any]:
        """The public key set. Contains public parts only."""
        public = self._key.public_key()
        jwk: dict[str, Any] = jwt.algorithms.RSAAlgorithm.to_jwk(public, as_dict=True)
        jwk.update({"kid": self._key_id, "use": "sig", "alg": "RS256"})
        return {"keys": [jwk]}
