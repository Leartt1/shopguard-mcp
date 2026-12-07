from __future__ import annotations

import base64
import json
import logging
from collections.abc import Callable
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from shopguard.auth.principal import CATALOG_READ, GUEST_PREFIX, ORDERS_READ_OWN
from shopguard.auth.revocation import RevocationList
from shopguard.auth.tickets import TicketIssuer
from shopguard.auth.verifier import TicketVerifier

ISSUER = "https://issuer.test"
AUDIENCE = "shopguard"
NOW = 1_800_000_000

pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def issuer() -> TicketIssuer:
    return TicketIssuer.generate(issuer=ISSUER, audience=AUDIENCE, clock=lambda: NOW)


@pytest.fixture
def revocations() -> RevocationList:
    return RevocationList(clock=lambda: NOW)


@pytest.fixture
def verifier(issuer: TicketIssuer, revocations: RevocationList) -> TicketVerifier:
    return TicketVerifier(issuer.jwks(), issuer=ISSUER, audience=AUDIENCE, revocations=revocations)


@pytest.fixture
def valid_claims() -> dict[str, Any]:
    return {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "cust_1",
        "store": "demo",
        "scope": f"{CATALOG_READ} {ORDERS_READ_OWN}",
        "iat": NOW,
        "nbf": NOW,
        "exp": NOW + 600,
        "jti": "jti-1",
    }


@pytest.fixture
def sign(issuer: TicketIssuer) -> Callable[..., str]:
    key = serialization.load_pem_private_key(issuer.private_pem(), password=None)
    assert isinstance(key, rsa.RSAPrivateKey)

    def _sign(claims: dict[str, Any], kid: str | None = "demo-1") -> str:
        headers = {"kid": kid} if kid else None
        return jwt.encode(claims, key, algorithm="RS256", headers=headers)

    return _sign


@pytest.fixture(autouse=True)
def _freeze_time(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    monkeypatch.setattr(time, "time", lambda: NOW)
    # PyJWT reads datetime.now(), so patch it through its module too.
    import datetime as dt

    class _Frozen(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> _Frozen:  # type: ignore[override]
            return cls.fromtimestamp(NOW, tz)

    monkeypatch.setattr(jwt.api_jwt, "datetime", _Frozen)


def _b64(data: dict[str, Any]) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()


async def test_valid_customer_ticket(issuer: TicketIssuer, verifier: TicketVerifier) -> None:
    ticket = issuer.issue(subject="cust_1", store="demo", scopes=[CATALOG_READ, ORDERS_READ_OWN])
    access = await verifier.verify_token(ticket.token)
    assert access is not None
    assert access.token == ticket.token
    assert access.subject == "cust_1"
    assert access.scopes == [CATALOG_READ, ORDERS_READ_OWN]
    assert access.expires_at == ticket.expires_at
    assert access.resource == AUDIENCE
    assert access.client_id == "shopguard"
    assert access.claims is not None
    assert access.claims["store"] == "demo"
    assert access.claims["jti"] == ticket.ticket_id


async def test_valid_guest_ticket(issuer: TicketIssuer, verifier: TicketVerifier) -> None:
    ticket = issuer.issue_guest(store="demo")
    access = await verifier.verify_token(ticket.token)
    assert access is not None
    assert access.subject is not None
    assert access.subject.startswith(GUEST_PREFIX)
    assert access.scopes == [CATALOG_READ]


async def test_expired_ticket(verifier: TicketVerifier) -> None:
    past = TicketIssuer.generate(issuer=ISSUER, audience=AUDIENCE, clock=lambda: NOW - 10_000)
    verifier = TicketVerifier(past.jwks(), issuer=ISSUER, audience=AUDIENCE)
    ticket = past.issue_guest(store="demo")
    assert await verifier.verify_token(ticket.token) is None


async def test_expired_within_leeway_is_accepted(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims.update(iat=NOW - 600, nbf=NOW - 600, exp=NOW - 3)
    assert await verifier.verify_token(sign(valid_claims)) is not None
    valid_claims["exp"] = NOW - 60
    assert await verifier.verify_token(sign(valid_claims)) is None


async def test_not_yet_valid(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims.update(nbf=NOW + 300)
    assert await verifier.verify_token(sign(valid_claims)) is None


async def test_wrong_audience(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims["aud"] = "other-service"
    assert await verifier.verify_token(sign(valid_claims)) is None


async def test_wrong_issuer(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims["iss"] = "https://evil.test"
    assert await verifier.verify_token(sign(valid_claims)) is None


async def test_tampered_payload(issuer: TicketIssuer, verifier: TicketVerifier) -> None:
    ticket = issuer.issue(subject="cust_1", store="demo", scopes=[CATALOG_READ])
    header, payload, signature = ticket.token.split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    claims["sub"] = "cust_2"
    forged = ".".join([header, _b64(claims), signature])
    assert await verifier.verify_token(forged) is None


async def test_other_key_with_same_kid(verifier: TicketVerifier, valid_claims: dict[str, Any]) -> None:
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token = jwt.encode(valid_claims, other, algorithm="RS256", headers={"kid": "demo-1"})
    assert await verifier.verify_token(token) is None


async def test_unknown_and_missing_kid(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    assert await verifier.verify_token(sign(valid_claims, kid="nope")) is None
    assert await verifier.verify_token(sign(valid_claims, kid=None)) is None


async def test_alg_none(verifier: TicketVerifier, valid_claims: dict[str, Any]) -> None:
    token = f"{_b64({'alg': 'none', 'typ': 'JWT', 'kid': 'demo-1'})}.{_b64(valid_claims)}."
    assert await verifier.verify_token(token) is None


async def test_hs256_with_public_key_as_secret(
    issuer: TicketIssuer,
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    private = serialization.load_pem_private_key(issuer.private_pem(), password=None)
    assert isinstance(private, rsa.RSAPrivateKey)
    public_pem = private.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    # PyJWT refuses to sign HS256 with a PEM key, so build the token by hand.
    import hashlib
    import hmac

    signing_input = f"{_b64({'alg': 'HS256', 'typ': 'JWT', 'kid': 'demo-1'})}.{_b64(valid_claims)}"
    mac = hmac.new(public_pem, signing_input.encode(), hashlib.sha256).digest()
    token = f"{signing_input}.{base64.urlsafe_b64encode(mac).rstrip(b'=').decode()}"
    assert await verifier.verify_token(token) is None


@pytest.mark.parametrize("missing", ["jti", "store", "sub", "exp", "iat", "nbf", "scope"])
async def test_missing_claims(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
    missing: str,
) -> None:
    del valid_claims[missing]
    assert await verifier.verify_token(sign(valid_claims)) is None


async def test_empty_store(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims["store"] = ""
    assert await verifier.verify_token(sign(valid_claims)) is None
    valid_claims["store"] = 7
    assert await verifier.verify_token(sign(valid_claims)) is None


async def test_unknown_scope_rejects_whole_token(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims["scope"] = f"{CATALOG_READ} orders:write"
    assert await verifier.verify_token(sign(valid_claims)) is None


async def test_scope_must_be_a_string(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims["scope"] = [CATALOG_READ]
    assert await verifier.verify_token(sign(valid_claims)) is None


async def test_guest_with_orders_scope_crafted_by_hand(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims["sub"] = GUEST_PREFIX + "deadbeef"
    assert await verifier.verify_token(sign(valid_claims)) is None


async def test_revoked_ticket(
    issuer: TicketIssuer,
    verifier: TicketVerifier,
    revocations: RevocationList,
) -> None:
    ticket = issuer.issue_guest(store="demo")
    assert await verifier.verify_token(ticket.token) is not None
    revocations.revoke(ticket.ticket_id, ticket.expires_at)
    assert await verifier.verify_token(ticket.token) is None


@pytest.mark.parametrize("garbage", ["", "x", "a.b.c", "....", "Bearer abc", "\x00\xff", "e30.e30.e30"])
async def test_garbage(verifier: TicketVerifier, garbage: str) -> None:
    assert await verifier.verify_token(garbage) is None


async def test_non_rsa_and_unsupported_keys_are_skipped(issuer: TicketIssuer) -> None:
    good = issuer.jwks()["keys"][0]
    jwks = {"keys": [{"kty": "oct", "kid": "x", "k": "AAAA"}, {**good, "kid": "hs", "alg": "HS256"}, good]}
    verifier = TicketVerifier(jwks, issuer=ISSUER, audience=AUDIENCE)
    ticket = issuer.issue_guest(store="demo")
    assert await verifier.verify_token(ticket.token) is not None


async def test_rejection_logs_reason_but_not_token(
    issuer: TicketIssuer,
    verifier: TicketVerifier,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ticket = issuer.issue_guest(store="demo")
    caplog.set_level(logging.DEBUG, logger="shopguard.auth.verifier")
    assert await verifier.verify_token(ticket.token[:-4] + "AAAA") is None
    assert caplog.records
    assert all(ticket.token[:30] not in r.getMessage() for r in caplog.records)


def test_revocation_entries_expire() -> None:
    now = [100.0]
    revocations = RevocationList(clock=lambda: now[0])
    revocations.revoke("a", 200)
    assert revocations.is_revoked("a")
    assert not revocations.is_revoked("b")
    now[0] = 200.0
    assert not revocations.is_revoked("a")


async def test_lifetime_too_long_is_rejected(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="shopguard.auth.verifier")
    valid_claims["exp"] = NOW + 3601
    assert await verifier.verify_token(sign(valid_claims)) is None
    assert any("lifetime_too_long" in r.getMessage() for r in caplog.records)


async def test_lifetime_at_the_limit_is_accepted(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims["exp"] = NOW + 3600
    assert await verifier.verify_token(sign(valid_claims)) is not None


async def test_max_lifetime_is_configurable(
    issuer: TicketIssuer,
    sign: Callable[..., str],
    valid_claims: dict[str, Any],
) -> None:
    strict = TicketVerifier(issuer.jwks(), issuer=ISSUER, audience=AUDIENCE, max_lifetime_seconds=300)
    assert await strict.verify_token(sign(valid_claims)) is None
    valid_claims["exp"] = NOW + 300
    assert await strict.verify_token(sign(valid_claims)) is not None


async def test_non_numeric_lifetime_claims_are_rejected(
    sign: Callable[..., str],
    verifier: TicketVerifier,
    valid_claims: dict[str, Any],
) -> None:
    valid_claims["iat"] = "soon"
    assert await verifier.verify_token(sign(valid_claims)) is None
