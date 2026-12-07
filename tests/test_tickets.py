from __future__ import annotations

import jwt
import pytest

from shopguard.auth.principal import CATALOG_READ, GUEST_PREFIX, ORDERS_READ_OWN
from shopguard.auth.tickets import TicketIssuer, new_guest_subject

ISSUER = "https://issuer.test"
AUDIENCE = "shopguard"
NOW = 1_800_000_000


@pytest.fixture(scope="module")
def issuer() -> TicketIssuer:
    return TicketIssuer.generate(issuer=ISSUER, audience=AUDIENCE, clock=lambda: NOW + 0.7)


def _claims(issuer: TicketIssuer, token: str) -> dict[str, object]:
    key = jwt.PyJWKSet.from_dict(issuer.jwks()).keys[0].key
    return jwt.decode(
        token,
        key,
        algorithms=["RS256"],
        audience=AUDIENCE,
        options={"verify_exp": False, "verify_iat": False, "verify_nbf": False},
    )


def test_guest_subject_is_random_and_prefixed() -> None:
    a, b = new_guest_subject(), new_guest_subject()
    assert a.startswith(GUEST_PREFIX)
    assert a != b


def test_issue_claims_and_header(issuer: TicketIssuer) -> None:
    ticket = issuer.issue(subject="cust_1", store="demo", scopes=[ORDERS_READ_OWN, CATALOG_READ])
    header = jwt.get_unverified_header(ticket.token)
    assert header["alg"] == "RS256"
    assert header["kid"] == "demo-1"
    claims = _claims(issuer, ticket.token)
    assert claims["iss"] == ISSUER
    assert claims["aud"] == AUDIENCE
    assert claims["sub"] == "cust_1"
    assert claims["store"] == "demo"
    assert claims["scope"] == f"{CATALOG_READ} {ORDERS_READ_OWN}"
    assert claims["iat"] == NOW
    assert claims["nbf"] == NOW
    assert claims["exp"] == NOW + 600
    assert claims["jti"] == ticket.ticket_id
    assert ticket.expires_at == NOW + 600


def test_ticket_ids_are_unique(issuer: TicketIssuer) -> None:
    ids = {issuer.issue_guest(store="demo").ticket_id for _ in range(20)}
    assert len(ids) == 20


def test_guest_ticket_is_catalog_only(issuer: TicketIssuer) -> None:
    ticket = issuer.issue_guest(store="demo")
    claims = _claims(issuer, ticket.token)
    assert str(claims["sub"]).startswith(GUEST_PREFIX)
    assert claims["scope"] == CATALOG_READ


def test_custom_ttl() -> None:
    issuer = TicketIssuer.generate(issuer=ISSUER, audience=AUDIENCE, ttl_seconds=30, clock=lambda: NOW)
    assert issuer.issue_guest(store="demo").expires_at == NOW + 30


@pytest.mark.parametrize(
    ("subject", "store", "scopes"),
    [
        ("", "demo", [CATALOG_READ]),
        ("cust_1", "", [CATALOG_READ]),
        ("cust_1", "demo", []),
        ("cust_1", "demo", [CATALOG_READ, "admin:all"]),
        (GUEST_PREFIX + "abc", "demo", [CATALOG_READ, ORDERS_READ_OWN]),
    ],
)
def test_issue_rejects_bad_input(issuer: TicketIssuer, subject: str, store: str, scopes: list[str]) -> None:
    with pytest.raises(ValueError):
        issuer.issue(subject=subject, store=store, scopes=scopes)


def test_jwks_has_public_parts_only(issuer: TicketIssuer) -> None:
    keys = issuer.jwks()["keys"]
    assert len(keys) == 1
    jwk = keys[0]
    assert jwk["kid"] == "demo-1"
    assert jwk["use"] == "sig"
    assert jwk["alg"] == "RS256"
    assert jwk["kty"] == "RSA"
    assert not {"d", "p", "q", "dp", "dq", "qi"} & set(jwk)


def test_pem_round_trip_keeps_the_same_key(issuer: TicketIssuer) -> None:
    pem = issuer.private_pem()
    assert pem.startswith(b"-----BEGIN PRIVATE KEY-----")
    restored = TicketIssuer.from_pem(pem, issuer=ISSUER, audience=AUDIENCE)
    assert restored.jwks() == issuer.jwks()


def test_from_pem_rejects_non_rsa_key() -> None:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    pem = ec.generate_private_key(ec.SECP256R1()).private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    with pytest.raises(ValueError):
        TicketIssuer.from_pem(pem, issuer=ISSUER, audience=AUDIENCE)
