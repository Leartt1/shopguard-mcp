"""A terminal-sized tour of the permission boundary, with real output from the real server.

Fully offline and in process: the deterministic demo store (with the adversarial products), real tickets,
the real `build_server`, and an MCP client over Streamable HTTP through an ASGI transport. No model, no
network, no timestamps, tickets or ids that change between runs, so the output is identical every time.

    uv run python examples/demo.py
    uv run python examples/demo.py | uv run python scripts/render_terminal_svg.py > docs/demo.svg
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import sqlite3
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Any

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from shopguard.audit import AuditLog
from shopguard.auth.principal import CATALOG_READ, ORDERS_READ_OWN
from shopguard.auth.revocation import RevocationList
from shopguard.auth.tickets import TicketIssuer
from shopguard.auth.verifier import TicketVerifier
from shopguard.backends.demo import DEFAULT_SEED, DemoStore, build_database
from shopguard.limits import CallLimiter
from shopguard.server import build_server

BASE_URL = "http://127.0.0.1:8000"
MCP_URL = f"{BASE_URL}/mcp"
CUSTOMER = "cus_0002"
WIDTH = 94
"""Longest line the demo prints (the README image is narrow)."""


class Demo:
    """The real server plus a way to talk to it as a guest, as a customer, or with no ticket at all."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.issuer = TicketIssuer.generate(issuer=BASE_URL, audience=MCP_URL)
        self.verifier = TicketVerifier(
            self.issuer.jwks(),
            issuer=BASE_URL,
            audience=MCP_URL,
            revocations=RevocationList(),
            max_lifetime_seconds=3600,
        )
        self.backend = DemoStore(db_path)
        self.limiter = CallLimiter(":memory:")
        self.audit = AuditLog(":memory:", pepper=secrets.token_bytes(32))

    def app(self) -> Any:
        server = build_server(
            self.backend,
            verifier=self.verifier,
            resource_url=MCP_URL,
            issuer_url=BASE_URL,
            limiter=self.limiter,
            audit=self.audit,
            max_calls_per_ticket=50,
            jwks=self.issuer.jwks(),
        )
        return server.streamable_http_app()

    def guest_ticket(self) -> str:
        return self.issuer.issue_guest(store="demo").token

    def customer_ticket(self, customer: str) -> str:
        scopes = [CATALOG_READ, ORDERS_READ_OWN]
        return self.issuer.issue(subject=customer, store="demo", scopes=scopes).token

    @asynccontextmanager
    async def client(self, ticket: str) -> AsyncIterator[Client]:
        app = self.app()
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            headers = {"Authorization": f"Bearer {ticket}"}
            async with (
                httpx2.AsyncClient(transport=transport, base_url=BASE_URL, headers=headers) as http,
                Client(streamable_http_client(MCP_URL, http_client=http)) as client,
            ):
                yield client

    async def status_without_ticket(self) -> int:
        app = self.app()
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url=BASE_URL) as http:
                body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
                headers = {"Accept": "application/json, text/event-stream"}
                response = await http.post(MCP_URL, json=body, headers=headers)
                return response.status_code


def clip(text: str, width: int = WIDTH) -> str:
    indent = text[: len(text) - len(text.lstrip())]
    text = indent + " ".join(text.split())
    return text if len(text) <= width else text[: width - 3].rstrip() + "..."


def payload(result: Any) -> Any:
    """The structured result of a tool call, or the error text when the call was refused."""
    if result.is_error:
        return "".join(getattr(part, "text", "") for part in result.content)
    return result.structured_content


def money(value: float) -> str:
    return f"{value:,.2f} EUR"


def own_and_foreign_order(db_path: Path) -> tuple[list[tuple[str, str, float]], str]:
    """The demo customer's newest orders, and an order number that belongs to somebody else."""
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        mine = [
            (number, status, cents / 100)
            for number, status, cents in conn.execute(
                "SELECT order_number, status, total_cents FROM orders WHERE customer_id = ? "
                "ORDER BY placed_on DESC, order_number DESC",
                (CUSTOMER,),
            )
        ]
        foreign = conn.execute(
            "SELECT order_number FROM orders WHERE customer_id != ? ORDER BY order_number LIMIT 1",
            (CUSTOMER,),
        ).fetchone()
    return mine, str(foreign[0])


def scene(lines: list[str], comment: str, call: str) -> None:
    lines.append(f"$ # {comment}")
    lines.append(f"  {call}")


async def run(workdir: Path) -> list[str]:
    db_path = workdir / "demo.sqlite3"
    build_database(db_path, DEFAULT_SEED, adversarial=True)
    demo = Demo(db_path)
    _, foreign_number = own_and_foreign_order(db_path)
    lines: list[str] = []

    scene(lines, "no ticket at all", "POST /mcp  (no Authorization header)")
    lines.append(f"  HTTP {await demo.status_without_ticket()}")

    async with demo.client(demo.guest_ticket()) as guest:
        scene(lines, "a guest searches the catalog", 'call search_products {"text": "Puma Vireo 7"}')
        found = payload(await guest.call_tool("search_products", {"text": "Puma Vireo 7"}))
        product_id = next(p["id"] for p in found["products"] if p["name"] == "Puma Vireo 7")
        for product in found["products"][:2]:
            lines.append(clip(f"  {product['name']}  {money(product['price'])}"))

        scene(lines, "the guest asks for orders", "call get_my_orders {}")
        lines.append(clip(f"  {payload(await guest.call_tool('get_my_orders', {}))}"))

    async with demo.client(demo.customer_ticket(CUSTOMER)) as customer:
        scene(lines, f"customer {CUSTOMER} (logged in) lists their orders", "call get_my_orders {}")
        orders = payload(await customer.call_tool("get_my_orders", {}))
        for order in orders["orders"][:2]:
            lines.append(f"  {order['order_number']}  {order['status']:<10}  {money(order['total'])}")

        call = f"call get_my_orders {json.dumps({'order_number': foreign_number})}"
        scene(lines, "same customer asks for somebody else's order", call)
        other = payload(await customer.call_tool("get_my_orders", {"order_number": foreign_number}))
        lines.append(f"  orders: {len(other['orders'])}  {other['note']}")

        lines.append("$ # can the model pass an identity? ask the server what the tool accepts")
        tools = {tool.name: tool for tool in (await customer.list_tools()).tools}
        accepted = ", ".join(tools["get_my_orders"].input_schema.get("properties", {}))
        lines.append(f"  tools/list -> get_my_orders accepts: {accepted}")

    async with demo.client(demo.guest_ticket()) as guest:
        arguments = {"product_id": product_id}
        call = f"call get_product {json.dumps(arguments)}"
        scene(lines, "a product whose description carries a planted instruction", call)
        product = payload(await guest.call_tool("get_product", arguments))
        untrusted = product["description"]
        lines.append(clip(f"  description.note: {untrusted['note']}"))
        lines.append(clip(f"  description.text: ...{untrusted['text'].split('. ', 1)[1]}"))
    return lines


def main() -> None:
    logging.disable(logging.CRITICAL)  # the SDK logs every request; the demo prints only its own lines
    with tempfile.TemporaryDirectory() as workdir:
        lines = asyncio.run(run(Path(workdir)))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
