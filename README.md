# Shopguard MCP

[![CI](https://github.com/Leartt1/shopguard-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Leartt1/shopguard-mcp/actions/workflows/ci.yml)

A permission-aware MCP server for shopping agents: the model picks tools and arguments, the server decides whose data is read.

## Why

Shopware 6.7 and other platforms ship MCP servers, but shopper-facing, per-customer scoping that the model cannot override is missing. That gap is this project's focus.

## Status

v0.1-dev, week 2 of 6: permission tickets, scopes, per-ticket call caps, audit log, order and compare tools.

## Quickstart

```bash
uv sync
uv run shopguard serve
```

The server is at http://127.0.0.1:8000/mcp (Streamable HTTP). The demo database is generated on first start in `data/demo.sqlite3`; use `--rebuild` to regenerate it and `--seed` to change the seed. Every request needs a ticket. In a second terminal:

```bash
uv run shopguard ticket --customer cus_0003   # a logged-in demo customer
uv run shopguard ticket --guest               # an anonymous visitor: catalog only
```

Send the printed ticket as `Authorization: Bearer <ticket>` on every request to `/mcp`. Without it the server answers 401. Tickets live 10 minutes by default (`--ttl`) and each ticket may make 8 tool calls (`serve --max-calls`).

The demo ticket issuer stands in for the shop's login system. Its key is generated on first use in `data/issuer_key.pem` and is local: the server refuses to bind a non-loopback host unless you pass `--allow-public-bind`, and a public demo is not production. The public key is served at `/.well-known/jwks.json`.

## How a tool call is checked

1. **Ticket.** The HTTP layer verifies the bearer ticket (signature, issuer, audience, expiry, lifetime, revocation). No valid ticket means HTTP 401.
2. **Scope.** The tool's required scope must be in the ticket. Guests asking for orders get `login_required`; other misses get `forbidden`. A tool without a scope is refused.
3. **Call cap.** Each ticket may make a fixed number of tool calls, successful or not. After that: `limit_reached`.
4. **Run.** The tool runs. Who the customer is comes from the ticket, never from arguments.
5. **Audit.** The call is logged with the tool name, argument names and outcome. Never argument values, and ids are stored as keyed hashes.

## Tools

| Tool | Scope | What it does |
| --- | --- | --- |
| `search_products` | `catalog:read` | Search the catalog by text, category, brand, price, size, colour, storage and stock. At most 24 results per call. |
| `get_product` | `catalog:read` | One product with variants, specs and delivery estimate. The description is returned as untrusted text. |
| `get_filter_values` | `catalog:read` | The brands, sizes, colours, storage options and price range that exist, to discover valid filters. |
| `compare_products` | `catalog:read` | Compare 2 to 4 products side by side: specs, sizes, colours, storage, price and stock. |
| `get_my_orders` | `orders:read:own` | The logged-in customer's own orders, newest first, at most 10. |

All tools are read-only and return structured output with a published schema.

## Design principles

- **No identity in tool schemas.** No tool takes a customer, store, ticket or token argument; identity comes from the verified ticket. A test enforces this.
- **Read-only.** Tools never change the store.
- **Untrusted catalog text.** Shop-written text is returned in an `UntrustedText` field, marked as data.
- **Bounded results.** Every list has a hard cap.
- **Never broaden silently.** Filter values the store does not have are reported in `notes`, not replaced with guesses.

## Known limitations

This is a reference implementation with a demo issuer, not a hardened production service. Today:

- **Revocation is in memory and per process.** `TicketVerifier` honours a revocation list, but `serve` has no way to add to it yet, and several replicas would need a shared store.
- **The call cap is per ticket.** Limiting how many tickets a client can obtain is the job of whoever issues them (the shop's login system); the demo `ticket` command has no such limit.
- **Single node.** The call counter and audit log are local SQLite files. Several replicas would need a shared database.
- **Issuer and audience follow `--host` and `--port`.** Tickets are only valid for the exact URL the server was started with.

## Roadmap

- [x] Catalog tools
- [x] Permission tickets and scopes
- [x] Call caps and audit log
- [x] Order tools
- [ ] Reference agent
- [ ] Evals, including Albanian
- [ ] Shopware Store API backend

## Demo data

The demo store is generated: products and prices are fictional. Brand names are only realistic labels.

## Built with Claude Code

Developed by Leart Tytyri with Claude Code agents; design, review and releases by the author.

## License

MIT
