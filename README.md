# Shopguard MCP

[![CI](https://github.com/Leartt1/shopguard-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/Leartt1/shopguard-mcp/actions/workflows/ci.yml)

A permission-aware MCP server for shopping agents: the model picks tools and arguments, the server decides whose data is read.

## Why

Shopware 6.7 and other platforms ship MCP servers, but shopper-facing, per-customer scoping that the model cannot override is missing. That gap is this project's focus.

## Status

v0.1-dev, week 1 of a 6-week plan: catalog tools on a generated demo store. Permission tickets, call caps, audit log, order tools, reference agent and evals land in the next weeks. There is NO authentication yet: run it on localhost only.

## Quickstart

```bash
uv sync
uv run shopguard
```

The server is at http://127.0.0.1:8000/mcp (Streamable HTTP). The demo database is generated on first start in `data/demo.sqlite3`; use `--rebuild` to regenerate it and `--seed` to change the seed. The server refuses to bind a non-loopback host unless you pass `--i-know-there-is-no-auth`.

## Tools

| Tool | What it does |
| --- | --- |
| `search_products` | Search the catalog by text, category, brand, price, size, colour, storage and stock. At most 24 results per call. |
| `get_product` | One product with variants, specs and delivery estimate. The description is returned as untrusted text. |
| `get_filter_values` | The brands, sizes, colours, storage options and price range that exist, to discover valid filters. |

All tools are read-only and return structured output with a published schema.

## Design principles

- **No identity in tool schemas.** No tool takes a customer, store, ticket or token argument. A test enforces this.
- **Read-only.** Tools never change the store.
- **Untrusted catalog text.** Shop-written text is returned in an `UntrustedText` field, marked as data.
- **Bounded results.** Every list has a hard cap.
- **Never broaden silently.** Filter values the store does not have are reported in `notes`, not replaced with guesses.

## Roadmap

- [x] Catalog tools
- [ ] Permission tickets and scopes
- [ ] Call caps and audit log
- [ ] Order tools
- [ ] Reference agent
- [ ] Evals, including Albanian
- [ ] Shopware Store API backend

## Demo data

The demo store is generated: products and prices are fictional. Brand names are only realistic labels.

## Built with Claude Code

Developed by Leart Tytyri with Claude Code agents; design, review and releases by the author.

## License

MIT
