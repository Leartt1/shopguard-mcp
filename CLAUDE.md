# Working on Shopguard MCP

Shopguard is a permission-aware MCP server for shopping agents. The point of the project is the
permission boundary: the model chooses tools and arguments, the server decides whose data is read.

## Commands

```bash
uv sync --all-groups        # install
uv run pytest               # tests (no model, no network needed)
uv run mypy                 # strict type check
uv run ruff check . && uv run ruff format --check .
uv run shopguard            # run the server on http://127.0.0.1:8000/mcp with the demo store
```

## Rules that keep the security story true

- **No identity in tool schemas.** A tool never takes a customer id, store id, ticket or token as an
  argument. Identity comes from the verified request (from week 2: the ticket), injected server-side.
  `tests/test_tool_schemas.py` enforces this; do not weaken that test.
- **Read-only.** Tools never write to the store. No cart, checkout or account changes.
- **Catalog text is untrusted.** Free text from the shop (descriptions, reviews) is returned inside an
  `UntrustedText` field, never mixed into fields the agent treats as facts.
- **Bounded results.** Every list a tool returns has a hard cap.
- **Errors the model can read.** Expected failures raise `ToolError` with a short code first
  (`not_found: ...`, `invalid_filter: ...`), never a stack trace or internal detail.

## Code

- Python 3.12+, MCP Python SDK v2 (`mcp.server.MCPServer`). Tool return types are pydantic models, so
  the SDK publishes an output schema.
- `src/shopguard/backends/base.py` is the interface every store backend implements. Tools only talk
  to that interface, never to SQLite or HTTP directly.
- The demo store is generated deterministically from a seed: the same seed gives the same catalog, so
  tests and evals can rely on concrete products.
- Every change comes with tests. Keep mypy strict and ruff clean.
- Never commit secrets, `.env` files or generated databases.
