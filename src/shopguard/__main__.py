"""Command line entry point: `shopguard` / `python -m shopguard`."""

from __future__ import annotations

import argparse
import ipaddress
import sys
from pathlib import Path


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main(argv: list[str] | None = None) -> None:
    from shopguard.backends.demo import DEFAULT_SEED, DemoStore, build_database
    from shopguard.server import build_server

    parser = argparse.ArgumentParser(prog="shopguard", description="Shopguard MCP server (demo store).")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    parser.add_argument("--db", type=Path, default=Path("data/demo.sqlite3"), help="demo database path")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed for the generated demo store")
    parser.add_argument("--rebuild", action="store_true", help="regenerate the demo database")
    parser.add_argument(
        "--i-know-there-is-no-auth",
        action="store_true",
        help="allow binding a non-loopback host although there is no authentication yet",
    )
    args = parser.parse_args(argv)

    if not _is_loopback(args.host) and not args.i_know_there_is_no_auth:
        parser.error(
            f"refusing to bind {args.host}: v0.1-dev has no authentication. "
            "Use a loopback host, or pass --i-know-there-is-no-auth."
        )

    if args.rebuild or not args.db.exists():
        args.db.parent.mkdir(parents=True, exist_ok=True)
        build_database(args.db, seed=args.seed)
        print(f"Built demo database at {args.db} (seed {args.seed})")

    print(
        "WARNING: v0.1-dev has NO authentication yet. Keep it on localhost.",
        file=sys.stderr,
    )
    print(f"Serving on http://{args.host}:{args.port}/mcp")
    server = build_server(DemoStore(args.db))
    server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
