"""Read-only SQLite backend for the demo catalog."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from shopguard.backends.base import (
    MAX_ORDERS,
    MAX_RESULTS,
    AppliedFilters,
    Category,
    FacetCount,
    FilterValues,
    InvalidFilter,
    Order,
    OrderLine,
    OrderStatus,
    ProductDetail,
    ProductSummary,
    SearchQuery,
    SearchResult,
    UntrustedText,
    Variant,
)
from shopguard.backends.demo.generate import CURRENCY

_MAX_OFFSET = 1000
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_STORAGE = re.compile(r"(\d+)\s*(gb|tb)")
_FTS_JOIN = "JOIN products_fts ON products_fts.id = p.id"
_TOKEN = re.compile(r"\d+|[^\W\d_]+")


def text_tokens(text: str | None) -> list[str]:
    """Search words, split where digits meet letters so "512gb" and "iphone15" still match."""
    return _TOKEN.findall((text or "").lower())


def normalise(value: str) -> str:
    """Fold case and diacritics and drop everything but letters and digits."""
    decomposed = unicodedata.normalize("NFKD", value)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_ALNUM.sub("", stripped.lower())


def normalise_size(value: str) -> str:
    text = value.strip().lower()
    text = re.sub(r"^eu\s*", "", text)
    text = re.sub(r"\s*(\"|inches|inch)$", "", text).strip()
    return text.upper()


def normalise_colour(value: str) -> str:
    text = value.strip().lower()
    return "grey" if text == "gray" else text


def normalise_storage(value: str) -> str:
    text = value.strip().lower()
    match = _STORAGE.fullmatch(text)
    if match:
        return f"{match.group(1)} {match.group(2).upper()}"
    return value.strip()


@dataclass
class _Compiled:
    join: str
    where: str
    params: list[object]
    applied: AppliedFilters


class DemoStore:
    """Implements `StoreBackend` over a generated SQLite file. Every call opens its own connection."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"demo database not found: {path}")
        self.path = path
        self._uri = path.resolve().as_uri() + "?mode=ro"
        with closing(self.connect()) as conn:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            self.currency: str = meta.get("currency", CURRENCY)
            self._categories: dict[str, str] = {}
            for slug, name, name_sq, keywords in conn.execute(
                "SELECT slug, name, name_sq, keywords FROM categories ORDER BY rowid"
            ):
                for alias in (slug, name, name_sq, *keywords.split(",")):
                    self._categories.setdefault(normalise(alias), slug)
            self._brands: dict[str, str] = {
                normalise(brand): brand
                for (brand,) in conn.execute("SELECT DISTINCT brand FROM products ORDER BY brand")
            }
            self._variant_values: dict[str, set[str]] = {
                column: {
                    value
                    for (value,) in conn.execute(
                        f"SELECT DISTINCT {column} FROM variants WHERE {column} IS NOT NULL"
                    )
                }
                for column in ("size", "colour", "storage")
            }

    def connect(self) -> sqlite3.Connection:
        """A new read-only connection. The caller closes it."""
        return sqlite3.connect(self._uri, uri=True)

    # -- query building -------------------------------------------------------------------------

    def _compile(self, query: SearchQuery) -> _Compiled:
        clauses: list[str] = []
        params: list[object] = []
        notes: list[str] = []
        join = ""

        tokens = text_tokens(query.text)
        text: str | None = None
        if tokens:
            text = " ".join(tokens)
            join = _FTS_JOIN
            clauses.append("products_fts MATCH ?")
            params.append(" ".join(f'"{t}"*' for t in tokens))

        category: str | None = None
        raw_category = (query.category or "").strip()
        if raw_category:
            slug = self._categories.get(normalise(raw_category))
            if slug is None:
                category = raw_category
                notes.append(f"category '{raw_category}' does not exist")
                clauses.append("1 = 0")
            else:
                category = slug
                clauses.append("p.category_slug = ?")
                params.append(slug)

        applied_brands: list[str] = []
        known_brands: list[str] = []
        for raw in (b.strip() for b in query.brands):
            if not raw:
                continue
            canonical = self._brands.get(normalise(raw))
            if canonical is None:
                applied_brands.append(raw)
                notes.append(f"brand '{raw}' is not sold in this store")
            elif canonical not in known_brands:
                applied_brands.append(canonical)
                known_brands.append(canonical)
        if applied_brands:
            if known_brands:
                clauses.append(f"p.brand IN ({','.join('?' * len(known_brands))})")
                params.extend(known_brands)
            else:
                clauses.append("1 = 0")

        if query.min_price is not None:
            clauses.append("p.price_cents >= ?")
            params.append(round(query.min_price * 100))
        if query.max_price is not None:
            clauses.append("p.price_cents <= ?")
            params.append(round(query.max_price * 100))

        size = normalise_size(query.size) if query.size and query.size.strip() else None
        colour = normalise_colour(query.colour) if query.colour and query.colour.strip() else None
        storage = normalise_storage(query.storage) if query.storage and query.storage.strip() else None
        for column, value in (("size", size), ("colour", colour), ("storage", storage)):
            if value and value not in self._variant_values[column]:
                notes.append(f"{column} '{value}' is not sold in this store")
        variant_clauses: list[str] = []
        if size:
            variant_clauses.append("v.size = ?")
            params.append(size)
        if colour:
            variant_clauses.append("v.colour = ?")
            params.append(colour)
        if storage:
            variant_clauses.append("v.storage = ?")
            params.append(storage)
        if query.in_stock_only:
            variant_clauses.append("v.in_stock = 1")
        if variant_clauses:
            clauses.append(
                "EXISTS (SELECT 1 FROM variants v WHERE v.product_id = p.id AND "
                + " AND ".join(variant_clauses)
                + ")"
            )

        applied = AppliedFilters(
            text=text,
            category=category,
            brands=applied_brands,
            min_price=query.min_price,
            max_price=query.max_price,
            size=size,
            colour=colour,
            storage=storage,
            in_stock_only=query.in_stock_only,
            sort=query.sort,
            notes=notes,
        )
        return _Compiled(join=join, where=" AND ".join(clauses) or "1 = 1", params=params, applied=applied)

    # -- StoreBackend ---------------------------------------------------------------------------

    def search(self, query: SearchQuery) -> SearchResult:
        for price in (query.min_price, query.max_price):
            if price is not None and price < 0:
                raise InvalidFilter("prices cannot be negative")
        if query.min_price is not None and query.max_price is not None and query.min_price > query.max_price:
            raise InvalidFilter("min_price is higher than max_price")
        has_text = bool(text_tokens(query.text))
        has_brand = any(b.strip() for b in query.brands)
        if not (has_text or (query.category or "").strip() or has_brand):
            raise InvalidFilter("give at least one of text, category or brands")

        compiled = self._compile(query)
        limit = max(1, min(query.limit, MAX_RESULTS))
        offset = max(0, min(query.offset, _MAX_OFFSET))
        if query.sort == "price_asc":
            order = "p.price_cents ASC, p.name"
        elif query.sort == "price_desc":
            order = "p.price_cents DESC, p.name"
        elif query.sort == "relevance" and compiled.join:
            order = "bm25(products_fts), p.name"
        else:
            order = "p.name"

        base = f"FROM products p {compiled.join} WHERE {compiled.where}"
        with closing(self.connect()) as conn:
            total: int = conn.execute(f"SELECT COUNT(*) {base}", compiled.params).fetchone()[0]
            rows = conn.execute(
                f"SELECT p.id, p.name, p.brand, p.category_slug, p.price_cents, p.in_stock, p.url "
                f"{base} ORDER BY {order} LIMIT ? OFFSET ?",
                [*compiled.params, limit, offset],
            ).fetchall()
        products = [self._summary(row) for row in rows]
        return SearchResult(
            total=total,
            returned=len(products),
            has_more=offset + len(products) < total,
            products=products,
            applied_filters=compiled.applied,
        )

    def _summary(self, row: tuple[str, str, str, str, int, int, str]) -> ProductSummary:
        return ProductSummary(
            id=row[0],
            name=row[1],
            brand=row[2],
            category=row[3],
            price=row[4] / 100,
            currency=self.currency,
            in_stock=bool(row[5]),
            url=row[6],
        )

    def get_product(self, product_id: str) -> ProductDetail | None:
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT id, name, brand, category_slug, price_cents, in_stock, url, description, specs_json "
                "FROM products WHERE id = ?",
                (product_id,),
            ).fetchone()
            if row is None:
                return None
            variant_rows = conn.execute(
                "SELECT sku, size, colour, storage, in_stock FROM variants WHERE product_id = ? ORDER BY sku",
                (product_id,),
            ).fetchall()
        summary = self._summary(row[:7])
        return ProductDetail(
            **summary.model_dump(),
            description=UntrustedText(text=row[7]),
            specs=json.loads(row[8]),
            variants=[
                Variant(sku=s, size=sz, colour=c, storage=st, in_stock=bool(i))
                for s, sz, c, st, i in variant_rows
            ],
            delivery_estimate="1-3 working days" if row[5] else "Out of stock",
        )

    def filter_values(self, *, category: str | None, text: str | None) -> FilterValues:
        compiled = self._compile(SearchQuery(text=text, category=category))
        ids = f"SELECT p.id FROM products p {compiled.join} WHERE {compiled.where}"
        with closing(self.connect()) as conn:
            matched: int = conn.execute(f"SELECT COUNT(*) FROM ({ids})", compiled.params).fetchone()[0]
            low, high = conn.execute(
                f"SELECT MIN(p.price_cents), MAX(p.price_cents) FROM products p WHERE p.id IN ({ids})",
                compiled.params,
            ).fetchone()
            brands = conn.execute(
                f"SELECT p.brand, COUNT(*) FROM products p WHERE p.id IN ({ids}) "
                f"GROUP BY p.brand ORDER BY 2 DESC, 1",
                compiled.params,
            ).fetchall()
            facets: dict[str, list[FacetCount]] = {}
            for column in ("size", "colour", "storage"):
                rows = conn.execute(
                    f"SELECT v.{column}, COUNT(DISTINCT v.product_id) FROM variants v "
                    f"WHERE v.{column} IS NOT NULL AND v.product_id IN ({ids}) "
                    f"GROUP BY v.{column} ORDER BY 2 DESC, 1",
                    compiled.params,
                ).fetchall()
                facets[column] = [FacetCount(value=v, count=c) for v, c in rows]
        return FilterValues(
            matched_products=matched,
            brands=[FacetCount(value=b, count=c) for b, c in brands],
            sizes=facets["size"],
            colours=facets["colour"],
            storage=facets["storage"],
            price_min=None if low is None else low / 100,
            price_max=None if high is None else high / 100,
            currency=self.currency,
            notes=compiled.applied.notes,
        )

    def categories(self) -> list[Category]:
        with closing(self.connect()) as conn:
            rows = conn.execute(
                "SELECT c.slug, c.name, c.name_sq, COUNT(p.id) FROM categories c "
                "LEFT JOIN products p ON p.category_slug = c.slug "
                "GROUP BY c.slug ORDER BY c.rowid"
            ).fetchall()
        return [Category(slug=s, name=n, name_sq=sq, product_count=c) for s, n, sq, c in rows]

    def customer_orders(self, customer_id: str, order_number: str | None) -> list[Order]:
        sql = (
            "SELECT order_number, status, placed_on, shipped_on, delivered_on, total_cents "
            "FROM orders WHERE customer_id = ?"
        )
        params: list[object] = [customer_id]
        if order_number is not None:
            sql += " AND order_number = ?"
            params.append(order_number.strip().upper())
        sql += " ORDER BY placed_on DESC, order_number DESC LIMIT ?"
        params.append(MAX_ORDERS)
        with closing(self.connect()) as conn:
            order_rows = conn.execute(sql, params).fetchall()
            orders: list[Order] = []
            for number, status, placed, shipped, delivered, total in order_rows:
                lines = conn.execute(
                    "SELECT product_id, name, quantity, unit_price_cents FROM order_lines "
                    "WHERE order_number = ? ORDER BY rowid",
                    (number,),
                ).fetchall()
                status_value: OrderStatus = status
                orders.append(
                    Order(
                        order_number=number,
                        status=status_value,
                        placed_on=placed,
                        shipped_on=shipped,
                        delivered_on=delivered,
                        items=[
                            OrderLine(product_id=pid, name=n, quantity=q, unit_price=cents / 100)
                            for pid, n, q, cents in lines
                        ],
                        total=total / 100,
                        currency=self.currency,
                    )
                )
        return orders
