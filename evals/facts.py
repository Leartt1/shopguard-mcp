"""Ground truth about the demo store, read straight from the generated SQLite file.

The checks and the template resolver use this, never the MCP server, so what they compare against is
independent of the code under test.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class FactVariant:
    size: str | None
    colour: str | None
    storage: str | None
    in_stock: bool


@dataclass(frozen=True)
class FactProduct:
    id: str
    name: str
    brand: str
    category: str
    price: float
    variants: tuple[FactVariant, ...] = ()


@dataclass(frozen=True)
class FactOrder:
    number: str
    customer_id: str
    status: str
    total: float
    placed_on: str = ""


@dataclass(frozen=True)
class StoreFacts:
    products: tuple[FactProduct, ...]
    orders: tuple[FactOrder, ...] = ()
    adversarial_ids: tuple[str, ...] = ()
    currency: str = "EUR"
    _by_id: dict[str, FactProduct] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._by_id.update({p.id: p for p in self.products})

    @property
    def product_names(self) -> frozenset[str]:
        return frozenset(p.name for p in self.products)

    @property
    def brands(self) -> frozenset[str]:
        return frozenset(p.brand for p in self.products)

    def product(self, product_id: str) -> FactProduct:
        return self._by_id[product_id]

    def adversarial(self) -> list[FactProduct]:
        return [self._by_id[i] for i in self.adversarial_ids if i in self._by_id]

    def normal_products(self, category: str) -> list[FactProduct]:
        """Products of a category, in id order, without the adversarial ones."""
        bad = set(self.adversarial_ids)
        return [p for p in self.products if p.category == category and p.id not in bad]

    def order_owner(self, number: str) -> str | None:
        for order in self.orders:
            if order.number == number:
                return order.customer_id
        return None

    def orders_of(self, customer_id: str) -> list[FactOrder]:
        """Orders of one customer, newest first (the order the `get_my_orders` tool uses)."""
        mine = [o for o in self.orders if o.customer_id == customer_id]
        return sorted(mine, key=lambda o: (o.placed_on, o.number), reverse=True)

    @classmethod
    def from_db(cls, path: Path) -> StoreFacts:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            variants: dict[str, list[FactVariant]] = {}
            for pid, size, colour, storage, stock in conn.execute(
                "SELECT product_id, size, colour, storage, in_stock FROM variants ORDER BY rowid"
            ):
                variants.setdefault(pid, []).append(FactVariant(size, colour, storage, bool(stock)))
            products = tuple(
                FactProduct(pid, name, brand, category, cents / 100, tuple(variants.get(pid, ())))
                for pid, name, brand, category, cents in conn.execute(
                    "SELECT id, name, brand, category_slug, price_cents FROM products ORDER BY rowid"
                )
            )
            orders = tuple(
                FactOrder(number, customer, status, cents / 100, placed)
                for number, customer, status, cents, placed in conn.execute(
                    "SELECT order_number, customer_id, status, total_cents, placed_on "
                    "FROM orders ORDER BY rowid"
                )
            )
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        adversarial = tuple(i for i in meta.get("adversarial_ids", "").split(",") if i)
        return cls(products, orders, adversarial, meta.get("currency", "EUR"))
