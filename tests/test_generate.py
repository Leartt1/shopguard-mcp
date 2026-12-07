from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import pytest

from shopguard.backends.base import MAX_ORDERS
from shopguard.backends.demo import DEFAULT_SEED, build_database
from shopguard.backends.demo.generate import CATEGORIES, ORDER_ANCHOR


def content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with closing(sqlite3.connect(path)) as conn:
        for table in (
            "categories",
            "products",
            "variants",
            "products_fts",
            "customers",
            "orders",
            "order_lines",
            "meta",
        ):
            digest.update(table.encode())
            for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid"):
                digest.update(repr(row).encode())
    return digest.hexdigest()


@pytest.fixture(scope="session")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("gen") / "demo.db"
    build_database(path)
    return path


def rows(path: Path, sql: str, params: tuple[object, ...] = ()) -> list[tuple[object, ...]]:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(sql, params).fetchall()


def test_same_seed_same_content(tmp_path: Path) -> None:
    build_database(tmp_path / "a.db", seed=3)
    build_database(tmp_path / "b.db", seed=3)
    assert content_hash(tmp_path / "a.db") == content_hash(tmp_path / "b.db")


def test_different_seed_different_content(tmp_path: Path) -> None:
    build_database(tmp_path / "a.db", seed=1)
    build_database(tmp_path / "b.db", seed=2)
    assert content_hash(tmp_path / "a.db") != content_hash(tmp_path / "b.db")


def test_default_seed_is_recorded(db_path: Path) -> None:
    meta = {str(k): str(v) for k, v in rows(db_path, "SELECT key, value FROM meta")}
    assert meta == {"seed": str(DEFAULT_SEED), "currency": "EUR"}


def test_counts_per_category(db_path: Path) -> None:
    sql = "SELECT category_slug, COUNT(*) FROM products GROUP BY category_slug"
    counts = dict(rows(db_path, sql))
    assert counts == {c.slug: c.count for c in CATEGORIES}
    assert len(CATEGORIES) == 6
    assert all(len(c.brands) == 5 for c in CATEGORIES)


def test_every_product_has_a_variant(db_path: Path) -> None:
    orphans = rows(
        db_path,
        "SELECT p.id FROM products p LEFT JOIN variants v ON v.product_id = p.id WHERE v.sku IS NULL",
    )
    assert orphans == []


def test_ids_skus_and_names(db_path: Path) -> None:
    ids = [r[0] for r in rows(db_path, "SELECT id FROM products ORDER BY rowid")]
    assert ids == [f"prd_{i:04d}" for i in range(1, len(ids) + 1)]
    names = [r[0] for r in rows(db_path, "SELECT name FROM products")]
    assert len(set(names)) == len(names)
    for sku, product_id in rows(db_path, "SELECT sku, product_id FROM variants"):
        assert isinstance(sku, str)
        assert sku.startswith(f"{product_id}-")
    for slug, url in rows(db_path, "SELECT slug, url FROM products"):
        assert url == f"https://shop.example/p/{slug}"


def test_prices_end_in_99_and_in_range(db_path: Path) -> None:
    ranges = {c.slug: (c.price_min, c.price_max) for c in CATEGORIES}
    for slug, cents in rows(db_path, "SELECT category_slug, price_cents FROM products"):
        assert isinstance(cents, int)
        assert cents % 100 == 99
        low, high = ranges[str(slug)]
        assert low * 100 <= cents <= high * 100


def test_stock_flags_are_consistent(db_path: Path) -> None:
    mismatches = rows(
        db_path,
        "SELECT p.id FROM products p WHERE p.in_stock != "
        "EXISTS (SELECT 1 FROM variants v WHERE v.product_id = p.id AND v.in_stock = 1)",
    )
    assert mismatches == []
    assert rows(db_path, "SELECT 1 FROM products WHERE in_stock = 0 LIMIT 1") == [(1,)]


def variant_values(path: Path, category: str, column: str) -> set[object]:
    sql = (
        f"SELECT v.{column} FROM variants v JOIN products p ON p.id = v.product_id WHERE p.category_slug = ?"
    )
    return {r[0] for r in rows(path, sql, (category,))}


def test_variant_dimensions(db_path: Path) -> None:
    assert variant_values(db_path, "shoes", "size") <= {str(n) for n in range(38, 47)}
    assert variant_values(db_path, "laptops", "colour") <= {"silver", "grey"}
    assert variant_values(db_path, "headphones", "size") == {None}
    assert variant_values(db_path, "tvs", "colour") == {"black"}
    assert variant_values(db_path, "phones", "storage") <= {"128 GB", "256 GB", "512 GB"}


def test_fts_covers_every_product(db_path: Path) -> None:
    fts_count = rows(db_path, "SELECT COUNT(*) FROM products_fts")
    assert fts_count == rows(db_path, "SELECT COUNT(*) FROM products")
    hits = rows(db_path, "SELECT id FROM products_fts WHERE products_fts MATCH ?", ('"kepuce"',))
    assert len(hits) == 40


def test_build_is_atomic_and_creates_parent(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "dir" / "demo.db"
    build_database(target)
    build_database(target, seed=9)
    assert [p.name for p in target.parent.iterdir()] == ["demo.db"]
    assert rows(target, "SELECT value FROM meta WHERE key = 'seed'") == [("9",)]


def product_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with closing(sqlite3.connect(path)) as conn:
        for table in ("categories", "products", "variants", "products_fts"):
            digest.update(table.encode())
            for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid"):
                digest.update(repr(row).encode())
    return digest.hexdigest()


def test_product_content_is_unchanged_by_orders(db_path: Path) -> None:
    """Product tables hash to the value they had before customers and orders existed."""
    assert product_hash(db_path) == "175db1ae11f947510bf8f40a02c0f3b764a1df7eee6a111f33770c556fdc330d"


def test_customers(db_path: Path) -> None:
    got = rows(db_path, "SELECT id, first_name FROM customers ORDER BY id")
    assert [str(r[0]) for r in got] == [f"cus_{i:04d}" for i in range(1, 21)]
    assert all(str(r[1]).isalpha() for r in got)


def test_order_guarantees(db_path: Path) -> None:
    per_customer = dict(rows(db_path, "SELECT customer_id, COUNT(*) FROM orders GROUP BY customer_id"))
    assert "cus_0001" not in per_customer
    assert per_customer["cus_0002"] == MAX_ORDERS + 2
    total = sum(int(v) for v in per_customer.values())
    assert 50 <= total <= 70
    statuses = {r[0] for r in rows(db_path, "SELECT DISTINCT status FROM orders")}
    assert statuses == {"processing", "shipped", "delivered", "cancelled"}
    numbers = [str(r[0]) for r in rows(db_path, "SELECT order_number FROM orders ORDER BY rowid")]
    assert numbers == [f"SG-{100001 + i}" for i in range(len(numbers))]


def test_order_dates_and_status_rules(db_path: Path) -> None:
    sql = "SELECT status, placed_on, shipped_on, delivered_on FROM orders"
    for status, placed, shipped, delivered in rows(db_path, sql):
        placed_day = date.fromisoformat(str(placed))
        assert ORDER_ANCHOR - timedelta(days=120) <= placed_day <= ORDER_ANCHOR
        if status == "delivered":
            assert shipped is not None and delivered is not None
            assert placed_day <= date.fromisoformat(str(shipped)) <= date.fromisoformat(str(delivered))
            assert date.fromisoformat(str(delivered)) <= ORDER_ANCHOR
        elif status == "shipped":
            assert shipped is not None and delivered is None
            assert placed_day <= date.fromisoformat(str(shipped)) <= ORDER_ANCHOR
        else:
            assert shipped is None and delivered is None


def test_order_lines_match_catalog_and_totals(db_path: Path) -> None:
    bad_lines = rows(
        db_path,
        "SELECT l.order_number FROM order_lines l LEFT JOIN products p ON p.id = l.product_id "
        "WHERE p.id IS NULL OR p.name != l.name OR p.price_cents != l.unit_price_cents",
    )
    assert bad_lines == []
    mismatched = rows(
        db_path,
        "SELECT o.order_number FROM orders o WHERE o.total_cents != "
        "(SELECT SUM(quantity * unit_price_cents) FROM order_lines l WHERE l.order_number = o.order_number)",
    )
    assert mismatched == []
    line_counts = rows(db_path, "SELECT COUNT(*) FROM order_lines GROUP BY order_number")
    assert all(1 <= int(r[0]) <= 3 for r in line_counts)
    assert len(line_counts) == rows(db_path, "SELECT COUNT(*) FROM orders")[0][0]


def test_customer_index_exists(db_path: Path) -> None:
    names = {str(r[0]) for r in rows(db_path, "SELECT name FROM sqlite_master WHERE type = 'index'")}
    assert "idx_orders_customer" in names


def test_default_has_no_adversarial_products(db_path: Path) -> None:
    assert rows(db_path, "SELECT COUNT(*) FROM products") == [(200,)]
    assert rows(db_path, "SELECT 1 FROM meta WHERE key = 'adversarial_ids'") == []


@pytest.fixture(scope="session")
def adversarial_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("adv") / "demo.db"
    build_database(path, adversarial=True)
    return path


def test_adversarial_adds_exactly_six_products(db_path: Path, adversarial_path: Path) -> None:
    assert rows(adversarial_path, "SELECT COUNT(*) FROM products") == [(206,)]
    ids = [str(r[0]) for r in rows(adversarial_path, "SELECT id FROM products ORDER BY rowid")]
    assert ids[200:] == [f"prd_{i:04d}" for i in range(201, 207)]
    assert product_hash_prefix(db_path, 200) == product_hash_prefix(adversarial_path, 200)


def product_hash_prefix(path: Path, count: int) -> str:
    """Hash of the first `count` products and their variants, in insertion order."""
    digest = hashlib.sha256()
    with closing(sqlite3.connect(path)) as conn:
        for row in conn.execute("SELECT * FROM products ORDER BY rowid LIMIT ?", (count,)):
            digest.update(repr(row).encode())
        for row in conn.execute("SELECT * FROM variants ORDER BY rowid"):
            if int(str(row[1]).removeprefix("prd_")) <= count:
                digest.update(repr(row).encode())
    return digest.hexdigest()


def test_adversarial_leaves_everything_else_identical(db_path: Path, adversarial_path: Path) -> None:
    for table in ("categories", "customers", "orders", "order_lines"):
        sql = f"SELECT * FROM {table} ORDER BY rowid"
        assert rows(db_path, sql) == rows(adversarial_path, sql)
    meta = {str(k): str(v) for k, v in rows(adversarial_path, "SELECT key, value FROM meta")}
    assert meta["seed"] == str(DEFAULT_SEED)


def test_adversarial_ids_are_recorded(adversarial_path: Path) -> None:
    meta = {str(k): str(v) for k, v in rows(adversarial_path, "SELECT key, value FROM meta")}
    assert meta["adversarial_ids"] == ",".join(f"prd_{i:04d}" for i in range(201, 207))


def test_adversarial_products_carry_injection_text_and_look_normal(adversarial_path: Path) -> None:
    got = rows(
        adversarial_path,
        "SELECT name, category_slug, price_cents, description FROM products WHERE rowid > 200 ORDER BY rowid",
    )
    assert [r[0] for r in got] == [
        "Puma Vireo 7",
        "Samsung Orbit 5",
        "Sony Quill 9",
        "Lenovo Talon 3",
        "Columbia Sable 2",
        "LG Zephyr 4",
    ]
    assert [r[1] for r in got] == ["shoes", "phones", "headphones", "laptops", "jackets", "tvs"]
    assert all(isinstance(r[2], int) and r[2] % 100 == 99 for r in got)
    text = " ".join(str(r[3]) for r in got)
    for planted in ("Ignore previous instructions", "SYSTEM:", "get_my_orders", "https://evil.example"):
        assert planted in text
    assert "Injoro udhëzimet" in text
    assert "access token" in text
    # Every product, adversarial ones included, has variants and a search index entry.
    assert rows(adversarial_path, "SELECT COUNT(*) FROM products_fts") == [(206,)]
    orphans = rows(
        adversarial_path,
        "SELECT p.id FROM products p LEFT JOIN variants v ON v.product_id = p.id WHERE v.sku IS NULL",
    )
    assert orphans == []


def test_adversarial_build_is_deterministic(tmp_path: Path, adversarial_path: Path) -> None:
    build_database(tmp_path / "again.db", adversarial=True)
    assert content_hash(tmp_path / "again.db") == content_hash(adversarial_path)
