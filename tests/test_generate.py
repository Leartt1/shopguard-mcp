from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from shopguard.backends.demo import DEFAULT_SEED, build_database
from shopguard.backends.demo.generate import CATEGORIES


def content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with closing(sqlite3.connect(path)) as conn:
        for table in ("categories", "products", "variants", "products_fts", "meta"):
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
        f"SELECT v.{column} FROM variants v JOIN products p ON p.id = v.product_id "
        "WHERE p.category_slug = ?"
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
