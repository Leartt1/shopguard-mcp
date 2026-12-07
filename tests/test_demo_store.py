from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from shopguard.backends.base import (
    MAX_ORDERS,
    MAX_RESULTS,
    InvalidFilter,
    ProductSummary,
    SearchQuery,
    UntrustedText,
)
from shopguard.backends.demo import CURRENCY, DemoStore, build_database


@pytest.fixture(scope="session")
def db_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("store") / "demo.db"
    build_database(path)
    return path


@pytest.fixture(scope="session")
def store(db_path: Path) -> DemoStore:
    return DemoStore(db_path)


def rows(path: Path, sql: str, params: tuple[object, ...] = ()) -> list[tuple[object, ...]]:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(sql, params).fetchall()


def ids(products: list[ProductSummary]) -> list[str]:
    return [p.id for p in products]


def search_all(store: DemoStore, **kwargs: object) -> list[ProductSummary]:
    result = store.search(SearchQuery(limit=MAX_RESULTS, **kwargs))  # type: ignore[arg-type]
    assert result.total <= MAX_RESULTS
    return result.products


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        DemoStore(tmp_path / "nope.db")


def test_currency(store: DemoStore) -> None:
    assert store.currency == CURRENCY == "EUR"


def test_connections_are_read_only(store: DemoStore) -> None:
    with closing(store.connect()) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM products")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE x (a)")


def test_text_search(store: DemoStore) -> None:
    result = store.search(SearchQuery(text="sneakers"))
    assert result.total == 40
    assert {p.category for p in result.products} == {"shoes"}
    assert result.applied_filters.text == "sneakers"
    assert all(p.currency == "EUR" for p in result.products)


def test_search_by_product_name(store: DemoStore, db_path: Path) -> None:
    product_id, name = rows(db_path, "SELECT id, name FROM products ORDER BY id LIMIT 1 OFFSET 50")[0]
    result = store.search(SearchQuery(text=str(name)))
    assert product_id in ids(result.products)


def test_text_matches_variant_values(store: DemoStore, db_path: Path) -> None:
    expected = rows(db_path, "SELECT COUNT(DISTINCT product_id) FROM variants WHERE storage = '512 GB'")[0][0]
    # Digits and letters are split, so "512gb" means "512" and "gb" and finds the 512 GB variants.
    result = store.search(SearchQuery(text="512gb"))
    assert result.total >= int(str(expected)) > 0
    result = store.search(SearchQuery(text="512", category="phones"))
    assert 0 < result.total <= int(str(expected))


def test_unknown_variant_values_are_reported(store: DemoStore) -> None:
    result = store.search(SearchQuery(category="shoes", size="47", colour="purple"))
    assert result.total == 0
    assert "size '47' is not sold in this store" in result.applied_filters.notes
    assert "colour 'purple' is not sold in this store" in result.applied_filters.notes
    known = store.search(SearchQuery(category="shoes", size="44", colour="black"))
    assert known.applied_filters.notes == []


@pytest.mark.parametrize("word", ["kepuce", "Këpucë", "KËPUCË"])
def test_albanian_category_and_text(store: DemoStore, word: str) -> None:
    by_category = store.search(SearchQuery(category=word))
    assert by_category.total == 40
    assert by_category.applied_filters.category == "shoes"
    assert by_category.applied_filters.notes == []
    by_text = store.search(SearchQuery(text=word))
    assert by_text.total == 40
    assert {p.category for p in by_text.products} == {"shoes"}


@pytest.mark.parametrize(
    ("value", "slug"),
    [("shoes", "shoes"), ("Phones", "phones"), ("televizor", "tvs"), ("TV", "tvs"), ("xhakete", "jackets")],
)
def test_category_resolution(store: DemoStore, value: str, slug: str) -> None:
    assert store.search(SearchQuery(category=value)).applied_filters.category == slug


def test_brand_filter_with_spacing_and_case(store: DemoStore) -> None:
    result = store.search(SearchQuery(brands=("new balance",), limit=MAX_RESULTS))
    assert result.total > 0
    assert {p.brand for p in result.products} == {"New Balance"}
    assert result.applied_filters.brands == ["New Balance"]
    assert store.search(SearchQuery(brands=("NewBalance",))).total == result.total


def test_unknown_brand_matches_nothing(store: DemoStore) -> None:
    result = store.search(SearchQuery(text="sneakers", brands=("Gucci",)))
    assert result.total == 0
    assert result.products == []
    assert result.applied_filters.brands == ["Gucci"]
    assert result.applied_filters.notes == ["brand 'Gucci' is not sold in this store"]


def test_mixed_known_and_unknown_brands(store: DemoStore) -> None:
    result = store.search(SearchQuery(brands=("Gucci", "nike"), limit=MAX_RESULTS))
    assert result.total > 0
    assert {p.brand for p in result.products} == {"Nike"}
    assert result.applied_filters.brands == ["Gucci", "Nike"]
    assert len(result.applied_filters.notes) == 1
    assert "Gucci" in result.applied_filters.notes[0]


def test_unknown_category_matches_nothing(store: DemoStore) -> None:
    result = store.search(SearchQuery(category="boats", text="sneakers"))
    assert result.total == 0
    assert result.applied_filters.category == "boats"
    assert result.applied_filters.notes == ["category 'boats' does not exist"]


def test_price_bounds(store: DemoStore, db_path: Path) -> None:
    expected = rows(
        db_path,
        "SELECT COUNT(*) FROM products WHERE category_slug = 'laptops' AND price_cents BETWEEN ? AND ?",
        (100000, 150000),
    )[0][0]
    result = store.search(SearchQuery(category="laptops", min_price=1000, max_price=1500, limit=MAX_RESULTS))
    assert result.total == expected
    assert result.products
    assert all(1000 <= p.price <= 1500 for p in result.products)
    assert (result.applied_filters.min_price, result.applied_filters.max_price) == (1000, 1500)


def test_price_is_float_in_currency_units(store: DemoStore, db_path: Path) -> None:
    product_id, cents = rows(db_path, "SELECT id, price_cents FROM products LIMIT 1")[0]
    product = store.get_product(str(product_id))
    assert product is not None
    assert product.price == int(str(cents)) / 100
    assert str(round(product.price * 100))[-2:] == "99"


def test_size_colour_in_stock_match_one_variant(store: DemoStore, db_path: Path) -> None:
    sql = (
        "SELECT DISTINCT p.id FROM products p JOIN variants v ON v.product_id = p.id "
        "WHERE p.category_slug = 'shoes' AND v.size = ? AND v.colour = ? AND v.in_stock = 1"
    )
    best: tuple[str, str] | None = None
    best_gap = -1
    for size in ("42", "43", "44"):
        for colour in ("black", "white", "grey"):
            same = {r[0] for r in rows(db_path, sql, (size, colour))}
            loose = {
                r[0]
                for r in rows(
                    db_path,
                    "SELECT DISTINCT p.id FROM products p WHERE p.category_slug = 'shoes' "
                    "AND EXISTS (SELECT 1 FROM variants v WHERE v.product_id = p.id AND v.size = ?) "
                    "AND EXISTS (SELECT 1 FROM variants v WHERE v.product_id = p.id AND v.colour = ?) "
                    "AND EXISTS (SELECT 1 FROM variants v WHERE v.product_id = p.id AND v.in_stock = 1)",
                    (size, colour),
                )
            }
            if len(loose) - len(same) > best_gap:
                best_gap, best = len(loose) - len(same), (size, colour)
    assert best is not None
    size, colour = best
    expected = {r[0] for r in rows(db_path, sql, (size, colour))}
    products = search_all(
        store, category="shoes", size=f"EU {size}", colour=colour.upper(), in_stock_only=True
    )
    assert set(ids(products)) == expected
    assert expected  # the same-variant rule is only meaningful if something matches
    assert best_gap > 0  # and the data really does contain products that a loose match would add


def test_filter_normalisation(store: DemoStore) -> None:
    applied = store.search(
        SearchQuery(category="tvs", size='55"', colour="Gray", storage="256gb", in_stock_only=True)
    ).applied_filters
    assert (applied.size, applied.colour, applied.storage) == ("55", "grey", "256 GB")
    assert store.search(SearchQuery(category="jackets", size="xl")).applied_filters.size == "XL"
    assert store.search(SearchQuery(category="tvs", size="65 inches")).applied_filters.size == "65"
    assert store.search(SearchQuery(category="laptops", storage="1tb")).applied_filters.storage == "1 TB"
    assert store.search(SearchQuery(category="laptops", storage="1tb")).total > 0


def test_storage_and_size_filters_hit_only_matching_categories(store: DemoStore) -> None:
    phones = store.search(SearchQuery(category="phones", storage="256 GB", limit=MAX_RESULTS))
    assert phones.total > 0
    assert store.search(SearchQuery(category="shoes", storage="256 GB")).total == 0


def test_in_stock_only(store: DemoStore) -> None:
    result = store.search(SearchQuery(category="headphones", in_stock_only=True, limit=MAX_RESULTS))
    assert result.products
    assert all(p.in_stock for p in result.products)
    everything = store.search(SearchQuery(category="headphones"))
    assert result.total <= everything.total


def test_sort_orders(store: DemoStore) -> None:
    def run(sort: str) -> list[ProductSummary]:
        query = SearchQuery(category="shoes", sort=sort, limit=MAX_RESULTS)  # type: ignore[arg-type]
        return store.search(query).products

    asc = [p.price for p in run("price_asc")]
    desc = [p.price for p in run("price_desc")]
    names = [p.name for p in run("name")]
    assert asc == sorted(asc)
    assert desc == sorted(desc, reverse=True)
    assert names == sorted(names)
    assert [p.name for p in run("relevance")] == names  # no text: falls back to name
    assert len(asc) == MAX_RESULTS


def test_relevance_with_text_is_stable(store: DemoStore) -> None:
    first = store.search(SearchQuery(text="running shoes", limit=MAX_RESULTS))
    second = store.search(SearchQuery(text="running shoes", limit=MAX_RESULTS))
    assert ids(first.products) == ids(second.products)
    assert first.total == 40


def test_limit_is_capped(store: DemoStore) -> None:
    result = store.search(SearchQuery(category="shoes", limit=100))
    assert MAX_RESULTS == 24
    assert result.returned == len(result.products) == 24
    assert result.total == 40
    assert result.has_more is True
    assert store.search(SearchQuery(category="shoes", limit=0)).returned == 1
    assert store.search(SearchQuery(category="shoes", limit=-5)).returned == 1


def test_pagination(store: DemoStore) -> None:
    pages = [
        store.search(SearchQuery(category="shoes", limit=10, offset=offset, sort="name"))
        for offset in (0, 10, 20, 30)
    ]
    assert [p.has_more for p in pages] == [True, True, True, False]
    seen = [pid for page in pages for pid in ids(page.products)]
    assert len(seen) == len(set(seen)) == 40
    assert store.search(SearchQuery(category="shoes", limit=24, offset=30)).returned == 10
    assert store.search(SearchQuery(category="shoes", offset=5000)).products == []
    assert store.search(SearchQuery(category="shoes", offset=-3)).returned == 10


@pytest.mark.parametrize(
    "query",
    [
        SearchQuery(),
        SearchQuery(text="   "),
        SearchQuery(text="!!!"),
        SearchQuery(size="44"),
        SearchQuery(category="shoes", min_price=100, max_price=50),
        SearchQuery(category="shoes", min_price=-1),
        SearchQuery(category="shoes", max_price=-0.5),
    ],
)
def test_invalid_filters(store: DemoStore, query: SearchQuery) -> None:
    with pytest.raises(InvalidFilter):
        store.search(query)


def test_sql_injection_text_is_inert(store: DemoStore, db_path: Path) -> None:
    before = rows(db_path, "SELECT COUNT(*) FROM products")
    for text in ("'; DROP TABLE products; --", 'x" OR 1=1 --', "a*) OR (b", "NEAR(", '"'):
        result = store.search(SearchQuery(text=text, category="shoes"))
        assert result.total == 0 or result.total <= 40
    for hostile in ("x' OR '1'='1", "shoes' OR 1=1 --"):
        assert store.search(SearchQuery(brands=(hostile,))).total == 0
        assert store.search(SearchQuery(category=hostile)).total == 0
        assert store.search(SearchQuery(category="shoes", size=hostile)).total == 0
    assert store.get_product("' OR 1=1 --") is None
    assert rows(db_path, "SELECT COUNT(*) FROM products") == before


def test_get_product(store: DemoStore, db_path: Path) -> None:
    product_id = str(rows(db_path, "SELECT id FROM products WHERE category_slug = 'phones' LIMIT 1")[0][0])
    product = store.get_product(product_id)
    assert product is not None
    assert product.id == product_id
    assert product.category == "phones"
    assert isinstance(product.description, UntrustedText)
    assert product.description.source == "catalog"
    assert product.description.text
    assert set(product.specs) == {"screen", "camera", "battery"}
    stored = rows(
        db_path,
        "SELECT sku, size, colour, storage, in_stock FROM variants WHERE product_id = ? ORDER BY sku",
        (product_id,),
    )
    assert [(v.sku, v.size, v.colour, v.storage, v.in_stock) for v in product.variants] == [
        (s, sz, c, st, bool(i)) for s, sz, c, st, i in stored
    ]
    assert product.delivery_estimate == ("1-3 working days" if product.in_stock else "Out of stock")


def test_get_product_out_of_stock_and_miss(store: DemoStore, db_path: Path) -> None:
    oos_id = str(rows(db_path, "SELECT id FROM products WHERE in_stock = 0 LIMIT 1")[0][0])
    oos = store.get_product(oos_id)
    assert oos is not None
    assert oos.in_stock is False
    assert oos.delivery_estimate == "Out of stock"
    assert not any(v.in_stock for v in oos.variants)
    assert store.get_product("prd_9999") is None
    assert store.get_product("") is None


def test_filter_values_for_category(store: DemoStore, db_path: Path) -> None:
    values = store.filter_values(category="Këpucë", text=None)
    assert values.matched_products == 40
    assert values.currency == "EUR"
    assert values.notes == []
    assert sum(f.count for f in values.brands) == 40
    assert {f.value for f in values.brands} == {"Adidas", "Nike", "Puma", "New Balance", "Skechers"}
    assert values.storage == []
    assert {f.value for f in values.sizes} <= {str(n) for n in range(38, 47)}
    assert {f.value for f in values.colours} <= {"black", "white", "grey", "navy", "red"}
    for facet_list in (values.brands, values.sizes, values.colours):
        assert [(-f.count, f.value) for f in facet_list] == sorted((-f.count, f.value) for f in facet_list)
    expected_sizes = dict(
        rows(
            db_path,
            "SELECT v.size, COUNT(DISTINCT v.product_id) FROM variants v "
            "JOIN products p ON p.id = v.product_id WHERE p.category_slug = 'shoes' GROUP BY v.size",
        )
    )
    assert {f.value: f.count for f in values.sizes} == expected_sizes
    low, high = rows(
        db_path, "SELECT MIN(price_cents), MAX(price_cents) FROM products WHERE category_slug = 'shoes'"
    )[0]
    assert values.price_min == int(str(low)) / 100
    assert values.price_max == int(str(high)) / 100


def test_filter_values_whole_store_and_text(store: DemoStore) -> None:
    everything = store.filter_values(category=None, text=None)
    assert everything.matched_products == 200
    assert sum(c.product_count for c in store.categories()) == 200
    samsung = store.filter_values(category=None, text="samsung")
    assert 0 < samsung.matched_products < 200
    assert [f.value for f in samsung.brands] == ["Samsung"]
    phones = store.filter_values(category="phones", text="samsung")
    assert 0 < phones.matched_products < samsung.matched_products
    assert phones.storage
    assert phones.sizes == []


def test_filter_values_unknown_category(store: DemoStore) -> None:
    values = store.filter_values(category="boats", text=None)
    assert values.matched_products == 0
    assert values.brands == []
    assert values.price_min is None
    assert values.price_max is None
    assert values.notes == ["category 'boats' does not exist"]


def test_categories(store: DemoStore) -> None:
    cats = store.categories()
    assert [c.slug for c in cats] == ["shoes", "phones", "laptops", "tvs", "headphones", "jackets"]
    assert [c.product_count for c in cats] == [40, 30, 30, 30, 35, 35]
    shoes = cats[0]
    assert (shoes.name, shoes.name_sq) == ("Shoes", "Këpucë")
    assert cats[3].name_sq == "Televizorë"
    assert store.categories() == cats


def customers_with_orders(path: Path) -> list[str]:
    return [str(r[0]) for r in rows(path, "SELECT DISTINCT customer_id FROM orders ORDER BY 1")]


def test_customer_orders_are_own_and_complete(store: DemoStore, db_path: Path) -> None:
    for customer in customers_with_orders(db_path):
        expected = rows(db_path, "SELECT COUNT(*) FROM orders WHERE customer_id = ?", (customer,))[0][0]
        got = store.customer_orders(customer, None)
        assert len(got) == min(int(str(expected)), MAX_ORDERS)
        owned_rows = rows(db_path, "SELECT order_number FROM orders WHERE customer_id = ?", (customer,))
        owned = {str(r[0]) for r in owned_rows}
        assert {o.order_number for o in got} <= owned


def test_order_of_one_customer_is_never_returned_for_another(store: DemoStore, db_path: Path) -> None:
    customers = customers_with_orders(db_path)
    checked = 0
    for owner in customers:
        for number in (o.order_number for o in store.customer_orders(owner, None)):
            for other in customers + ["cus_0001", "cus_9999", "", "guest_abc"]:
                if other == owner:
                    continue
                assert store.customer_orders(other, number) == []
                assert number not in {o.order_number for o in store.customer_orders(other, None)}
                checked += 1
    assert checked > 500


def test_order_number_lookup_is_normalised(store: DemoStore) -> None:
    first = store.customer_orders("cus_0003", None)[0]
    for variant in (first.order_number.lower(), f"  {first.order_number} ", first.order_number):
        assert store.customer_orders("cus_0003", variant) == [first]


def test_unknown_order_and_unknown_customer(store: DemoStore) -> None:
    assert store.customer_orders("cus_0003", "SG-999999") == []
    assert store.customer_orders("cus_0003", "") == []
    assert store.customer_orders("cus_9999", None) == []
    assert store.customer_orders("cus_0001", None) == []
    assert store.customer_orders("", None) == []
    assert store.customer_orders("cus_0003' OR '1'='1", None) == []
    assert store.customer_orders("cus_0003", "SG-100001' OR '1'='1") == []


def test_orders_capped_and_newest_first(store: DemoStore, db_path: Path) -> None:
    total = rows(db_path, "SELECT COUNT(*) FROM orders WHERE customer_id = 'cus_0002'")[0][0]
    assert total == MAX_ORDERS + 2
    got = store.customer_orders("cus_0002", None)
    assert len(got) == MAX_ORDERS
    keys = [(o.placed_on, o.order_number) for o in got]
    assert keys == sorted(keys, reverse=True)
    newest = rows(
        db_path,
        "SELECT order_number FROM orders WHERE customer_id = 'cus_0002' "
        "ORDER BY placed_on DESC, order_number DESC LIMIT 1",
    )
    assert got[0].order_number == newest[0][0]
    # The two oldest orders are the ones cut off.
    oldest = rows(
        db_path,
        "SELECT order_number FROM orders WHERE customer_id = 'cus_0002' "
        "ORDER BY placed_on ASC, order_number ASC LIMIT 1",
    )
    assert oldest[0][0] not in {o.order_number for o in got}


def test_order_status_and_dates(store: DemoStore, db_path: Path) -> None:
    seen: set[str] = set()
    for customer in customers_with_orders(db_path):
        for order in store.customer_orders(customer, None):
            seen.add(order.status)
            if order.status == "delivered":
                assert order.shipped_on is not None and order.delivered_on is not None
            elif order.status == "shipped":
                assert order.shipped_on is not None and order.delivered_on is None
            else:
                assert order.shipped_on is None and order.delivered_on is None
            assert order.currency == "EUR"
    assert seen == {"processing", "shipped", "delivered", "cancelled"}


def test_order_lines_and_totals(store: DemoStore) -> None:
    for order in store.customer_orders("cus_0003", None):
        assert 1 <= len(order.items) <= 3
        assert order.total == pytest.approx(sum(i.quantity * i.unit_price for i in order.items))
        for item in order.items:
            product = store.get_product(item.product_id)
            assert product is not None
            assert (product.name, product.price) == (item.name, item.unit_price)


def test_customer_orders_is_read_only(store: DemoStore) -> None:
    with closing(store.connect()) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM orders")
