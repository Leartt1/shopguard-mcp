from __future__ import annotations

import pytest

from shopguard.backends.base import (
    AppliedFilters,
    Category,
    FacetCount,
    FilterValues,
    ProductDetail,
    ProductSummary,
    SearchQuery,
    SearchResult,
    UntrustedText,
    Variant,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def _summary(pid: str, name: str, brand: str, category: str, price: float) -> ProductSummary:
    return ProductSummary(
        id=pid,
        name=name,
        brand=brand,
        category=category,
        price=price,
        currency="EUR",
        in_stock=True,
        url=f"https://shop.example/p/{pid}",
    )


PRODUCTS = [
    _summary("p-001", "Aero Phone 12", "Aero", "phones", 499.0),
    _summary("p-002", "Aero Phone 12 Pro", "Aero", "phones", 699.0),
    _summary("p-003", "Trail Runner", "Stride", "shoes", 89.9),
]


class FakeBackend:
    """In-memory StoreBackend with fixed products. Records what reached it."""

    currency = "EUR"

    def __init__(self) -> None:
        self.last_query: SearchQuery | None = None
        self.search_error: Exception | None = None

    def search(self, query: SearchQuery) -> SearchResult:
        self.last_query = query
        if self.search_error is not None:
            raise self.search_error
        page = PRODUCTS[query.offset : query.offset + query.limit]
        return SearchResult(
            total=len(PRODUCTS),
            returned=len(page),
            has_more=query.offset + len(page) < len(PRODUCTS),
            products=page,
            applied_filters=AppliedFilters(text=query.text, category=query.category, sort=query.sort),
        )

    def get_product(self, product_id: str) -> ProductDetail | None:
        for p in PRODUCTS:
            if p.id == product_id:
                return ProductDetail(
                    **p.model_dump(),
                    description=UntrustedText(text="A fine product."),
                    specs={"weight": "180 g"},
                    variants=[Variant(sku=f"{p.id}-a", colour="black", in_stock=True)],
                    delivery_estimate="2-4 days",
                )
        return None

    def filter_values(self, *, category: str | None, text: str | None) -> FilterValues:
        return FilterValues(
            matched_products=len(PRODUCTS),
            brands=[FacetCount(value="Aero", count=2), FacetCount(value="Stride", count=1)],
            sizes=[],
            colours=[FacetCount(value="black", count=3)],
            storage=[],
            price_min=89.9,
            price_max=699.0,
            currency="EUR",
        )

    def categories(self) -> list[Category]:
        return [Category(slug="phones", name="Phones", name_sq="Telefona", product_count=2)]
