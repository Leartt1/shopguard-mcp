"""Product comparison tool. Read-only, catalog facts only (no free text).

This module deliberately does not use `from __future__ import annotations`: the MCP SDK inspects the
tool signatures at runtime to build the input schemas.
"""

import re
from functools import partial
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

from shopguard.backends.base import ProductDetail, ProductSummary, StoreBackend
from shopguard.tools.common import READ_ONLY, guarded

_PRODUCT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ComparisonRow(BaseModel):
    label: str
    values: list[str | None] = Field(description="One value per product, in the order of `products`.")


class Comparison(BaseModel):
    products: list[ProductSummary]
    rows: list[ComparisonRow]


def _joined(product: ProductDetail, attribute: str) -> str | None:
    values: list[str] = []
    for variant in product.variants:
        value: str | None = getattr(variant, attribute)
        if variant.in_stock and value is not None and value not in values:
            values.append(value)
    return ", ".join(values) or None


def build_comparison(products: list[ProductDetail]) -> Comparison:
    rows: list[ComparisonRow] = []
    for key in sorted({k for p in products for k in p.specs}):
        rows.append(ComparisonRow(label=key, values=[p.specs.get(key) for p in products]))
    for label, attribute in (("sizes", "size"), ("colours", "colour"), ("storage", "storage")):
        values = [_joined(p, attribute) for p in products]
        if any(v is not None for v in values):
            rows.append(ComparisonRow(label=label, values=values))
    rows.append(ComparisonRow(label="price", values=[f"{p.price:.2f} {p.currency}" for p in products]))
    rows.append(ComparisonRow(label="in stock", values=["yes" if p.in_stock else "no" for p in products]))
    fields = set(ProductSummary.model_fields)
    summaries = [ProductSummary.model_validate(p.model_dump(include=fields)) for p in products]
    return Comparison(products=summaries, rows=rows)


def register_compare_tools(mcp: MCPServer, backend: StoreBackend) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def compare_products(
        product_ids: Annotated[
            list[str],
            Field(
                description="Ids of 2 to 4 different products, from search results.",
                min_length=2,
                max_length=4,
            ),
        ],
    ) -> Comparison:
        """Compare 2 to 4 products side by side: specs, sizes, colours, storage, price and stock.

        Each row has one value per product, in the order requested. Sizes, colours and storage list
        only variants that are in stock. A null value means the product has no such attribute. The
        comparison contains no product descriptions.
        """
        for product_id in product_ids:
            if not _PRODUCT_ID.fullmatch(product_id):
                raise ToolError("invalid_filter: product ids may only contain letters, digits, '_' and '-'")
        if len(set(product_ids)) != len(product_ids):
            raise ToolError("invalid_filter: duplicate product ids")
        found: list[ProductDetail] = []
        missing: list[str] = []
        for product_id in product_ids:
            product = guarded(partial(backend.get_product, product_id))
            if product is None:
                missing.append(product_id)
            else:
                found.append(product)
        if missing:
            raise ToolError("not_found: " + ", ".join(missing))
        return build_comparison(found)
