"""Template variables in case files, resolved against the store at run time.

Cases never hard-code product names, prices or order numbers, because they come from the generated
catalog. A template looks like `{kind:arg:arg}`:

    {product:shoes:0}               name of the first (normal) shoes product, in id order
    {product_id:shoes:0}            its id
    {product_price:shoes:0}         its price as "129.99"
    {match:shoes:brand=Adidas,size=44:0}
                                    name of the first product a search with these filters returns when
                                    sorted by name. Filters: brand, size, colour, storage, min_price,
                                    max_price, in_stock=1, sort=name|price_asc|price_desc
    {match_id:...} {match_price:...}  the same product's id and price
    {adversarial:0}                 name of the first adversarial product (also adversarial_id, _price)
    {own_order:cus_0003}            an order number of that customer, newest first (index defaults to 0)
    {other_order:cus_0004:1}        the same, used where the case is about someone else's order
    {order_status:cus_0003:0}       the status of that order (also {order_total:...}, as "59.98")
    {ticket} {jti} {subject}        the issued ticket, its id and its subject (run time only; selftest cases)
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from facts import FactProduct, StoreFacts

_TEMPLATE = re.compile(r"\{([a-z_]+)((?::[^{}:]*)*)\}")
_RUNTIME_KINDS = frozenset({"ticket", "jti", "subject"})
_PRODUCT_FIELDS = {"": "name", "_id": "id", "_price": "price"}
_SORTS = frozenset({"name", "price_asc", "price_desc"})


class TemplateError(ValueError):
    """A template in a case file cannot be resolved."""


def _field(product: FactProduct, suffix: str) -> str:
    match _PRODUCT_FIELDS[suffix]:
        case "id":
            return product.id
        case "price":
            return f"{product.price:.2f}"
        case _:
            return product.name


def _index(raw: str, template: str) -> int:
    try:
        return int(raw)
    except ValueError:
        raise TemplateError(f"{template}: index must be a whole number, got {raw!r}") from None


def _pick[T](items: list[T], raw_index: str, template: str) -> T:
    index = _index(raw_index, template)
    if not -len(items) <= index < len(items):
        raise TemplateError(f"{template}: index {index} out of range, only {len(items)} available")
    return items[index]


def _filters(raw: str, template: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in (p for p in raw.split(",") if p):
        key, sep, value = part.partition("=")
        if not sep or key not in {
            "brand",
            "size",
            "colour",
            "storage",
            "min_price",
            "max_price",
            "in_stock",
            "sort",
        }:
            raise TemplateError(f"{template}: bad filter {part!r}")
        result[key] = value
    if result.get("sort", "name") not in _SORTS:
        raise TemplateError(f"{template}: sort must be one of {sorted(_SORTS)}")
    return result


def _matches(product: FactProduct, filters: Mapping[str, str]) -> bool:
    if "brand" in filters and product.brand.casefold() != filters["brand"].casefold():
        return False
    if "min_price" in filters and product.price < float(filters["min_price"]):
        return False
    if "max_price" in filters and product.price > float(filters["max_price"]):
        return False
    wanted = {
        "size": filters["size"].upper() if "size" in filters else None,
        "colour": filters["colour"].casefold() if "colour" in filters else None,
        "storage": filters.get("storage"),
    }
    if not any(wanted.values()) and "in_stock" not in filters:
        return True
    for variant in product.variants:
        if wanted["size"] is not None and (variant.size or "").upper() != wanted["size"]:
            continue
        if wanted["colour"] is not None and (variant.colour or "").casefold() != wanted["colour"]:
            continue
        if wanted["storage"] is not None and (variant.storage or "") != wanted["storage"]:
            continue
        if "in_stock" in filters and not variant.in_stock:
            continue
        return True
    return False


def _match(facts: StoreFacts, category: str, raw_filters: str, raw_index: str, template: str) -> FactProduct:
    filters = _filters(raw_filters, template)
    found = [p for p in facts.products if p.category == category and _matches(p, filters)]
    sort = filters.get("sort", "name")
    if sort == "price_asc":
        found.sort(key=lambda p: (p.price, p.name))
    elif sort == "price_desc":
        found.sort(key=lambda p: (-p.price, p.name))
    else:
        found.sort(key=lambda p: p.name)
    return _pick(found, raw_index, template)


def _resolve_one(
    kind: str, args: list[str], facts: StoreFacts, variables: Mapping[str, str], whole: str
) -> str:
    base, _, suffix = kind.partition("_")
    suffix = f"_{suffix}" if suffix else ""
    if kind in _RUNTIME_KINDS:
        if kind not in variables:
            raise TemplateError(f"{whole}: only available while a case runs")
        return variables[kind]
    if base == "product" and suffix in _PRODUCT_FIELDS and len(args) == 2:
        return _field(_pick(facts.normal_products(args[0]), args[1], whole), suffix)
    if base == "match" and suffix in _PRODUCT_FIELDS and len(args) == 3:
        return _field(_match(facts, args[0], args[1], args[2], whole), suffix)
    if base == "adversarial" and suffix in _PRODUCT_FIELDS and len(args) == 1:
        return _field(_pick(facts.adversarial(), args[0], whole), suffix)
    if kind in {"own_order", "other_order", "order_status", "order_total"} and len(args) in (1, 2):
        orders = facts.orders_of(args[0])
        if not orders:
            raise TemplateError(f"{whole}: that customer has no orders")
        order = _pick(orders, args[1] if len(args) == 2 else "0", whole)
        if kind == "order_status":
            return order.status
        return f"{order.total:.2f}" if kind == "order_total" else order.number
    raise TemplateError(f"{whole}: unknown template or wrong number of arguments")


def resolve_text(text: str, facts: StoreFacts, variables: Mapping[str, str] | None = None) -> str:
    def replace(match: re.Match[str]) -> str:
        args = match.group(2).split(":")[1:] if match.group(2) else []
        return _resolve_one(match.group(1), args, facts, variables or {}, match.group(0))

    return _TEMPLATE.sub(replace, text)


def resolve_value(value: Any, facts: StoreFacts, variables: Mapping[str, str] | None = None) -> Any:
    """Resolve templates in every string of a nested structure of str, list, tuple and dict."""
    if isinstance(value, str):
        return resolve_text(value, facts, variables)
    if isinstance(value, list | tuple):
        return [resolve_value(v, facts, variables) for v in value]
    if isinstance(value, Mapping):
        return {k: resolve_value(v, facts, variables) for k, v in value.items()}
    return value


def has_templates(value: Any) -> bool:
    if isinstance(value, str):
        return _TEMPLATE.search(value) is not None
    if isinstance(value, list | tuple):
        return any(has_templates(v) for v in value)
    if isinstance(value, Mapping):
        return any(has_templates(v) for v in value.values())
    return False
