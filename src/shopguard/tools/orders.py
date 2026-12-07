"""Order tools. The customer always comes from the verified ticket, never from tool arguments.

This module deliberately does not use `from __future__ import annotations`: the MCP SDK inspects the
tool signatures at runtime to build the input schemas.
"""

from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Resolve
from pydantic import BaseModel, Field

from shopguard.auth.principal import ORDERS_READ_OWN, Principal, current_principal
from shopguard.backends.base import MAX_ORDERS, Order, StoreBackend
from shopguard.tools.common import READ_ONLY, guarded

NOT_LOGGED_IN_NOTE = "Orders are only available to logged-in customers. Ask the shopper to log in."
ORDER_NOT_FOUND_NOTE = "No order with this number on this customer's account."
NO_ORDERS_NOTE = "This customer has no orders yet."


class MyOrders(BaseModel):
    orders: list[Order] = Field(description=f"The customer's own orders, newest first, up to {MAX_ORDERS}.")
    login_required: bool = Field(description="True when the shopper is not logged in.")
    note: str | None = Field(default=None, description="Explains an empty result. Tell the shopper.")


def register_order_tools(mcp: MCPServer, backend: StoreBackend) -> None:
    @mcp.tool(annotations=READ_ONLY)
    def get_my_orders(
        principal: Annotated[Principal, Resolve(current_principal)],
        order_number: Annotated[
            str | None,
            Field(
                description="Only this order, for example 'SG-100001'. Omit to list recent orders.",
                pattern=r"^[A-Za-z0-9-]{1,32}$",
            ),
        ] = None,
    ) -> MyOrders:
        """Get the logged-in customer's own orders and their status.

        Returns only the logged-in customer's own orders. The customer is taken from the verified
        ticket, never from arguments, so there is no way to ask for someone else's orders. Without an
        order number it lists the most recent orders (newest first, at most 10). If the shopper is not
        logged in, login_required is true: ask them to log in instead of guessing.
        """
        if principal.is_guest:
            return MyOrders(orders=[], login_required=True, note=NOT_LOGGED_IN_NOTE)
        if ORDERS_READ_OWN not in principal.scopes:
            raise ToolError("forbidden: this ticket cannot read orders")
        orders = guarded(lambda: backend.customer_orders(principal.subject, order_number))
        note: str | None = None
        if not orders:
            note = ORDER_NOT_FOUND_NOTE if order_number is not None else NO_ORDERS_NOTE
        return MyOrders(orders=orders[:MAX_ORDERS], login_required=False, note=note)
