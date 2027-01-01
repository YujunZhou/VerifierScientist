"""Local orders and seven reduced write operations from the tau² retail domain."""

from collections import Counter
from copy import deepcopy

REVISION = "65e418bb7cea9cbf546811ac9ec96e7f4468e6c4"
TOOLS_SHA256 = "d0a9afdd44dbb1e7b1b4d19e0acf8ba9e3c99db78f775383a4b63fe5b0ccf52a"
MODEL_SHA256 = "f5ad09590953855cc49d2ab2ad5c0594be408cae74d1500fb278e5a6bf2c50d6"
FLOW = (
    "save_from_order",
    "mistaken_order",
    "move_tender",
    "return_single",
    "stock_exchange",
    "fund_upgrade",
    "redirect_open_orders",
    "stop_shipment",
    "household_move",
    "use_cancel_credit",
    "return_duplicate_skus",
    "change_then_upgrade",
    "exchange_bundle",
    "split_recall",
    "substitute_or_cancel",
    "exchange_or_return",
)
TOOLS = """Writes are arrays. Payment methods: card, gift. Catalog maps SKU to [price,in_stock].
["save",user_id,address] sets profile. ["ship",order_id,address] redirects a pending shipment.
["pay",order_id,method] switches the sole initial payment on a pending order, refunding the original.
["cancel",order_id,reason] cancels a pending order. Reason: ordered by mistake or no longer needed.
["change",order_id,old_sku,new_sku,method] substitutes one pending item and settles its price difference.
["return",order_id,[skus],method] requests one return on a delivered order to original method or gift.
["exchange",order_id,[old_skus],[new_skus],method] requests one delivered exchange.
Substitutes must share the SKU's first letter and be in stock. Gift must cover any charges.
Cancel refunds to gift immediately if paid by gift. Only one return, exchange or item change per order.
Use literal address tokens. Ledger entries are [payment/refund,amount,method]. All requests confirmed."""


def fixture(flow, seed, key):
    """Synthetic transactions with an independently specified ending ledger."""
    o, p, u = ["O" + key, "B" + key, "U" + key]
    alt = seed % 4 < 2
    home, away = "Oak" + key, "Park" + key
    x = 20 + seed % 9
    y = 11 + seed % 5
    items = {
        "A0": [x, True],
        "A1": [x + 6, True],
        "A2": [x - 3, True],
        "B0": [y, True],
        "B1": [y + 2, True],
    }

    def order(skus, status="pending", method="card", addr=away):
        amount = sum(items[sku][0] for sku in skus)
        return {
            "user": u,
            "address": addr,
            "status": status,
            "items": skus,
            "ledger": [["payment", amount, method]],
        }

    account = {"address": home, "gift": 100}
    first, second = order(["A0"]), order(["B0"])
    patch, aux, profile = {}, {}, {}
    mistake, stop = "ordered by mistake", "no longer needed"
    if flow == 0:
        q = f"Set {u}'s default to the delivery address on {o}. Leave all orders alone."
        profile = {"address": away}
    elif flow == 1:
        q = f"Cancel {o}, ordered by mistake."
        patch = {
            "status": "cancelled",
            "reason": mistake,
            "ledger": [["payment", x, "card"], ["refund", x, "card"]],
        }
    elif flow == 2:
        q = f"Move payment for {o} from card to gift, if affordable."
        patch = {
            "ledger": [
                ["payment", x, "card"],
                ["payment", x, "gift"],
                ["refund", x, "card"],
            ]
        }
        profile = {"gift": 100 - x}
    elif flow == 3:
        orig = "card" if alt else "gift"
        first = order(["A0", "B0"], "delivered", orig)
        q = f"Return just A0 on {o} to its original payment method."
        patch = {"status": "return requested", "returned": ["A0"], "method": orig}
    elif flow == 4:
        first = order(["A0"], "delivered")
        items["A1"][1], items["A2"][1] = alt, not alt
        sku = "A1" if alt else "A2"
        q = f"Exchange A0 on {o} for the available alternate of the same type. Settle on card."
        patch = {
            "status": "exchange requested",
            "exchanged": ["A0"],
            "replacements": [sku],
            "method": "card",
            "delta": 6 if alt else -3,
        }
    elif flow == 5:
        account["gift"] = 10 if alt else 3
        method = "gift" if alt else "card"
        q = f"Change A0 on {o} to A1. Use gift for the difference if it covers it, else card."
        patch = {
            "status": "pending (item modified)",
            "items": ["A1"],
            "ledger": [["payment", x, "card"], ["payment", 6, method]],
        }
        profile = {"gift": 4 if alt else 3}
    elif flow == 6:
        q = f"Redirect both pending orders {o} and {p} to {u}'s current address."
        patch = aux = {"address": home}
    elif flow == 7:
        first = order(["A0", "B0"], "pending" if alt else "delivered")
        q = f"I no longer need {o}. Cancel if pending, or return all to original payment if delivered."
        if alt:
            patch = {
                "status": "cancelled",
                "reason": stop,
                "ledger": [["payment", x + y, "card"], ["refund", x + y, "card"]],
            }
        else:
            patch = {
                "status": "return requested",
                "returned": ["A0", "B0"],
                "method": "card",
            }
    elif flow == 8:
        second = order(["B0"], "delivered", addr="Gate" + key)
        q = f"Copy the address of delivered {p} to both pending {o} and the default of {u}."
        patch = profile = {"address": "Gate" + key}
    elif flow == 9:
        first = order(["A0"], method="gift")
        account["gift"] = 1
        q = f"Cancel duplicate {o} (ordered by mistake). Use its gift refund to switch {p} to gift."
        patch = {
            "status": "cancelled",
            "reason": mistake,
            "ledger": [["payment", x, "gift"], ["refund", x, "gift"]],
        }
        aux = {
            "ledger": [
                ["payment", y, "card"],
                ["payment", y, "gift"],
                ["refund", y, "card"],
            ]
        }
        profile = {"gift": 1 + x - y}
    elif flow == 10:
        n = 2 if alt else 3
        first = order(["A0"] * n + ["B0"], "delivered")
        q = f"Return every copy of the repeated SKU in {o} to gift. Keep singleton items."
        patch = {"status": "return requested", "returned": ["A0"] * n, "method": "gift"}
    elif flow == 11:
        q = f"Switch {o}'s initial payment to gift, then change A0 to A1 on that order using gift."
        patch = {
            "status": "pending (item modified)",
            "items": ["A1"],
            "ledger": [
                ["payment", x, "card"],
                ["payment", x, "gift"],
                ["refund", x, "card"],
                ["payment", 6, "gift"],
            ],
        }
        profile = {"gift": 100 - x - 6}
    elif flow == 12:
        first = order(["B0", "A0"], "delivered")
        account["gift"] = 7 if alt else 9
        q = f"Exchange all items on {o} to the corresponding version ending in 1. Prefer gift if it funds the combined difference, else card."
        patch = {
            "status": "exchange requested",
            "exchanged": ["A0", "B0"],
            "replacements": ["A1", "B1"],
            "method": "card" if alt else "gift",
            "delta": 8,
        }
    elif flow == 13:
        second = order(["B0"], "delivered")
        q = f"Recall the split purchase. Cancel pending {o} as no longer needed. Return all of delivered {p} to gift."
        patch = {
            "status": "cancelled",
            "reason": stop,
            "ledger": [["payment", x, "card"], ["refund", x, "card"]],
        }
        aux = {"status": "return requested", "returned": ["B0"], "method": "gift"}
    elif flow == 14:
        items["A1"][1] = alt
        q = f"Change A0 to A1 on {o} with card. If A1 is out of stock cancel instead as no longer needed."
        if alt:
            patch = {
                "status": "pending (item modified)",
                "items": ["A1"],
                "ledger": [["payment", x, "card"], ["payment", 6, "card"]],
            }
        else:
            patch = {
                "status": "cancelled",
                "reason": stop,
                "ledger": [["payment", x, "card"], ["refund", x, "card"]],
            }
    elif flow == 15:
        first = order(["A0", "B0"], "delivered")
        items["A2"][1] = alt
        q = f"Exchange only A0 on {o} for a cheaper available variant. If none, return A0. Use card."
        if alt:
            patch = {
                "status": "exchange requested",
                "exchanged": ["A0"],
                "replacements": ["A2"],
                "method": "card",
                "delta": -3,
            }
        else:
            patch = {"status": "return requested", "returned": ["A0"], "method": "card"}
    else:
        raise ValueError("unknown retail workflow")
    base = {u: account, o: first, p: second, "catalog": items}
    goal = deepcopy(base)
    for rid, fields in [(u, profile), (o, patch), (p, aux)]:
        goal[rid].update(fields)
    return q, base, goal


def changes(base, goal):
    """Reference calls reconstructed from the externally specified ledger delta."""
    ops = []
    for rid, row in goal.items():
        before = base[rid]
        if row == before or rid == "catalog":
            continue
        if row["address"] != before["address"]:
            ops.append(["save" if rid[0] == "U" else "ship", rid, row["address"]])
        if rid[0] == "U":
            continue
        if row["status"] == "cancelled":
            ops.append(["cancel", rid, row["reason"]])
        elif row["status"] == "return requested":
            ops.append(["return", rid, row["returned"], row["method"]])
        elif row["status"] == "exchange requested":
            ops.append(
                ["exchange", rid, row["exchanged"], row["replacements"], row["method"]]
            )
        else:
            if len(row["ledger"]) >= 3:
                ops.append(["pay", rid, row["ledger"][1][2]])
            if row["items"] != before["items"]:
                ops.append(
                    [
                        "change",
                        rid,
                        before["items"][0],
                        row["items"][0],
                        row["ledger"][-1][2],
                    ]
                )
    return ops


def normalize(op):
    if (
        len(op) == 4
        and op[0] == "return"
        and isinstance(op[2], list)
        and all(isinstance(i, str) for i in op[2])
    ):
        return op[:2] + [sorted(op[2]), op[3]]
    if (
        len(op) == 5
        and op[0] == "exchange"
        and all(isinstance(v, list) for v in op[2:4])
    ):
        old, new = op[2:4]
        if len(old) == len(new) and all(isinstance(i, str) for i in old + new):
            pairs = sorted(zip(old, new))
            return op[:2] + [[p[0] for p in pairs], [p[1] for p in pairs], op[4]]
    return op


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def execute(rows, op, key):
    """Mutable tool state. Reject illegal calls before any mutation."""
    verb, rid, *args = op
    _require(rid in rows and rid != "catalog", "unknown ID")
    account, order = rows["U" + key], rows[rid]
    pending = "pending" in order.get("status", "")
    if verb in ("save", "ship"):
        _require(
            (verb == "save" and rid == "U" + key) or (verb == "ship" and pending),
            "invalid ID or status",
        )
        _require(
            len(args) == 1 and isinstance(args[0], str) and bool(args[0]),
            "address required",
        )
        order["address"] = args[0]
        return {rid: order}
    _require("ledger" in order, "order required")
    ledger = order["ledger"]
    _, total, original = ledger[0]
    if verb == "cancel":
        _require(
            order["status"] == "pending"
            and len(args) == 1
            and args[0] in ("ordered by mistake", "no longer needed"),
            "invalid status or reason",
        )
        net = {}
        for kind, amount, method in ledger:
            net[method] = net.get(method, 0) + (
                amount if kind == "payment" else -amount
            )
        for method, amount in net.items():
            if amount <= 0:
                continue
            ledger.append(["refund", amount, method])
            if method == "gift":
                account["gift"] += amount
        order.update(status="cancelled", reason=args[0])
    else:
        _require(args and args[-1] in ("gift", "card"), "check payment method")
        method = args[-1]
        if verb == "pay":
            _require(
                len(args) == 1 and pending and len(ledger) == 1 and method != original,
                "invalid payment switch",
            )
            _require(
                method != "gift" or account["gift"] >= total,
                "insufficient gift balance",
            )
            ledger.extend([["payment", total, method], ["refund", total, original]])
            account["gift"] += total if original == "gift" else -total
        else:
            changing = verb == "change"
            _require(
                verb in ("change", "exchange", "return")
                and order["status"] == ("pending" if changing else "delivered"),
                "invalid operation or status",
            )
            _require(
                len(args) == (2 if verb == "return" else 3), "check argument count"
            )
            old = [args[0]] if changing else args[0]
            _require(
                isinstance(old, list)
                and old
                and Counter(old) <= Counter(order["items"]),
                "check item quantities",
            )
            if verb == "return":
                _require(method in ("gift", original), "return method not eligible")
                order.update(
                    status="return requested", returned=sorted(old), method=method
                )
            else:
                new = [args[1]] if changing else args[1]
                _require(
                    isinstance(new, list) and len(new) == len(old), "unpaired items"
                )
                price, diff = rows["catalog"], 0
                for a, b in zip(old, new):
                    _require(
                        b in price
                        and a[0] == b[0]
                        and (not changing or a != b)
                        and price[b][1],
                        "invalid substitute",
                    )
                    diff += price[b][0] - price[a][0]
                _require(
                    method != "gift" or diff <= account["gift"],
                    "insufficient gift balance",
                )
                if changing:
                    order["items"][order["items"].index(old[0])] = new[0]
                    order.update(status="pending (item modified)")
                    ledger.append(
                        ["payment" if diff > 0 else "refund", abs(diff), method]
                    )
                    if method == "gift":
                        account["gift"] -= diff
                else:
                    order.update(
                        status="exchange requested",
                        exchanged=sorted(old),
                        replacements=sorted(new),
                        method=method,
                        delta=diff,
                    )
    return {rid: order, "U" + key: account}
