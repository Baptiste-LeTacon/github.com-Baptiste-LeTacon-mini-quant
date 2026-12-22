"""Limit order book with price-time priority matching.

An exchange keeps two queues of resting orders, bids (buy) and asks (sell). An
incoming order trades first against the best price, and at equal price against
the order that arrived first (FIFO). Whatever does not trade rests in the book
(limit order) or is discarded (market and IOC orders).

Data structures, and why::

    price level : doubly linked list of orders -> append, pop, cancel in O(1)
    order index : dict id -> order             -> find an order to cancel in O(1)
    best price  : heap of level prices         -> O(1) to read, O(log n) to update

Emptied levels are not searched for in the heap (that would be O(n)). They stay
there and are thrown away when they reach the top ("lazy deletion").

Prices are integers, counted in ticks. Floats would make "same price" ambiguous,
since 0.1 + 0.2 != 0.3.

Example::

    book = LimitOrderBook()
    maker = book.limit(Side.SELL, price=101, quantity=5)
    taker = book.limit(Side.BUY, price=102, quantity=8)
    taker.trades     # 5 units at 101: the resting order sets the price
    book.best_bid    # 102: the 3 units left now rest as a bid
"""

from __future__ import annotations

import heapq
import operator
import random
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import NamedTuple


class Side(IntEnum):
    """Order side. The value is the sign of the inventory change when filled."""

    BUY = 1
    SELL = -1


class Trade(NamedTuple):
    """One fill between a resting order (maker) and an incoming one (taker)."""

    price: int
    quantity: int
    maker_id: int
    taker_id: int
    taker_side: Side


@dataclass(slots=True)
class OrderReport:
    """What happened to a submitted order.

    ``filled + resting + discarded`` always equals the submitted quantity.
    """

    order_id: int
    trades: list[Trade] = field(default_factory=list)
    filled: int = 0
    resting: int = 0
    discarded: int = 0


@dataclass(frozen=True)
class DepthSnapshot:
    """Aggregated (price, quantity) levels on each side, best price first."""

    bids: list[tuple[int, int]]
    asks: list[tuple[int, int]]


class QueuePosition(NamedTuple):
    """What must trade or cancel at this price before the order gets filled."""

    orders_ahead: int
    volume_ahead: int


@dataclass(slots=True, eq=False)
class _Order:
    order_id: int
    side: Side
    price: int
    quantity: int
    prev: _Order | None = None
    next: _Order | None = None


class _Level:
    """FIFO queue of the orders at one price, as a doubly linked list.

    A dict or deque looks simpler, but a deque needs O(n) to remove from the
    middle, and reading the first key of a dict slows down after many deletions
    at the front.
    """

    __slots__ = ("head", "tail", "volume")

    def __init__(self) -> None:
        self.head: _Order | None = None
        self.tail: _Order | None = None
        self.volume = 0

    def append(self, order: _Order) -> None:
        order.prev = self.tail
        if self.tail is None:
            self.head = order
        else:
            self.tail.next = order
        self.tail = order
        self.volume += order.quantity

    def remove(self, order: _Order) -> None:
        if order.prev is None:
            self.head = order.next
        else:
            order.prev.next = order.next
        if order.next is None:
            self.tail = order.prev
        else:
            order.next.prev = order.prev
        self.volume -= order.quantity


class _BookSide:
    """All the levels of one side, with fast access to the best one."""

    __slots__ = ("_heap", "_in_heap", "levels", "sign")

    def __init__(self, side: Side) -> None:
        # heapq is a min-heap. Asks are stored as +price (lowest is best) and
        # bids as -price, so the best level is on top for both.
        self.sign = -int(side)
        self.levels: dict[int, _Level] = {}
        self._heap: list[int] = []
        # Prices present in the heap, so that a level which empties and refills
        # many times does not add a duplicate each time.
        self._in_heap: set[int] = set()

    def best(self) -> int | None:
        heap = self._heap
        while heap:
            price = self.sign * heap[0]
            if price in self.levels:
                return price
            heapq.heappop(heap)  # stale: this level emptied earlier
            self._in_heap.discard(price)
        return None

    def add(self, order: _Order) -> None:
        level = self.levels.get(order.price)
        if level is None:
            level = self.levels[order.price] = _Level()
            if order.price not in self._in_heap:
                heapq.heappush(self._heap, self.sign * order.price)
                self._in_heap.add(order.price)
        level.append(order)

    def remove(self, order: _Order) -> None:
        level = self.levels[order.price]
        level.remove(order)
        if level.head is None:
            del self.levels[order.price]

    def top(self, n: int | None) -> list[tuple[int, int]]:
        prices = sorted(self.levels, key=lambda p: self.sign * p)
        return [(p, self.levels[p].volume) for p in prices[:n]]


def _as_int(value: object, name: str) -> int:
    """Accept any integer type (numpy included), refuse floats."""
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None


class LimitOrderBook:
    """Single-asset matching engine. Order ids are assigned in arrival order."""

    def __init__(self) -> None:
        self._bids = _BookSide(Side.BUY)
        self._asks = _BookSide(Side.SELL)
        self._orders: dict[int, _Order] = {}
        self._next_id = 0

    # ------------------------------------------------------------ messages

    def limit(self, side: Side, price: int, quantity: int, ioc: bool = False) -> OrderReport:
        """Submit a limit order: trade at ``price`` or better, then rest.

        Args:
            side: Side.BUY or Side.SELL.
            price: worst acceptable price, in ticks.
            quantity: strictly positive number of units.
            ioc: "immediate or cancel", discard the unfilled part instead of
                leaving it in the book.

        Raises:
            ValueError: if the price or quantity is not an integer, or if the
                quantity is not positive.
        """
        return self._submit(side, _as_int(price, "price"), quantity, rest=not ioc)

    def market(self, side: Side, quantity: int) -> OrderReport:
        """Submit a market order: trade at any price, never rest."""
        return self._submit(side, None, quantity, rest=False)

    def cancel(self, order_id: int) -> int:
        """Remove a resting order and return the quantity cancelled.

        Returns 0 if the order is not in the book. This is not an error: in real
        markets an order is often filled while its cancel message is in flight.
        """
        order = self._orders.pop(order_id, None)
        if order is None:
            return 0
        self._book_side(order.side).remove(order)
        return order.quantity

    def _book_side(self, side: Side) -> _BookSide:
        return self._bids if side == Side.BUY else self._asks

    def _submit(self, side: Side, price: int | None, quantity: int, rest: bool) -> OrderReport:
        side = Side(side)
        quantity = _as_int(quantity, "quantity")
        if quantity <= 0:
            raise ValueError(f"quantity must be > 0, got {quantity}")

        report = OrderReport(self._next_id)
        self._next_id += 1
        remaining = quantity
        opposite = self._asks if side == Side.BUY else self._bids

        while remaining > 0:
            best = opposite.best()
            # A buyer accepts prices <= its limit, a seller prices >= its limit.
            # Multiplying by the side sign turns both into one inequality.
            if best is None or (price is not None and side * best > side * price):
                break
            level = opposite.levels[best]
            while remaining > 0 and level.head is not None:
                maker = level.head
                traded = min(remaining, maker.quantity)
                # The maker was there first, so the trade is at the maker's price.
                report.trades.append(Trade(best, traded, maker.order_id, report.order_id, side))
                remaining -= traded
                if traded == maker.quantity:
                    level.remove(maker)
                    del self._orders[maker.order_id]
                else:
                    # A partial fill keeps the maker's place in the queue.
                    maker.quantity -= traded
                    level.volume -= traded
            if level.head is None:
                del opposite.levels[best]

        report.filled = quantity - remaining
        if remaining > 0 and rest and price is not None:
            order = _Order(report.order_id, side, price, remaining)
            self._orders[order.order_id] = order
            self._book_side(side).add(order)
            report.resting = remaining
        else:
            report.discarded = remaining
        return report

    # --------------------------------------------------------- market data

    def __len__(self) -> int:
        """Number of resting orders."""
        return len(self._orders)

    def __contains__(self, order_id: int) -> bool:
        return order_id in self._orders

    @property
    def best_bid(self) -> int | None:
        """Highest buy price, or None if there is no bid."""
        return self._bids.best()

    @property
    def best_ask(self) -> int | None:
        """Lowest sell price, or None if there is no ask."""
        return self._asks.best()

    @property
    def spread(self) -> float:
        """best_ask - best_bid in ticks, NaN if a side is empty."""
        bid, ask = self.best_bid, self.best_ask
        return float("nan") if bid is None or ask is None else float(ask - bid)

    @property
    def mid(self) -> float:
        """(best_bid + best_ask) / 2, NaN if a side is empty."""
        bid, ask = self.best_bid, self.best_ask
        return float("nan") if bid is None or ask is None else (bid + ask) / 2.0

    @property
    def microprice(self) -> float:
        """Mid weighted by the volume at the *opposite* best quote.

        Formula::

            microprice = (bid * ask_volume + ask * bid_volume) / (bid_volume + ask_volume)

        Many buyers and few sellers push the next move up, so a large bid volume
        pulls the microprice towards the ask. This is the simple weighted mid;
        Stoikov (2018) builds a more refined "micro-price" on the same idea.
        """
        bid, ask = self.best_bid, self.best_ask
        if bid is None or ask is None:
            return float("nan")
        bid_volume = self._bids.levels[bid].volume
        ask_volume = self._asks.levels[ask].volume
        return (bid * ask_volume + ask * bid_volume) / (bid_volume + ask_volume)

    def imbalance(self, levels: int = 1) -> float:
        """(bid_volume - ask_volume) / (bid_volume + ask_volume) over the best levels.

        In [-1, 1]: +1 means only buyers. NaN if the book is empty.
        """
        snapshot = self.depth(levels)
        bid_volume = sum(q for _, q in snapshot.bids)
        ask_volume = sum(q for _, q in snapshot.asks)
        total = bid_volume + ask_volume
        return (bid_volume - ask_volume) / total if total else float("nan")

    def depth(self, levels: int | None = None) -> DepthSnapshot:
        """The best ``levels`` prices of each side with their total quantity.

        None returns the whole book.
        """
        if levels is not None and levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}")
        return DepthSnapshot(bids=self._bids.top(levels), asks=self._asks.top(levels))

    def queue_position(self, order_id: int) -> QueuePosition:
        """Orders and volume ahead of a resting order at the same price.

        Walks the queue, so it costs O(orders ahead).

        Raises:
            ValueError: if the order is not in the book.
        """
        order = self._orders.get(order_id)
        if order is None:
            raise ValueError(f"order {order_id} is not in the book")
        count = volume = 0
        ahead = order.prev
        while ahead is not None:
            count += 1
            volume += ahead.quantity
            ahead = ahead.prev
        return QueuePosition(count, volume)


def measure_throughput(n_messages: int = 100_000, seed: int = 0) -> float:
    """Messages processed per second on a random mix of orders.

    The mix is 50% limit orders, 40% cancels and 10% market orders. Messages are
    drawn before the clock starts, so only the matching engine is timed.
    """
    if n_messages < 1:
        raise ValueError(f"n_messages must be >= 1, got {n_messages}")
    rng = random.Random(seed)
    messages = []
    for i in range(n_messages):
        side = rng.choice((Side.BUY, Side.SELL))
        # Bids centred below 1000 and asks above, with some overlap so that a
        # part of the limit orders trades on arrival.
        price = 1000 - int(side) * rng.randint(-2, 20)
        messages.append((rng.random(), side, price, rng.randint(1, 10), rng.randrange(i + 1)))

    book = LimitOrderBook()
    start = time.perf_counter()
    for u, side, price, quantity, target in messages:
        if u < 0.5:
            book.limit(side, price, quantity)
        elif u < 0.9:
            book.cancel(target)  # may already be gone, as on a real venue
        else:
            book.market(side, quantity)
    return n_messages / (time.perf_counter() - start)
