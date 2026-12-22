"""The engine is checked against a slow matcher simple enough to be obviously right."""

import math
import random

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mini_quant.microstructure import LimitOrderBook, Side, measure_throughput

BUY, SELL = Side.BUY, Side.SELL


class NaiveBook:
    """Reference: a plain list in arrival order, fully scanned for each fill."""

    def __init__(self):
        self.orders = []  # [id, side, price, quantity]
        self.next_id = 0

    def submit(self, side, price, quantity, rest):
        taker, self.next_id = self.next_id, self.next_id + 1
        trades = []
        while quantity > 0:
            matches = [
                o
                for o in self.orders
                if o[1] != side
                and (price is None or (o[2] <= price if side == BUY else o[2] >= price))
            ]
            if not matches:
                break
            # Best price first, then oldest id.
            maker = min(matches, key=lambda o: (o[2] if side == BUY else -o[2], o[0]))
            traded = min(quantity, maker[3])
            trades.append((maker[2], traded, maker[0], taker, side))
            quantity -= traded
            maker[3] -= traded
            if maker[3] == 0:
                self.orders.remove(maker)
        if quantity > 0 and rest:
            self.orders.append([taker, side, price, quantity])
        return trades, quantity

    def cancel(self, order_id):
        for order in self.orders:
            if order[0] == order_id:
                self.orders.remove(order)
                return order[3]
        return 0

    def depth(self, side):
        volume = {}
        for _, s, price, quantity in self.orders:
            if s == side:
                volume[price] = volume.get(price, 0) + quantity
        return sorted(volume.items(), reverse=side == BUY)

    def ahead(self, order_id):
        _, side, price, _ = next(o for o in self.orders if o[0] == order_id)
        queue = [o for o in self.orders if o[1] == side and o[2] == price and o[0] < order_id]
        return len(queue), sum(o[3] for o in queue)


def replay_and_compare(messages):
    """Send the same messages to both books and compare everything after each one."""
    book, naive = LimitOrderBook(), NaiveBook()
    submitted = traded = cancelled = discarded = 0
    for kind, side, price, quantity, target in messages:
        if kind == "cancel":
            removed = book.cancel(target)
            assert removed == naive.cancel(target)
            cancelled += removed
        else:
            if kind == "market":
                report = book.market(side, quantity)
                expected, left = naive.submit(side, None, quantity, rest=False)
            else:
                report = book.limit(side, price, quantity, ioc=kind == "ioc")
                expected, left = naive.submit(side, price, quantity, rest=kind == "limit")
            assert [tuple(t) for t in report.trades] == expected
            assert report.filled + report.resting + report.discarded == quantity
            assert report.resting + report.discarded == left
            submitted += quantity
            traded += report.filled
            discarded += report.discarded

        depth = book.depth()
        assert depth.bids == naive.depth(BUY)
        assert depth.asks == naive.depth(SELL)
        assert book.best_bid == (depth.bids[0][0] if depth.bids else None)
        assert book.best_ask == (depth.asks[0][0] if depth.asks else None)
        if depth.bids and depth.asks:
            assert book.best_bid < book.best_ask  # never crossed nor locked
        assert len(book) == len(naive.orders)
        for order_id, *_ in naive.orders:
            assert tuple(book.queue_position(order_id)) == naive.ahead(order_id)

        # Conservation: a trade removes its quantity from both the taker and the maker.
        resting = sum(q for _, q in depth.bids + depth.asks)
        assert submitted == 2 * traded + cancelled + discarded + resting


# A narrow price range makes crossings, shared levels and partial fills frequent.
message = st.tuples(
    st.sampled_from(["limit", "limit", "limit", "ioc", "market", "cancel"]),
    st.sampled_from([BUY, SELL]),
    st.integers(-3, 3),
    st.integers(1, 6),
    st.integers(0, 40),
)


@settings(max_examples=150, deadline=None)
@given(st.lists(message, max_size=40))
def test_matches_naive_book_hypothesis(messages):
    replay_and_compare(messages)


@pytest.mark.parametrize("seed", range(3))
def test_matches_naive_book_long_sequence(seed):
    rng = random.Random(seed)
    messages = [
        (
            rng.choices(["limit", "ioc", "market", "cancel"], [55, 5, 10, 30])[0],
            rng.choice([BUY, SELL]),
            rng.randint(95, 105),
            rng.randint(1, 9),
            rng.randint(max(0, i - 60), i),
        )
        for i in range(700)
    ]
    replay_and_compare(messages)


def test_fifo_and_partial_fill_keeps_priority():
    book = LimitOrderBook()
    first = book.limit(SELL, 101, 5).order_id
    second = book.limit(SELL, 101, 5).order_id
    book.market(BUY, 2)
    assert book.queue_position(first) == (0, 0)
    assert book.queue_position(second) == (1, 3)
    trades = book.market(BUY, 4).trades
    assert [(t.maker_id, t.quantity) for t in trades] == [(first, 3), (second, 1)]


def test_better_price_wins_over_earlier_order_and_taker_gets_maker_price():
    book = LimitOrderBook()
    book.limit(SELL, 103, 1)
    cheap = book.limit(SELL, 101, 1).order_id
    (trade,) = book.limit(BUY, 105, 1).trades
    assert (trade.maker_id, trade.price, trade.taker_side) == (cheap, 101, BUY)


def test_cancel():
    book = LimitOrderBook()
    a, b, c = (book.limit(BUY, 99, q).order_id for q in (1, 2, 3))
    assert book.cancel(b) == 2  # middle of the queue
    assert book.queue_position(c) == (1, 1)
    assert book.cancel(b) == 0  # already gone
    assert book.cancel(a) == 1 and book.cancel(c) == 3
    assert book.best_bid is None and len(book) == 0


def test_ioc_and_market_never_rest():
    book = LimitOrderBook()
    book.limit(SELL, 101, 2)
    report = book.limit(BUY, 101, 5, ioc=True)
    assert (report.filled, report.resting, report.discarded) == (2, 0, 3)
    assert book.market(BUY, 4).discarded == 4
    assert len(book) == 0


def test_market_data_by_hand():
    book = LimitOrderBook()
    assert math.isnan(book.mid) and math.isnan(book.microprice) and math.isnan(book.imbalance())
    book.limit(BUY, 99, 30)
    book.limit(BUY, 98, 10)
    book.limit(SELL, 101, 10)
    assert (book.mid, book.spread) == (100.0, 2.0)
    # 30 bid against 10 offered: 3/4 of the way from the bid to the ask.
    assert book.microprice == pytest.approx(100.5)
    assert book.imbalance(1) == pytest.approx(20 / 40)
    assert book.imbalance(2) == pytest.approx(30 / 50)
    assert book.depth(1).bids == [(99, 30)]


def test_refilled_level_does_not_grow_the_heap():
    book = LimitOrderBook()
    book.limit(BUY, 100, 1)
    for _ in range(500):
        book.cancel(book.limit(BUY, 90, 1).order_id)
    assert len(book._bids._heap) == 2


def test_bad_input():
    book = LimitOrderBook()
    with pytest.raises(ValueError, match="integer"):
        book.limit(BUY, 100.5, 1)
    with pytest.raises(ValueError, match="> 0"):
        book.market(BUY, 0)
    with pytest.raises(ValueError, match="not in the book"):
        book.queue_position(7)
    with pytest.raises(ValueError):
        book.depth(0)
    assert book.limit(BUY, np.int64(100), np.int64(1)).resting == 1  # numpy ints are fine


def test_throughput_runs():
    # No speed threshold: it would only measure how busy the machine is.
    assert measure_throughput(2000) > 0
