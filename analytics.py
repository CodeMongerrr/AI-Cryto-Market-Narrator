from __future__ import annotations
from dataclasses import dataclass
from collections import deque, defaultdict, Counter
from typing import Dict, List
import math
import time

@dataclass
class AnomalyEvent:
    kind: str                 # 'price_z', 'size_z', 'burst', 'liquidity_sweep', ...
    symbol: str
    score: float              # z-score or burst count or intensity
    price: float
    qty: float
    side: str
    ts: int                   # ms
    extras: Dict[str, float]

class _Series:
    def __init__(self, window_seconds: int):
        self.window_seconds = window_seconds
        self.samples: deque[tuple[float, float]] = deque()

    def add(self, ts_ms: int, value: float):
        now_s = ts_ms / 1000.0
        self.samples.append((now_s, value))
        cutoff = now_s - self.window_seconds
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()

    def values(self) -> List[float]:
        return [v for _, v in self.samples]

    def count(self) -> int:
        return len(self.samples)

    def mean_std(self) -> tuple[float, float]:
        vals = self.values()
        n = len(vals)
        if n == 0:
            return 0.0, 0.0
        mu = sum(vals) / n
        var = sum((x - mu) ** 2 for x in vals) / n
        return mu, math.sqrt(var)

class _EWMA:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.value = None

    def update(self, x: float) -> float:
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1 - self.alpha) * self.value
        return self.value

class _SymbolState:
    def __init__(self, window_seconds: int, ewma_alpha: float):
        self.prices = _Series(window_seconds)
        self.returns = _Series(window_seconds)
        self.sizes = _Series(window_seconds)
        self.ewma = _EWMA(ewma_alpha)
        self.last_price: float | None = None
        self.last_side: str | None = None
        self.trade_times = deque()  # for burst detection (secs)

    def update(self, ts_ms: int, price: float, qty: float, side: str):
        # price + returns
        self.prices.add(ts_ms, price)
        if self.last_price is not None and self.last_price > 0:
            r = (price - self.last_price) / self.last_price
            self.returns.add(ts_ms, r)
        self.last_price = price
        self.last_side = side
        # sizes
        self.sizes.add(ts_ms, qty)
        # ewma + spread
        ew = self.ewma.update(price)
        spread = price - ew if ew is not None else 0.0
        return ew, spread

class AnalyticsAndDetection:
    def __init__(
        self,
        window_seconds: int = 120,
        min_samples: int = 10,
        price_z_threshold: float = 2.0,
        size_z_threshold: float = 2.5,
        burst_threshold: int = 40,
        burst_seconds: int = 8,
        ewma_alpha: float = 0.2,
    ):
        self.state: Dict[str, _SymbolState] = defaultdict(lambda: _SymbolState(window_seconds, ewma_alpha))
        self.min_samples = min_samples
        self.price_z_th = price_z_threshold
        self.size_z_th = size_z_threshold
        self.burst_threshold = burst_threshold
        self.burst_seconds = burst_seconds

    def ingest_trade(self, trade: Dict) -> List[AnomalyEvent]:
        sym = trade["symbol"]
        price = float(trade["price"])
        qty = float(trade["qty"])
        side = trade["side"]
        ts = int(trade["ts"])

        st = self.state[sym]
        ew, spread = st.update(ts, price, qty, side)

        now_s = ts / 1000.0
        st.trade_times.append(now_s)
        cutoff = now_s - self.burst_seconds
        while st.trade_times and st.trade_times[0] < cutoff:
            st.trade_times.popleft()
        burst_count = len(st.trade_times)

        events: List[AnomalyEvent] = []

        # Core anomalies
        if st.returns.count() >= self.min_samples:
            mu_r, sd_r = st.returns.mean_std()
            z_r = 0.0 if sd_r == 0 else (st.returns.values()[-1] - mu_r) / sd_r
            if abs(z_r) >= self.price_z_th:
                events.append(AnomalyEvent(
                    kind="price_z",
                    symbol=sym, score=abs(z_r), price=price, qty=qty, side=side, ts=ts,
                    extras={"z_return": z_r, "spread": spread, "ewma": ew, "sd_return": sd_r}
                ))

            mu_s, sd_s = st.sizes.mean_std()
            z_s = 0.0 if sd_s == 0 else (st.sizes.values()[-1] - mu_s) / sd_s
            if abs(z_s) >= self.size_z_th:
                events.append(AnomalyEvent(
                    kind="size_z",
                    symbol=sym, score=abs(z_s), price=price, qty=qty, side=side, ts=ts,
                    extras={"z_size": z_s, "spread": spread, "ewma": ew, "sd_size": sd_s}
                ))

        if burst_count >= self.burst_threshold:
            events.append(AnomalyEvent(
                kind="burst",
                symbol=sym, score=float(burst_count), price=price, qty=qty, side=side, ts=ts,
                extras={"window_sec": self.burst_seconds, "spread": spread, "ewma": ew}
            ))

        # --- Higher-level trader signals ---
        # Liquidity sweep: large size + immediate reversal in returns
        if st.sizes.count() > 3:
            last_sizes = st.sizes.values()[-3:]
            if max(last_sizes) > 3 * (sum(last_sizes)/len(last_sizes)):
                # big trade relative to recent
                if len(st.returns.values()) >= 3:
                    r1, r2 = st.returns.values()[-2:]
                    if r1 * r2 < 0:  # sign flip
                        events.append(AnomalyEvent(
                            kind="liquidity_sweep",
                            symbol=sym, score=max(last_sizes), price=price, qty=qty, side=side, ts=ts,
                            extras={"spread": spread, "ewma": ew}
                        ))

        # Trend alert: check consistency of last 10 returns
        if len(st.returns.values()) >= 10:
            last10 = st.returns.values()[-10:]
            signs = [1 if r>0 else -1 for r in last10 if r!=0]
            if len(signs) >= 7:
                net = sum(signs)
                if abs(net) >= 7:
                    direction = "downtrend" if net < 0 else "uptrend"
                    events.append(AnomalyEvent(
                        kind="trend_alert",
                        symbol=sym, score=float(net), price=price, qty=qty, side=side, ts=ts,
                        extras={"direction": direction, "spread": spread, "ewma": ew}
                    ))

        # Volatility spike: std of returns vs historical median
        if st.returns.count() > 20:
            _, sd_r = st.returns.mean_std()
            # crude: compare vs ewma of std
            if sd_r > 2 * (0.0001 + abs(spread/price)):
                events.append(AnomalyEvent(
                    kind="volatility_spike",
                    symbol=sym, score=sd_r, price=price, qty=qty, side=side, ts=ts,
                    extras={"spread": spread, "ewma": ew}
                ))

        # Absorption: many trades same price, large sizes, but no move
        if st.prices.count() > 5:
            last5p = st.prices.values()[-5:]
            if max(last5p) - min(last5p) < price * 0.0005:  # <0.05%
                if sum(st.sizes.values()[-5:]) > 5 * (sum(st.sizes.values())/st.sizes.count()):
                    events.append(AnomalyEvent(
                        kind="absorption",
                        symbol=sym, score=sum(st.sizes.values()[-5:]), price=price, qty=qty, side=side, ts=ts,
                        extras={"spread": spread, "ewma": ew}
                    ))

        # Quiet market: low burst, tiny variance in size
        if st.sizes.count() > 20 and burst_count < self.burst_threshold/4:
            mu_s, sd_s = st.sizes.mean_std()
            if sd_s < 0.1 * mu_s:
                events.append(AnomalyEvent(
                    kind="quiet_market",
                    symbol=sym, score=sd_s, price=price, qty=qty, side=side, ts=ts,
                    extras={"spread": spread, "ewma": ew}
                ))

        return events