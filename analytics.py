from __future__ import annotations
from dataclasses import dataclass
from collections import deque, defaultdict
from typing import Dict, List, Optional, Tuple
import math
import time

# -----------------------
# Core event structure
# -----------------------
@dataclass
class AnomalyEvent:
    kind: str                 # 'price_z','size_z','burst','liquidity_sweep','orderbook_imbalance', ...
    symbol: str
    score: float              # z-score or intensity
    price: float
    qty: float
    side: Optional[str]       # optional; we don't rely on it
    ts: int                   # ms
    extras: Dict[str, float]

# -----------------------
# Utility series + filters
# -----------------------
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

# -----------------------
# Order book tracking
# -----------------------
class _OrderBookState:
    """
    Keeps a rolling snapshot of top-N levels for bids/asks.
    Provides depth imbalance, wall detection, liquidity vacuum, and spoofing-lite (ephemeral walls).
    """
    def __init__(self, keep_levels: int = 20, spoof_window_s: int = 8, wall_z: float = 3.0):
        self.keep_levels = keep_levels
        self.bids: List[Tuple[float, float, int]] = []  # (px, sz, n)
        self.asks: List[Tuple[float, float, int]] = []
        self.last_mid: Optional[float] = None
        self.last_ts_ms: Optional[int] = None

        # for spoofing-lite: track large resting levels over time
        self.level_history: deque[Tuple[float, float, float]] = deque(maxlen=200)  # (ts_s, price, size)
        self.spoof_window_s = spoof_window_s
        self.wall_z = wall_z

    def update(self, ts_ms: int, bids: List[dict], asks: List[dict]):
        self.bids = [(float(l["px"]), float(l["sz"]), int(l.get("n", 0))) for l in bids[: self.keep_levels]]
        self.asks = [(float(l["px"]), float(l["sz"]), int(l.get("n", 0))) for l in asks[: self.keep_levels]]
        self.last_ts_ms = ts_ms

        bbo_bid = self.bids[0][0] if self.bids else None
        bbo_ask = self.asks[0][0] if self.asks else None
        if bbo_bid is not None and bbo_ask is not None:
            self.last_mid = (bbo_bid + bbo_ask) / 2.0

        now_s = ts_ms / 1000.0
        # record top-5 sizes for spoofing heuristics
        for lvl in self.bids[:5]:
            self.level_history.append((now_s, lvl[0], lvl[1]))
        for lvl in self.asks[:5]:
            self.level_history.append((now_s, lvl[0], lvl[1]))

    def _sum_depth(self, side: str, upto_levels: int = 10) -> float:
        lvls = self.bids if side == "bid" else self.asks
        return sum(sz for _, sz, _ in lvls[: upto_levels])

    def spread_bps(self) -> float:
        if not self.bids or not self.asks:
            return 0.0
        bid, ask = self.bids[0][0], self.asks[0][0]
        mid = (bid + ask) / 2.0
        return 0.0 if mid == 0 else (ask - bid) / mid * 1e4

    def depth_imbalance(self, levels: int = 10) -> float:
        bid_depth = self._sum_depth("bid", levels)
        ask_depth = self._sum_depth("ask", levels)
        denom = bid_depth + ask_depth
        if denom == 0:
            return 0.0
        return (bid_depth - ask_depth) / denom  # [-1, +1]

    def wall_scores(self, side: str, levels: int = 10) -> Tuple[float, Optional[float]]:
        lvls = self.bids if side == "bid" else self.asks
        sizes = [sz for _, sz, _ in lvls[:levels]]
        if len(sizes) < 3:
            return 0.0, None
        mu = sum(sizes) / len(sizes)
        var = sum((s - mu) ** 2 for s in sizes) / len(sizes)
        sd = math.sqrt(var)
        top_idx = max(range(min(levels, len(sizes))), key=lambda i: sizes[i])
        top_sz = sizes[top_idx]
        z = 0.0 if sd == 0 else (top_sz - mu) / sd
        top_px = lvls[top_idx][0] if lvls else None
        return z, top_px

    def liquidity_vacuum(self, levels: int = 15, gap_mult: float = 1.5) -> Tuple[bool, Optional[str], Optional[float]]:
        """
        Detect unusually thin ladder: a big price gap between adjacent levels or very low cumulative size within first N levels.
        Returns (flag, side, gap_size).
        """
        def gaps(side_lvls: List[Tuple[float,float,int]]) -> float:
            if len(side_lvls) < 3:
                return 0.0
            diffs = [abs(side_lvls[i][0] - side_lvls[i-1][0]) for i in range(1, min(levels, len(side_lvls)))]
            if not diffs:
                return 0.0
            mu = sum(diffs) / len(diffs)
            max_gap = max(diffs)
            return 0.0 if mu == 0 else max_gap / mu

        bid_gap_ratio = gaps(self.bids)
        ask_gap_ratio = gaps(self.asks)

        if bid_gap_ratio >= gap_mult:
            return True, "bid", bid_gap_ratio
        if ask_gap_ratio >= gap_mult:
            return True, "ask", ask_gap_ratio
        return False, None, None

    def spoofing_lite(self) -> Tuple[bool, Optional[str]]:
        """
        Heuristic: large top-level size appears and disappears within a very short window without price trading through.
        Without full per-level deltas, we approximate by variance collapse in top-5 sizes within window.
        """
        if not self.level_history:
            return False, None
        now_s = self.level_history[-1][0]
        window = [sz for (ts, _px, sz) in self.level_history if now_s - ts <= self.spoof_window_s]
        if len(window) < 6:
            return False, None
        mu = sum(window) / len(window)
        var = sum((x - mu) ** 2 for x in window) / len(window)
        # if variance is high but current top-1 size fell >60% vs max in window, flag spoof fade
        max_sz = max(window)
        cur_top = 0.0
        # derive current top size
        if self.bids and self.asks:
            cur_top = max(self.bids[0][1], self.asks[0][1])
        if max_sz > 0 and cur_top / max_sz < 0.4 and var > (mu * 0.5) ** 2:
            side = "bid" if (self.bids and self.bids[0][1] < self.asks[0][1]) else "ask"
            return True, side
        return False, None

# -----------------------
# 1h candles + FVG
# -----------------------
class _HTFCandles:
    def __init__(self, interval: str = "1h", ema_alpha: float = 2/(20+1)):  # 20-period EMA by default
        self.interval = interval
        self.candles: deque[dict] = deque(maxlen=500)  # store recent HTF candles
        self.ema: Optional[float] = None
        self.ema_alpha = ema_alpha
        self.last_direction: Optional[str] = None  # "up" | "down" | "chop"

    def add(self, candle: dict):
        # candle keys: open, close, high, low, volume, ts_open, ts_close, symbol
        self.candles.append(candle)
        price = candle["close"]
        self.ema = price if self.ema is None else (self.ema_alpha * price + (1 - self.ema_alpha) * self.ema)
        self.last_direction = self._direction()

    def _direction(self) -> str:
        if len(self.candles) < 5 or self.ema is None:
            return "chop"
        closes = [c["close"] for c in list(self.candles)[-5:]]
        slope = closes[-1] - closes[0]
        if abs(slope) < 0.25 * (sum(abs(closes[i]-closes[i-1]) for i in range(1,5)) / 4 + 1e-8):
            return "chop"
        return "up" if slope > 0 else "down"

    def fvg_zones(self) -> List[Tuple[str, float, float, int]]:
        """
        Simple 3-candle FVG detection:
        - Bullish FVG if candle[i].high < candle[i+2].low
        - Bearish FVG if candle[i].low > candle[i+2].high
        Returns list of tuples: (type, lower, upper, ts_close_of_mid)
        """
        out = []
        cs = list(self.candles)
        for i in range(len(cs) - 2):
            c0, c1, c2 = cs[i], cs[i+1], cs[i+2]
            # bullish gap
            if c0["high"] < c2["low"]:
                out.append(("bull", c0["high"], c2["low"], c1["ts_close"]))
            # bearish gap
            if c0["low"] > c2["high"]:
                out.append(("bear", c2["high"], c0["low"], c1["ts_close"]))
        return out

# -----------------------
# Per-symbol state
# -----------------------
class _SymbolState:
    def __init__(self, window_seconds: int, ewma_alpha: float):
        self.prices = _Series(window_seconds)
        self.returns = _Series(window_seconds)
        self.sizes = _Series(window_seconds)
        self.ewma = _EWMA(ewma_alpha)
        self.last_price: float | None = None
        self.trade_times = deque()  # for burst detection (secs)
        self.orderbook = _OrderBookState()
        self.htf = _HTFCandles()

    def update_trade(self, ts_ms: int, price: float, qty: float):
        self.prices.add(ts_ms, price)
        if self.last_price is not None and self.last_price > 0:
            r = (price - self.last_price) / self.last_price
            self.returns.add(ts_ms, r)
        self.last_price = price
        self.sizes.add(ts_ms, qty)
        ew = self.ewma.update(price)
        spread = price - ew if ew is not None else 0.0
        # burst book-keeping
        now_s = ts_ms / 1000.0
        self.trade_times.append(now_s)
        return ew, spread

# -----------------------
# Rate limiter (anti-spam)
# -----------------------
class RateLimiter:
    def __init__(self, cooldown_s: float = 15.0):
        self.cooldown_s = cooldown_s
        self.last_emit: Dict[Tuple[str,str], float] = {}  # (symbol, kind) -> ts_s

    def allow(self, symbol: str, kind: str, now_ms: int) -> bool:
        now_s = now_ms / 1000.0
        key = (symbol, kind)
        last = self.last_emit.get(key, 0.0)
        if now_s - last >= self.cooldown_s:
            self.last_emit[key] = now_s
            return True
        return False

# -----------------------
# Formatter
# -----------------------
class MessageFormatter:
    @staticmethod
    def format(ev: AnomalyEvent) -> str:
        s = ev.symbol
        p = ev.price
        k = ev.kind
        x = ev.extras

        if k == "price_z":
            return f"⚠️ {s} price z-move: |z|={ev.score:.2f} near {p:.2f}"
        if k == "size_z":
            return f"💥 {s} unusual trade size: z={ev.score:.2f} at {p:.2f}"
        if k == "burst":
            return f"📈 {s} trade burst: {int(ev.score)} trades in {int(x.get('window_sec',0))}s near {p:.2f}"
        if k == "liquidity_sweep":
            return f"📉 {s} liquidity sweep near {p:.2f} — rapid reversal"
        if k == "trend_alert":
            return f"🧭 {s} {x.get('direction','trend')} signal (net={ev.score:.0f}) around {p:.2f}"
        if k == "volatility_spike":
            return f"🌪️ {s} volatility spike (σ={ev.score:.5f}) near {p:.2f}"
        if k == "absorption":
            return f"🧱 {s} absorption — heavy prints but price pinned ~{p:.2f}"
        if k == "quiet_market":
            return f"⚖️ {s} quiet market — low activity around {p:.2f}"
        if k == "orderbook_imbalance":
            return f"⚖️ {s} depth imbalance {x.get('imbalance',0):+.2f} (spread {x.get('spread_bps',0):.1f} bps)"
        if k == "liquidity_vacuum":
            side = x.get("side","")
            return f"🕳️ {s} liquidity vacuum on {side} side (gap×={x.get('gap_ratio',0):.2f})"
        if k == "wall_detected":
            side = x.get("side","")
            lvl = x.get("level_px", 0.0)
            return f"🚧 {s} {side} wall at {lvl:.2f} (z≈{ev.score:.1f})"
        if k == "spoofing_lite":
            side = x.get("side","")
            return f"🎭 {s} possible spoof fade on {side} side"
        if k == "htf_trend":
            return f"🕐 {s} 1h trend: {x.get('direction','chop')} (EMA~{x.get('ema',0):.2f})"
        if k == "fvg":
            t = x.get("type","")
            lo = x.get("low",0.0); hi = x.get("high",0.0)
            return f"🧩 {s} {t} FVG {lo:.2f}–{hi:.2f} on 1h"
        return f"{s} {k} @ {p:.2f}"

# -----------------------
# Main engine
# -----------------------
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

        # orderbook thresholds
        ob_levels: int = 10,
        imbalance_abs: float = 0.35,       # |imbalance| >= this → event
        wall_z_threshold: float = 3.0,
        vacuum_gap_mult: float = 1.7,

        # spam control
        cooldown_s: float = 20.0,
    ):
        self.state: Dict[str, _SymbolState] = defaultdict(lambda: _SymbolState(window_seconds, ewma_alpha))
        self.min_samples = min_samples
        self.price_z_th = price_z_threshold
        self.size_z_th = size_z_threshold
        self.burst_threshold = burst_threshold
        self.burst_seconds = burst_seconds

        self.ob_levels = ob_levels
        self.imbalance_abs = imbalance_abs
        self.wall_z_threshold = wall_z_threshold
        self.vacuum_gap_mult = vacuum_gap_mult

        self.rate = RateLimiter(cooldown_s=cooldown_s)

    # ---------- Trades ----------
    def ingest_trade(self, trade: Dict) -> List[AnomalyEvent]:
        """
        trade = {"symbol": str, "price": float, "qty": float, "ts": int, "side": Optional[str]}
        """
        sym = trade["symbol"]
        price = float(trade["price"])
        qty = float(trade["qty"])
        side = trade.get("side")
        ts = int(trade["ts"])

        st = self.state[sym]
        ew, spread = st.update_trade(ts, price, qty)

        now_s = ts / 1000.0
        # burst housekeeping (already appended)
        cutoff = now_s - self.burst_seconds
        while st.trade_times and st.trade_times[0] < cutoff:
            st.trade_times.popleft()
        burst_count = len(st.trade_times)

        events: List[AnomalyEvent] = []

        # Core anomalies
        if st.returns.count() >= self.min_samples:
            mu_r, sd_r = st.returns.mean_std()
            r_last = st.returns.values()[-1] if st.returns.values() else 0.0
            z_r = 0.0 if sd_r == 0 else (r_last - mu_r) / sd_r
            if abs(z_r) >= self.price_z_th and self.rate.allow(sym, "price_z", ts):
                events.append(AnomalyEvent(
                    kind="price_z",
                    symbol=sym, score=abs(z_r), price=price, qty=qty, side=side, ts=ts,
                    extras={"z_return": z_r, "spread": spread, "ewma": ew, "sd_return": sd_r}
                ))

            mu_s, sd_s = st.sizes.mean_std()
            s_last = st.sizes.values()[-1] if st.sizes.values() else 0.0
            z_s = 0.0 if sd_s == 0 else (s_last - mu_s) / sd_s
            if abs(z_s) >= self.size_z_th and self.rate.allow(sym, "size_z", ts):
                events.append(AnomalyEvent(
                    kind="size_z",
                    symbol=sym, score=abs(z_s), price=price, qty=qty, side=side, ts=ts,
                    extras={"z_size": z_s, "spread": spread, "ewma": ew, "sd_size": sd_s}
                ))

        if burst_count >= self.burst_threshold and self.rate.allow(sym, "burst", ts):
            events.append(AnomalyEvent(
                kind="burst",
                symbol=sym, score=float(burst_count), price=price, qty=qty, side=side, ts=ts,
                extras={"window_sec": self.burst_seconds, "spread": spread, "ewma": ew}
            ))

        # Liquidity sweep: large size + reversal in returns
        if st.sizes.count() > 3 and st.returns.count() >= 3:
            last_sizes = st.sizes.values()[-3:]
            if max(last_sizes) > 3 * (sum(last_sizes)/len(last_sizes)):
                r1, r2 = st.returns.values()[-2:]
                if r1 * r2 < 0 and self.rate.allow(sym, "liquidity_sweep", ts):
                    events.append(AnomalyEvent(
                        kind="liquidity_sweep",
                        symbol=sym, score=max(last_sizes), price=price, qty=qty, side=side, ts=ts,
                        extras={"spread": spread, "ewma": ew}
                    ))

        # Trend alert: consistency of last 10 returns
        if st.returns.count() >= 10:
            last10 = st.returns.values()[-10:]
            signs = [1 if r > 0 else -1 for r in last10 if r != 0]
            if len(signs) >= 7:
                net = sum(signs)
                if abs(net) >= 7 and self.rate.allow(sym, "trend_alert", ts):
                    direction = "downtrend" if net < 0 else "uptrend"
                    events.append(AnomalyEvent(
                        kind="trend_alert",
                        symbol=sym, score=float(net), price=price, qty=qty, side=side, ts=ts,
                        extras={"direction": direction, "spread": spread, "ewma": ew}
                    ))

        # Volatility spike
        if st.returns.count() > 20:
            _, sd_r = st.returns.mean_std()
            if sd_r > 2 * (0.0001 + abs(spread / max(price, 1e-9))) and self.rate.allow(sym, "volatility_spike", ts):
                events.append(AnomalyEvent(
                    kind="volatility_spike",
                    symbol=sym, score=sd_r, price=price, qty=qty, side=side, ts=ts,
                    extras={"spread": spread, "ewma": ew}
                ))

        # Absorption
        if st.prices.count() > 5:
            last5p = st.prices.values()[-5:]
            if max(last5p) - min(last5p) < price * 0.0005:  # < 0.05%
                if st.sizes.count() >= 5:
                    recent_sz = sum(st.sizes.values()[-5:])
                    mu_s, _ = st.sizes.mean_std()
                    if recent_sz > 5 * mu_s and self.rate.allow(sym, "absorption", ts):
                        events.append(AnomalyEvent(
                            kind="absorption",
                            symbol=sym, score=recent_sz, price=price, qty=qty, side=side, ts=ts,
                            extras={"spread": spread, "ewma": ew}
                        ))

        # Quiet market
        if st.sizes.count() > 20 and burst_count < self.burst_threshold / 4:
            mu_s, sd_s = st.sizes.mean_std()
            if mu_s > 0 and sd_s < 0.1 * mu_s and self.rate.allow(sym, "quiet_market", ts):
                events.append(AnomalyEvent(
                    kind="quiet_market",
                    symbol=sym, score=sd_s, price=price, qty=qty, side=side, ts=ts,
                    extras={"spread": spread, "ewma": ew}
                ))

        return events

    # ---------- Order book ----------
    def ingest_orderbook(self, ob: Dict) -> List[AnomalyEvent]:
        """
        ob = {
          "symbol": str, "ts": int,
          "bids": [{"price": float, "size": float, "orders": int}, ...],
          "asks": [{"price": float, "size": float, "orders": int}, ...],
        }
        """
        sym = ob["symbol"]
        ts = int(ob["ts"])
        bids = ob["bids"]; asks = ob["asks"]

        st = self.state[sym]
        st.orderbook.update(ts, bids, asks)

        events: List[AnomalyEvent] = []

        # depth imbalance
        imb = st.orderbook.depth_imbalance(self.ob_levels)
        spr_bps = st.orderbook.spread_bps()
        price_ref = st.orderbook.last_mid or (bids[0]["price"] if bids else (asks[0]["price"] if asks else 0.0))
        if abs(imb) >= self.imbalance_abs and self.rate.allow(sym, "orderbook_imbalance", ts):
            events.append(AnomalyEvent(
                kind="orderbook_imbalance",
                symbol=sym, score=abs(imb), price=price_ref, qty=0.0, side=None, ts=ts,
                extras={"imbalance": imb, "spread_bps": spr_bps}
            ))

        # liquidity vacuum
        vac, side, gap_ratio = st.orderbook.liquidity_vacuum(levels=max(self.ob_levels, 12), gap_mult=self.vacuum_gap_mult)
        if vac and self.rate.allow(sym, "liquidity_vacuum", ts):
            events.append(AnomalyEvent(
                kind="liquidity_vacuum",
                symbol=sym, score=float(gap_ratio or 0.0), price=price_ref, qty=0.0, side=None, ts=ts,
                extras={"side": side or "", "gap_ratio": float(gap_ratio or 0.0)}
            ))

        # wall detection
        for side_name in ("bid", "ask"):
            z, px = st.orderbook.wall_scores(side_name, self.ob_levels)
            if z >= self.wall_z_threshold and px and self.rate.allow(sym, f"wall_{side_name}", ts):
                events.append(AnomalyEvent(
                    kind="wall_detected",
                    symbol=sym, score=float(z), price=price_ref, qty=0.0, side=None, ts=ts,
                    extras={"side": side_name, "level_px": float(px)}
                ))

        # spoofing-lite
        spf, spf_side = st.orderbook.spoofing_lite()
        if spf and self.rate.allow(sym, "spoofing_lite", ts):
            events.append(AnomalyEvent(
                kind="spoofing_lite",
                symbol=sym, score=1.0, price=price_ref, qty=0.0, side=None, ts=ts,
                extras={"side": spf_side or ""}
            ))

        return events

    # ---------- Candles (1h) ----------
    def ingest_candle(self, c: Dict) -> List[AnomalyEvent]:
        """
        c = {"symbol": str,"interval":"1h","open":float,"close":float,"high":float,"low":float,
             "volume":float,"ts_open":int,"ts_close":int}
        """
        sym = c["symbol"]
        st = self.state[sym]
        st.htf.add(c)

        events: List[AnomalyEvent] = []
        ts = c["ts_close"]
        price = c["close"]

        # trend status
        direction = st.htf.last_direction or "chop"
        if self.rate.allow(sym, "htf_trend", ts):
            events.append(AnomalyEvent(
                kind="htf_trend",
                symbol=sym, score=1.0, price=price, qty=0.0, side=None, ts=ts,
                extras={"direction": direction, "ema": float(st.htf.ema or price)}
            ))

        # FVG zones (emit only newest, rate-limited)
        fvg = st.htf.fvg_zones()
        if fvg:
            t, lo, hi, mid_ts = fvg[-1]
            if self.rate.allow(sym, "fvg", ts):
                events.append(AnomalyEvent(
                    kind="fvg",
                    symbol=sym, score=1.0, price=price, qty=0.0, side=None, ts=ts,
                    extras={"type": t, "low": float(lo), "high": float(hi), "mid_ts": float(mid_ts)}
                ))

        return events