import asyncio
import json
from typing import AsyncGenerator, Dict, List
import websockets
import contextlib

HYPER_WS = "wss://api.hyperliquid.xyz/ws"

class HyperliquidTradeStream:
    """
    Stream normalized trades from Hyperliquid.
    Normalized trade dict:
    {
      'symbol': 'BTC',
      'price': float,
      'qty': float,
      'side': 'buy' | 'sell',
      'ts': int (ms)
    }
    """
    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self._ws = None

    async def __aenter__(self):
        self._task = asyncio.create_task(self._run())
        self._q: asyncio.Queue = asyncio.Queue(maxsize=5000)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _run(self):
        subs = [
            {"method": "subscribe", "subscription": {"type": "trades", "coin": sym}}
            for sym in self.symbols
        ]
        backoff = 1
        while True:
            try:
                async with websockets.connect(HYPER_WS, ping_interval=15, ping_timeout=15) as ws:
                    # Subscribe all
                    for s in subs:
                        await ws.send(json.dumps(s))
                    backoff = 1
                    async for raw in ws:
                        msg = json.loads(raw)
                        if msg.get("channel") != "trades":
                            continue
                        for t in msg.get("data", []):
                            symbol = t["coin"]
                            price = float(t["px"])
                            qty = float(t["sz"])
                            side = "buy" if t["side"] == "A" else "sell"
                            ts = int(t["time"])
                            tr = {
                                "symbol": symbol,
                                "price": price,
                                "qty": qty,
                                "side": side,
                                "ts": ts,
                            }
                            try:
                                self._q.put_nowait(tr)
                            except asyncio.QueueFull:
                                _ = self._q.get_nowait()
                                await self._q.put(tr)
            except Exception:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    async def trades(self) -> AsyncGenerator[Dict, None]:
        while True:
            tr = await self._q.get()
            yield tr


class HyperliquidOrderBookStream:
    """
    Stream L2 order book snapshots from Hyperliquid.
    Normalized dict:
    {
      'symbol': 'BTC',
      'bids': [(price, size), ...],
      'asks': [(price, size), ...],
      'ts': int
    }
    """
    def __init__(self, symbols: List[str]):
        self.symbols = symbols

    async def __aenter__(self):
        self._task = asyncio.create_task(self._run())
        self._q: asyncio.Queue = asyncio.Queue(maxsize=2000)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _run(self):
        subs = [
            {"method": "subscribe", "subscription": {"type": "l2Book", "coin": sym}}
            for sym in self.symbols
        ]
        backoff = 1
        while True:
            try:
                async with websockets.connect(HYPER_WS, ping_interval=15, ping_timeout=15) as ws:
                    for s in subs:
                        await ws.send(json.dumps(s))
                    backoff = 1
                    async for raw in ws:
                        msg = json.loads(raw)
                        if msg.get("channel") != "l2Book":
                            continue
                        data = msg["data"]
                        bids = [(float(l["px"]), float(l["sz"])) for l in data["levels"][0]]
                        asks = [(float(l["px"]), float(l["sz"])) for l in data["levels"][1]]
                        ob = {
                            "symbol": data["coin"],
                            "bids": bids,
                            "asks": asks,
                            "ts": int(data["time"]),
                        }
                        try:
                            self._q.put_nowait(ob)
                        except asyncio.QueueFull:
                            _ = self._q.get_nowait()
                            await self._q.put(ob)
            except Exception:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    async def books(self) -> AsyncGenerator[Dict, None]:
        while True:
            ob = await self._q.get()
            yield ob