import asyncio
import json
from typing import AsyncGenerator, Dict, List
import websockets

# Combine multiple streams: wss://stream.binance.com:9443/stream?streams=btcusdt@trade/ethusdt@trade/solusdt@trade
BINANCE_WS = "wss://stream.binance.com:9443/stream?streams="

def _build_stream_url(symbols: List[str]) -> str:
    parts = [f"{s.lower()}@trade" for s in symbols]
    return BINANCE_WS + "/".join(parts)

class BinanceTradeStream:
    """
    Yields normalized trade dicts:
    {
      'symbol': 'BTCUSDT',
      'price': float,
      'qty': float,
      'side': 'buy'|'sell',
      'ts': int (ms)
    }
    """
    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.url = _build_stream_url(symbols)
        self._ws = None

    async def __aenter__(self):
        self._task = asyncio.create_task(self._run())
        # Small buffer channel
        self._q: asyncio.Queue = asyncio.Queue(maxsize=5000)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _run(self):
        backoff = 1
        while True:
            try:
                async with websockets.connect(self.url, ping_interval=15, ping_timeout=15) as ws:
                    backoff = 1
                    async for raw in ws:
                        data = json.loads(raw)
                        # Binance combined stream payload: {'stream': 'btcusdt@trade', 'data': {...}}
                        t = data.get("data", {})
                        # Normalize fields
                        symbol = t.get("s")
                        price = float(t.get("p"))
                        qty = float(t.get("q"))
                        buyer_maker = t.get("m")  # True if buyer is the market maker => trade aggressor is 'sell'
                        side = "sell" if buyer_maker else "buy"
                        ts = int(t.get("T"))
                        tr = {"symbol": symbol, "price": price, "qty": qty, "side": side, "ts": ts}
                        try:
                            self._q.put_nowait(tr)
                        except asyncio.QueueFull:
                            # Drop oldest to avoid blocking
                            _ = self._q.get_nowait()
                            await self._q.put(tr)
            except Exception:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30)

    async def trades(self) -> AsyncGenerator[Dict, None]:
        while True:
            tr = await self._q.get()
            yield tr

import contextlib  # placed at end to avoid unused import warnings if not exiting early