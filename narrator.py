import aiohttp
from analytics import AnomalyEvent

def log(level: str, message: str):
    """Clean single-line logs in terminal."""
    print(f"[{level}] {message}", flush=True)

class Narrator:
    def _fmt_num(self, x, digits=2):
        try:
            return f"{float(x):,.{digits}f}"
        except Exception:
            return str(x)

    def to_text(self, ev: AnomalyEvent) -> str:
        p = self._fmt_num(ev.price, 2)
        q = self._fmt_num(ev.qty, 4)
        spread = ev.extras.get("spread", 0.0)
        ewma = ev.extras.get("ewma", None)
        spread_txt = f" (Δ vs EWMA: {self._fmt_num(spread, 2)})" if ewma is not None else ""
        if ev.kind == "price_z":
            z = ev.extras.get("z_return", 0.0)
            dir_txt = "up" if z > 0 else "down"
            return f"{ev.symbol} price {dir_txt}, z={z:.2f}. Last {ev.side.upper()} {q} @ {p}{spread_txt}"
        elif ev.kind == "size_z":
            z = ev.extras.get("z_size", 0.0)
            return f"{ev.symbol} unusual size z={z:.2f}. Last {ev.side.upper()} {q} @ {p}{spread_txt}"
        elif ev.kind == "burst":
            cnt = int(ev.score)
            w = int(ev.extras.get("window_sec", 0))
            return f"{ev.symbol} burst {cnt} trades/{w}s. Latest {ev.side.upper()} {q} @ {p}{spread_txt}"
        else:
            return f"{ev.symbol} event {ev.kind}. {ev.side.upper()} {q} @ {p}{spread_txt}"

class Broadcaster:
    def __init__(self, telegram_bot_token=None, telegram_chat_id=None, discord_webhook_url=None):
        self.tg_token = telegram_bot_token
        self.tg_chat = telegram_chat_id
        self.discord = discord_webhook_url

    async def push(self, text: str):
        log("BROADCAST", f"Broadcasting: {text}")
        if self.tg_token and self.tg_chat:
            log("BROADCAST", f"→ Telegram: {text}")
            rl = f"https://api.telegram.org/bot{self.tg_token}/sendMessage"
            payload = {"chat_id": self.tg_chat, "text": text}
            log("DEBUG", f"Telegram payload: {payload}")
            async with aiohttp.ClientSession() as s:
                async with s.post(rl, json=payload, timeout=10) as r:
                    _ = await r.text()
        if self.discord:
            await self._push_discord(text)

    async def _push_telegram(self, text: str):
        log("BROADCAST", f"→ Telegram: {text}")
        url = f"https://api.telegram.org/bot{self.tg_token}/sendMessage"
        payload = {"chat_id": self.tg_chat, "text": text}
        async with aiohttp.ClientSession() as s:
            async with s.post(url, json=payload, timeout=10) as r:
                _ = await r.text()

    async def _push_discord(self, text: str):
        url = self.discord
        payload = {"content": text}
        async with aiohttp.ClientSession() as s:
            async with s.post(url, json=payload, timeout=10) as r:
                _ = await r.text()