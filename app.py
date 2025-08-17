import asyncio
import os
from data_stream import BinanceTradeStream
from analytics import AnalyticsAndDetection, AnomalyEvent
from narrator import Narrator, Broadcaster, log
import dotenv
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

async def main():
    # --- Configs ---
    window_seconds = 120
    min_samples = 40
    price_z = 3.0
    size_z = 3.5
    burst_trades = 50
    burst_seconds = 10
    ewma_alpha = 0.2

    telegram_bot_token = dotenv.get_key(".env", "TELEGRAM_BOT_TOKEN")
    telegram_chat_id = dotenv.get_key(".env", "TELEGRAM_CHAT_ID")
    discord_webhook_url = dotenv.get_key(".env", "DISCORD_WEBHOOK_URL")

    stream = BinanceTradeStream(symbols=SYMBOLS)
    analytics = AnalyticsAndDetection(
        window_seconds=window_seconds,
        min_samples=min_samples,
        price_z_threshold=price_z,
        size_z_threshold=size_z,
        burst_threshold=burst_trades,
        burst_seconds=burst_seconds,
        ewma_alpha=ewma_alpha,
    )
    narrator = Narrator()
    log("INFO", "Starting Broadcast trade stream...")
    broadcaster = Broadcaster(
        telegram_bot_token=telegram_bot_token,
        telegram_chat_id=telegram_chat_id,
        discord_webhook_url=discord_webhook_url,
    )

    async with stream:
        async for trade in stream.trades():
            events: list[AnomalyEvent] = analytics.ingest_trade(trade)
            if not events:
                continue
            for ev in events:
                msg = narrator.to_text(ev)
                log("ALERT", msg)
                log("DEBUG", "sending to broadcaster...")
                await broadcaster.push(msg)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass