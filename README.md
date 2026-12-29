# trading_bot

Asynchronous Python trading bot featuring position tracking, stop-loss automation, and API rate limiting.

## Overview

### `RateLimiter`
Ensures API calls remain within configured rate limits over a sliding window:
- `wait()` — suspends execution until the next request slot is available.

### `PositionTracker`
Manages trading positions and monitors order lifecycles (usable as an async context manager):
- `get_open_positions()` — returns open positions for a symbol.
- `monitor_order_status()` — polls order status until filled or canceled.
- `create_stop_loss_order()` — places a stop-loss order for a symbol.
- `update_position()` / `remove_position()` — updates tracked positions on fills or cancellations.
- `close_position()` — closes a position at market price.
- `get_filled_orders()` — lists filled orders for a symbol.
- `new_position()` / `start_monitoring()` — adds and monitors a new position asynchronously.
- `round_price()` — rounds prices to a specified precision.
- `cancel_open_orders()` — cancels all open orders for a symbol.

## Configuration

Set your database connection string via `DATABASE_URL` (defaults to a local SQLite file if unset):

```bash
export DATABASE_URL="sqlite:///trading_bot.db"
# Or PostgreSQL:
# export DATABASE_URL="postgresql://user:password@host:5432/dbname"
```

Never commit exchange API keys or database credentials to version control.

## License

MIT License — see [LICENSE](LICENSE) for details.
