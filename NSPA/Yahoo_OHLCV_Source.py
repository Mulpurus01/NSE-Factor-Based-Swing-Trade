from __future__ import annotations

import logging
import time

from dataclasses import dataclass, field
from datetime import datetime, time as dt_time
from pathlib import Path
from typing import Final
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT: Final = Path(__file__).resolve().parents[1]

DEFAULT_OHLCV_DIR: Final = (
    PROJECT_ROOT / "data" / "raw" / "Yahoo_OHLCV"
)

IST: Final = ZoneInfo("Asia/Kolkata")

MARKET_OPEN: Final = dt_time(9, 15)
MARKET_CLOSE: Final = dt_time(15, 30)

SESSION_MINUTES: Final = 375
MIN_ELAPSED_MINUTES: Final = 15

OHLCV_COLUMNS: Final = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Dividends",
    "Stock Splits",
]

PRICE_COLUMNS: Final = [
    "Open",
    "High",
    "Low",
    "Close",
]

INDEX_TICKERS: Final = frozenset({
    "^CNX200",
    "^NSEI",
    "^NSEMDCP50",
    "NIFTYMIDCAP150.NS",
})


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


# ============================================================
# 3. PIPELINE CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class PipelineConfig:

    period: str = "2y"
    interval: str = "1d"

    auto_adjust: bool = True
    live_updates: bool = True

    min_required_bars: int = 210

    quote_retries: int = 2
    quote_retry_delay: float = 1.5

    download_timeout: int = 30

    save_dir: Path = DEFAULT_OHLCV_DIR


# ============================================================
# 4. QUOTE CACHE
# ============================================================

@dataclass
class QuoteCache:

    quotes: dict[str, dict] = field(default_factory=dict)

    def get(self, ticker: str) -> dict | None:
        return self.quotes.get(ticker)

    def set(self, ticker: str, quote: dict) -> None:
        self.quotes[ticker] = quote


# ============================================================
# 5. MARKET TIMING
# ============================================================

def get_current_market_time() -> datetime:
    return datetime.now(IST)


def is_market_open(now: datetime) -> bool:

    return (
        now.weekday() < 5
        and MARKET_OPEN <= now.time() < MARKET_CLOSE
    )


def get_intraday_volume_scale_factor(
    now: datetime,
) -> float:

    if not is_market_open(now):
        return 1.0

    market_open = now.replace(
        hour=MARKET_OPEN.hour,
        minute=MARKET_OPEN.minute,
        second=0,
        microsecond=0,
    )

    elapsed = (
        now - market_open
    ).total_seconds() / 60

    elapsed = max(
        MIN_ELAPSED_MINUTES,
        min(SESSION_MINUTES, elapsed),
    )

    return SESSION_MINUTES / elapsed
# ============================================================
# 6. SYMBOL MANAGEMENT
# ============================================================

def normalize_symbols(
    symbols: list[str],
) -> list[str]:

    normalized = []

    for symbol in symbols:

        symbol = symbol.strip().upper()

        if not symbol:
            continue

        if not symbol.startswith("^") and not symbol.endswith(".NS"):
            symbol += ".NS"

        normalized.append(symbol)

    return list(
        dict.fromkeys(
            normalized + list(INDEX_TICKERS)
        )
    )


def is_index_ticker(ticker: str) -> bool:
    return ticker in INDEX_TICKERS


def get_output_filename(ticker: str) -> str:

    return (
        ticker.replace(".NS", "")
        .replace("^", "IDX_")
        + ".csv"
    )


# ============================================================
# 7. HISTORICAL DATA DOWNLOAD
# ============================================================

def download_market_data(
    tickers: list[str],
    config: PipelineConfig,
) -> pd.DataFrame:

    logger.info(
        "Downloading historical data for %d tickers",
        len(tickers),
    )

    start = time.perf_counter()

    raw_data = yf.download(
        tickers=tickers,
        period=config.period,
        interval=config.interval,
        auto_adjust=config.auto_adjust,
        actions=True,
        group_by="ticker",
        threads=True,
        progress=False,
        timeout=config.download_timeout,
    )

    logger.info(
        "Historical download completed in %.2f seconds",
        time.perf_counter() - start,
    )

    return raw_data


# ============================================================
# 8. TICKER DATA EXTRACTION
# ============================================================

def extract_ticker_data(
    raw_data: pd.DataFrame,
    ticker: str,
    total_tickers: int,
) -> pd.DataFrame:

    if raw_data is None or raw_data.empty:

        logger.warning(
            "%s | Historical download returned empty data",
            ticker,
        )

        return pd.DataFrame()

    if not isinstance(raw_data.columns, pd.MultiIndex):

        if total_tickers == 1:
            return raw_data.copy()

        logger.warning(
            "%s | Unexpected flat columns",
            ticker,
        )

        return pd.DataFrame()

    ticker_level = None

    for level in range(raw_data.columns.nlevels):

        if ticker in raw_data.columns.get_level_values(level):
            ticker_level = level
            break

    if ticker_level is None:

        logger.warning(
            "%s | Ticker not found in downloaded columns",
            ticker,
        )

        return pd.DataFrame()

    try:

        df = raw_data.xs(
            ticker,
            axis=1,
            level=ticker_level,
        ).copy()

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        return df

    except (KeyError, ValueError):

        logger.exception(
            "%s | Extraction failed",
            ticker,
        )

        return pd.DataFrame()

# ============================================================
# 9. LIVE QUOTE PROVIDER
# ============================================================

def fetch_live_quote(
    ticker: str,
    cache: QuoteCache,
    config: PipelineConfig,
) -> dict:

    cached_quote = cache.get(ticker)

    if cached_quote is not None:
        return cached_quote

    for attempt in range(config.quote_retries + 1):

        start = time.perf_counter()

        try:

            quote = yf.Ticker(ticker).info or {}

            elapsed = time.perf_counter() - start

            logger.info(
                "QUOTE | %-22s | %.2fs | Attempt %d",
                ticker,
                elapsed,
                attempt + 1,
            )

            if quote:

                cache.set(ticker, quote)
                return quote

            logger.warning(
                "%s | Empty quote received",
                ticker,
            )

        except Exception as exc:

            elapsed = time.perf_counter() - start

            logger.warning(
                "QUOTE FAILED | %s | %.2fs | Attempt %d | %s",
                ticker,
                elapsed,
                attempt + 1,
                exc,
            )

        if attempt < config.quote_retries:

            time.sleep(
                config.quote_retry_delay * (attempt + 1)
            )

    return {}


# ============================================================
# 10. LIVE BAR GENERATION
# ============================================================

def build_live_market_row(
    ticker: str,
    quote: dict,
    now: datetime,
    volume_scale: float,
) -> pd.DataFrame:

    if not quote:
        return pd.DataFrame()

    last_price = (
        quote.get("regularMarketPrice")
        or quote.get("currentPrice")
    )

    open_price = (
        quote.get("regularMarketOpen")
        or quote.get("open")
    )

    if last_price is None or open_price is None:
        return pd.DataFrame()

    day_high = (
        quote.get("regularMarketDayHigh")
        or quote.get("dayHigh")
        or last_price
    )

    day_low = (
        quote.get("regularMarketDayLow")
        or quote.get("dayLow")
        or last_price
    )

    raw_volume = (
        quote.get("regularMarketVolume")
        or quote.get("volume")
        or 0
    )

    try:

        last_price = float(last_price)
        open_price = float(open_price)
        day_high = float(day_high)
        day_low = float(day_low)
        raw_volume = float(raw_volume)

    except (TypeError, ValueError):

        return pd.DataFrame()

    # Do not project index volume.
    final_volume = (
        raw_volume
        if is_index_ticker(ticker)
        else raw_volume * volume_scale
    )

    today = pd.Timestamp(now.date())

    live_row = pd.DataFrame(
        {
            "Open": [open_price],
            "High": [day_high],
            "Low": [day_low],
            "Close": [last_price],
            "Volume": [final_volume],
            "Dividends": [0.0],
            "Stock Splits": [0.0],
        },
        index=[today],
    )

    live_row.index.name = "Date"

    return live_row


def patch_live_bar(
    ticker: str,
    df: pd.DataFrame,
    now: datetime,
    volume_scale: float,
    cache: QuoteCache,
    config: PipelineConfig,
) -> pd.DataFrame:

    quote = fetch_live_quote(
        ticker,
        cache,
        config,
    )

    if not quote:
        return df

    live_row = build_live_market_row(
        ticker,
        quote,
        now,
        volume_scale,
    )

    if live_row.empty:
        return df

    df = df[df.index.date != now.date()]

    return pd.concat(
        [df, live_row]
    ).sort_index()

# ============================================================
# 11. OHLCV VALIDATION
# ============================================================

def clean_ohlcv_data(
    df: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:

    if df.empty:

        logger.warning(
            "%s | No raw OHLCV data",
            ticker,
        )

        return pd.DataFrame()

    df = df.copy()

    for column in ("Dividends", "Stock Splits"):

        if column not in df.columns:
            df[column] = 0.0

    missing = set(OHLCV_COLUMNS) - set(df.columns)

    if missing:

        logger.warning(
            "%s | Missing columns: %s",
            ticker,
            sorted(missing),
        )

        return pd.DataFrame()

    df = df[OHLCV_COLUMNS]

    for column in OHLCV_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(
        subset=PRICE_COLUMNS
    )

    df = df[
        ~df.index.duplicated(keep="last")
    ].sort_index()

    df["Volume"] = (
        df["Volume"]
        .fillna(0)
        .astype("float64")
    )

    # Stocks require positive volume.
    # Indices can legitimately have zero volume.
    if not is_index_ticker(ticker):

        df = df[
            df["Volume"] > 0
        ].copy()

    return df


# ============================================================
# 12. DERIVED METRICS
# ============================================================

def calculate_derived_metrics(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    df["Daily_Return_Pct"] = (
        df["Close"].pct_change() * 100
    ).round(2)

    df["Turnover_Cr"] = (
        df["Close"] * df["Volume"] / 1e7
    ).round(2)

    df[PRICE_COLUMNS] = (
        df[PRICE_COLUMNS].round(2)
    )

    return df.rename(
        columns={
            "Stock Splits": "Stock_Splits"
        }
    )


# ============================================================
# 13. DATA STORAGE
# ============================================================

def save_ohlcv_data(
    ticker: str,
    df: pd.DataFrame,
    save_dir: Path,
) -> Path:

    save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        save_dir / get_output_filename(ticker)
    )

    temp_path = output_path.with_suffix(".tmp")

    df.to_csv(temp_path)

    temp_path.replace(output_path)

    return output_path

# ============================================================
# 14. SINGLE TICKER PROCESSING
# ============================================================

def process_ticker(
    ticker: str,
    raw_data: pd.DataFrame,
    total_tickers: int,
    now: datetime,
    volume_scale: float,
    cache: QuoteCache,
    config: PipelineConfig,
) -> pd.DataFrame | None:

    df = extract_ticker_data(
        raw_data,
        ticker,
        total_tickers,
    )

    df = clean_ohlcv_data(
        df,
        ticker,
    )

    if df.empty:

        logger.warning(
            "%s | No valid OHLCV data",
            ticker,
        )

        return None

    if config.live_updates and is_market_open(now):

        df = patch_live_bar(
            ticker=ticker,
            df=df,
            now=now,
            volume_scale=volume_scale,
            cache=cache,
            config=config,
        )

    # Minimum-bar validation applies only to stocks.
    if (
        len(df) < config.min_required_bars
        and not is_index_ticker(ticker)
    ):

        logger.warning(
            "%s | Only %d bars available; %d required",
            ticker,
            len(df),
            config.min_required_bars,
        )

        return None

    df = calculate_derived_metrics(df)

    save_ohlcv_data(
        ticker,
        df,
        config.save_dir,
    )

    logger.info(
        "[OK] %-22s | %4d bars | Latest: %s | Close: %.2f | Turnover: Rs %.2f Cr",
        ticker,
        len(df),
        df.index[-1].date(),
        df.iloc[-1]["Close"],
        df.iloc[-1]["Turnover_Cr"],
    )

    return df


# ============================================================
# 15. MAIN PIPELINE
# ============================================================

def fetch_strategy_ohlcv(
    symbols: list[str],
    config: PipelineConfig | None = None,
) -> dict[str, pd.DataFrame]:

    config = config or PipelineConfig()

    config.save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    now = get_current_market_time()

    market_open = is_market_open(now)

    volume_scale = (
        get_intraday_volume_scale_factor(now)
    )

    tickers = normalize_symbols(symbols)

    logger.info(
        "Saving OHLCV files to: %s",
        config.save_dir,
    )

    logger.info(
        "Run Time (IST): %s | Market Open: %s | Volume Scale: %.4fx",
        now.strftime("%Y-%m-%d %H:%M:%S"),
        market_open,
        volume_scale,
    )

    raw_data = download_market_data(
        tickers,
        config,
    )

    if raw_data.empty:

        logger.error(
            "Historical download returned no data."
        )

        return {}

    quote_cache = QuoteCache()

    validated_data = {}

    for ticker in tickers:

        try:

            result = process_ticker(
                ticker=ticker,
                raw_data=raw_data,
                total_tickers=len(tickers),
                now=now,
                volume_scale=volume_scale,
                cache=quote_cache,
                config=config,
            )

            if result is not None:
                validated_data[ticker] = result

        except Exception:

            logger.exception(
                "Failed processing ticker: %s",
                ticker,
            )

    logger.info(
        "PIPELINE COMPLETED | Successful: %d/%d | Cached quotes: %d",
        len(validated_data),
        len(tickers),
        len(quote_cache.quotes),
    )

    return validated_data


# ============================================================
# 16. EXECUTION
# ============================================================

if __name__ == "__main__":

    OVERLAP_SYMBOLS = [
        "MCX",
        "BSE",
        "CUMMINSIND",
        "SOLARINDS",
        "POWERINDIA",
        "ACUTAAS",
    ]

    config = PipelineConfig(
        period="2y",
        interval="1d",
        auto_adjust=True,
        live_updates=True,
        min_required_bars=210,
        quote_retries=2,
        quote_retry_delay=1.5,
    )

    market_data = fetch_strategy_ohlcv(
        symbols=OVERLAP_SYMBOLS,
        config=config,
    )

    print(
        f"\nSuccessfully processed {len(market_data)} tickers."
    )
