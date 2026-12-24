from datetime import datetime, time as dt_time, timedelta
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo
from dotenv import load_dotenv
from kiteconnect import KiteConnect
import pandas as pd

# Resolves to project root (adjust .parents[2] if nested inside src/data_ingestion/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OHLCV_DIR = PROJECT_ROOT / "data" / "raw" / "Zerodha_OHLCV"
INSTRUMENT_CACHE = PROJECT_ROOT / "data" / "raw" / "kite_nse_instruments.csv"
IST = ZoneInfo("Asia/Kolkata")

# Load secrets safely from project root .env
load_dotenv(PROJECT_ROOT / ".env")

def get_kite_credentials() -> tuple[str, str]:
  """Safely retrieves Zerodha Kite Connect credentials from environment variables."""
  api_key = os.getenv("KITE_API_KEY")
  access_token = os.getenv("KITE_ACCESS_TOKEN")

  if not api_key or not access_token:
    raise EnvironmentError(
        "Missing KITE_API_KEY or KITE_ACCESS_TOKEN. Ensure they are set in"
        f" {PROJECT_ROOT / '.env'}"
    )
  return api_key, access_token

def get_intraday_volume_scale_factor(now_ist: datetime) -> float:
  """
    Computes dynamic 375-min full-session volume projection factor for NSE hours.
    - Returns 1.0 outside regular market hours (9:15 AM - 3:30 PM IST) or on weekends.
    - At 3:15 PM IST (360 mins elapsed), returns exact 375.0 / 360.0 (1.0417x).
    - Clamps minimum elapsed time to 15 mins to avoid opening spike distortion.
    """
  if now_ist.weekday() >= 5:
    return 1.0
  if not (dt_time(9, 15) <= now_ist.time() < dt_time(15, 30)):
    return 1.0

  market_open_dt = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
  elapsed_minutes = (now_ist - market_open_dt).total_seconds() / 60.0
  clamped_minutes = max(15.0, min(375.0, elapsed_minutes))
  return 375.0 / clamped_minutes

def load_kite_instrument_map(
    kite: KiteConnect, symbols: list[str]
) -> dict[str, dict]:
  """
    Downloads and caches Kite's NSE instrument master (24h TTL) and maps NSE
    equity symbols plus NIFTY 50 & NIFTY 200 indices to Kite instrument tokens.
    """
  if (
      not INSTRUMENT_CACHE.exists()
      or (time.time() - INSTRUMENT_CACHE.stat().st_mtime) > 86400
  ):
    INSTRUMENT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    instruments = kite.instruments("NSE")
    inst_df = pd.DataFrame(instruments)
    inst_df.to_csv(INSTRUMENT_CACHE, index=False)
  else:
    inst_df = pd.read_csv(INSTRUMENT_CACHE, low_memory=False)

  # Map NSE Equities (segment == 'NSE', instrument_type == 'EQ')
  eq_df = inst_df[
      (inst_df["segment"] == "NSE") & (inst_df["instrument_type"] == "EQ")
  ]

  mapping = {}
  for sym in symbols:
    clean_sym = sym.strip().upper().replace(".NS", "")
    match = eq_df[eq_df["tradingsymbol"] == clean_sym]
    if not match.empty:
      mapping[clean_sym] = {
          "instrument_token": int(match.iloc[0]["instrument_token"]),
          "quote_key": f"NSE:{clean_sym}",
          "is_index": False,
      }
    else:
      print(f"[WARN] Symbol '{clean_sym}' not found in Kite NSE EQ master.")

  # Map NIFTY 50 & NIFTY 200 indices (segment == 'INDICES')
  idx_df = inst_df[inst_df["segment"] == "INDICES"]
  for idx_alias, kite_idx_symbol in [
      ("IDX_NSEI", "NIFTY 50"),
      ("IDX_CNX200", "NIFTY 200"),
  ]:
    idx_match = idx_df[
        idx_df["tradingsymbol"].str.upper() == kite_idx_symbol.upper()
    ]
    if not idx_match.empty:
      mapping[idx_alias] = {
          "instrument_token": int(idx_match.iloc[0]["instrument_token"]),
          "quote_key": f"NSE:{kite_idx_symbol}",
          "is_index": True,
      }
    else:
      print(f"[WARN] Index '{kite_idx_symbol}' not found in Kite INDICES.")

  return mapping

def fetch_kite_strategy_ohlcv(
    symbols: list[str],
    api_key: str | None = None,
    access_token: str | None = None,
    lookback_days: int = 730,
    save_dir: Path = DEFAULT_OHLCV_DIR,
    descending: bool = True,
) -> dict[str, pd.DataFrame]:
  """
    Fetches 2-year historical daily OHLCV + live intraday quotes via Zerodha Kite Connect,
    computes derived turnover/return metrics, and saves sorted CSVs.
    """
  if not api_key or not access_token:
    api_key, access_token = get_kite_credentials()

  save_dir.mkdir(parents=True, exist_ok=True)
  kite = KiteConnect(api_key=api_key)
  kite.set_access_token(access_token)

  now_ist = datetime.now(IST)
  is_market_open = now_ist.weekday() < 5 and (
      dt_time(9, 15) <= now_ist.time() <= dt_time(15, 30)
  )
  vol_scale = get_intraday_volume_scale_factor(now_ist)

  print(f"Saving Zerodha Kite OHLCV files to: {save_dir}")
  print(
      f"Run Time (IST): {now_ist.strftime('%Y-%m-%d %H:%M:%S')} | Live Market:"
      f" {is_market_open} | Volume Scale: {vol_scale:.4f}x\n"
  )

  # 1. Resolve symbols & benchmark indices to Kite instrument tokens
  inst_map = load_kite_instrument_map(kite, symbols)

  from_dt = now_ist - timedelta(days=lookback_days)
  to_dt = now_ist

  # 2. Batch-fetch real-time quotes in 1 single API call during market hours (up to 500 keys)
  live_quotes = {}
  if is_market_open and inst_map:
    quote_keys = [meta["quote_key"] for meta in inst_map.values()]
    live_quotes = kite.quote(quote_keys)

  validated_data = {}

  # 3. Fetch historical daily candles (Kite rate limit: 3 requests/sec)
  for label, meta in inst_map.items():
    token = meta["instrument_token"]
    quote_key = meta["quote_key"]
    is_index = meta["is_index"]

    try:
      records = kite.historical_data(
          instrument_token=token,
          from_date=from_dt,
          to_date=to_dt,
          interval="day",
      )

      if not records:
        raise ValueError("Empty historical candle list returned by Kite.")

      df = pd.DataFrame(records)
      df["Date"] = (
          pd.to_datetime(df["date"])
          .dt.tz_convert(IST)
          .dt.normalize()
          .dt.tz_localize(None)
      )
      df = df.rename(
          columns={
              "open": "Open",
              "high": "High",
              "low": "Low",
              "close": "Close",
              "volume": "Volume",
          }
      )
      df = df[["Date", "Open", "High", "Low", "Close", "Volume"]].set_index(
          "Date"
      )

      # Sort ascending first for chronological validation & return calculations
      df = df[~df.index.duplicated(keep="last")].sort_index(ascending=True)
      df["Volume"] = df["Volume"].astype("float64")

      if not is_index:
        df = df[df["Volume"] > 0].copy()

      # 4. Patch today's live intraday bar from batch kite.quote()
      if is_market_open and quote_key in live_quotes:
        q = live_quotes[quote_key]
        ohlc = q.get("ohlc", {})
        ltp = q.get("last_price")
        raw_vol = float(q.get("volume", 0))

        if ltp and ohlc.get("open"):
          final_vol = round(raw_vol * vol_scale, 2) if not is_index else raw_vol
          today_ts = pd.Timestamp(now_ist.date())
          live_row = pd.DataFrame(
              {
                  "Open": [float(ohlc["open"])],
                  "High": [float(ohlc["high"])],
                  "Low": [float(ohlc["low"])],
                  "Close": [float(ltp)],
                  "Volume": [final_vol],
              },
              index=[today_ts],
          )
          live_row.index.name = "Date"
          df = pd.concat([df[df.index.date != now_ist.date()], live_row])

      if len(df) < 210 and not is_index:
        print(
            f"[WARN] {label:<15} -> Only {len(df)} bars (< 210 needed for"
            " 200D SMA)."
        )
        continue

      # 5. Compute derived columns while ascending
      df["Daily_Return_Pct"] = (df["Close"].pct_change() * 100).round(2)
      df["Turnover_Cr"] = ((df["Close"] * df["Volume"]) / 1e7).round(2)

      for col in ["Open", "High", "Low", "Close"]:
        df[col] = df[col].round(2)

      # 6. Apply final sort order (descending=True places today at row 1)
      df = df.sort_index(ascending=not descending)
      df.to_csv(save_dir / f"{label}.csv")
      validated_data[label] = df

      latest_row = df.iloc[0] if descending else df.iloc[-1]
      print(
          f"[OK]   {label:<15} (Token:{token:<8}) -> {len(df):>4} bars |"
          f" Latest: {latest_row.name.date()} @ {latest_row['Close']:.2f}"
          f" (Turnover: ₹{latest_row['Turnover_Cr']} Cr)"
      )

    except Exception as e:
      print(f"[FAIL] {label:<15} -> {e}")

    # Respect Kite Connect historical API rate limit (3 requests/sec)
    time.sleep(0.35)

  return validated_data

if __name__ == "__main__":
  OVERLAP_SYMBOLS = [
      "MCX",
      "BSE",
      "CUMMINSIND",
      "SOLARINDS",
      "POWERINDIA",
      "ACUTAAS",
  ]
  market_data = fetch_kite_strategy_ohlcv(OVERLAP_SYMBOLS, descending=False)
