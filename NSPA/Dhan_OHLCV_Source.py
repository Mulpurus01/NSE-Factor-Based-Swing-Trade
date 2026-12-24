from datetime import datetime, time as dt_time, timedelta
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo
from dhanhq import DhanContext, dhanhq
from dotenv import load_dotenv
import pandas as pd

# Resolves to project root (adjust .parents[2] if nested inside src/data_ingestion/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OHLCV_DIR = PROJECT_ROOT / "data" / "raw" / "Dhan_OHLCV"
INSTRUMENT_CACHE = PROJECT_ROOT / "data" / "raw" / "dhan_instruments.csv"
DHAN_MASTER_CSV_URL = "https://dhan.co"
IST = ZoneInfo("Asia/Kolkata")

# Load secrets safely from project root .env
load_dotenv(PROJECT_ROOT / ".env")

def get_dhan_credentials() -> tuple[str, str]:
  """Safely retrieves DhanHQ credentials from environment variables."""
  client_id = os.getenv("DHAN_CLIENT_ID")
  access_token = os.getenv("DHAN_ACCESS_TOKEN")

  if not client_id or not access_token:
    raise EnvironmentError(
        "Missing DHAN_CLIENT_ID or DHAN_ACCESS_TOKEN. Ensure they are set in"
        f" {PROJECT_ROOT / '.env'}"
    )
  return client_id, access_token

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

def load_security_id_map(symbols: list[str]) -> dict[str, dict[str, str]]:
  """
    Downloads and caches Dhan's master instrument CSV (24h TTL) directly with
    low_memory=False to eliminate DtypeWarning, and maps NSE equities + indices
    to Dhan Security IDs.
    """
  if (
      not INSTRUMENT_CACHE.exists()
      or (time.time() - INSTRUMENT_CACHE.stat().st_mtime) > 86400
  ):
    INSTRUMENT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    sec_df = pd.read_csv(DHAN_MASTER_CSV_URL, low_memory=False)
    sec_df.to_csv(INSTRUMENT_CACHE, index=False)

  inst_df = pd.read_csv(INSTRUMENT_CACHE, low_memory=False)

  # Map NSE Equities (Series == EQ)
  eq_df = inst_df[
      (inst_df["SEM_EXM_EXCH_ID"] == "NSE")
      & (inst_df["SEM_INSTRUMENT_NAME"] == "EQUITY")
      & (inst_df["SEM_SERIES"] == "EQ")
  ]

  mapping = {}
  for sym in symbols:
    clean_sym = sym.strip().upper().replace(".NS", "")
    match = eq_df[eq_df["SEM_TRADING_SYMBOL"] == clean_sym]
    if not match.empty:
      mapping[clean_sym] = {
          "security_id": str(int(float(match.iloc[0]["SEM_SMST_SECURITY_ID"]))),
          "segment": "NSE_EQ",
          "instrument": "EQUITY",
      }
    else:
      print(f"[WARN] Symbol '{clean_sym}' not found in Dhan NSE_EQ master list.")

  # Map Nifty 50 & Nifty 200 indices for Step 2 (Regime) & Step 4 (Relative Strength)
  idx_df = inst_df[
      (inst_df["SEM_EXM_EXCH_ID"] == "NSE")
      & (inst_df["SEM_INSTRUMENT_NAME"] == "INDEX")
  ]
  for idx_alias, dhan_idx_name in [
      ("IDX_NSEI", "Nifty 50"),
      ("IDX_CNX200", "Nifty 200"),
  ]:
    idx_match = idx_df[
        idx_df["SEM_CUSTOM_SYMBOL"].astype(str).str.lower()
        == dhan_idx_name.lower()
    ]
    if idx_match.empty:
      idx_match = idx_df[
          idx_df["SEM_TRADING_SYMBOL"].astype(str).str.lower()
          == dhan_idx_name.lower()
      ]
    if not idx_match.empty:
      mapping[idx_alias] = {
          "security_id": str(int(float(idx_match.iloc[0]["SEM_SMST_SECURITY_ID"]))),
          "segment": "IDX_I",
          "instrument": "INDEX",
      }

  return mapping

def fetch_dhan_strategy_ohlcv(
    symbols: list[str],
    client_id: str | None = None,
    access_token: str | None = None,
    lookback_days: int = 730,
    save_dir: Path = DEFAULT_OHLCV_DIR,
    descending: bool = True,
) -> dict[str, pd.DataFrame]:
  """
    Fetches 2-year historical daily OHLCV + live intraday quotes via DhanHQ API,
    computes derived turnover/return metrics, and saves sorted CSVs.
    """
  if not client_id or not access_token:
    client_id, access_token = get_dhan_credentials()

  save_dir.mkdir(parents=True, exist_ok=True)
  dhan = dhanhq(DhanContext(client_id, access_token))

  now_ist = datetime.now(IST)
  is_market_open = now_ist.weekday() < 5 and (
      dt_time(9, 15) <= now_ist.time() <= dt_time(15, 30)
  )
  vol_scale = get_intraday_volume_scale_factor(now_ist)

  print(f"Saving DhanHQ OHLCV files to: {save_dir}")
  print(
      f"Run Time (IST): {now_ist.strftime('%Y-%m-%d %H:%M:%S')} | Live Market:"
      f" {is_market_open} | Volume Scale: {vol_scale:.4f}x\n"
  )

  # 1. Resolve symbols & benchmark indices to Dhan Security IDs
  id_map = load_security_id_map(symbols)

  from_date = (now_ist - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
  to_date = (now_ist + timedelta(days=1)).strftime("%Y-%m-%d")

  # 2. Batch-fetch live quotes in 1 API call if running during market hours
  live_quotes = {}
  if is_market_open:
    nse_eq_ids = [
        int(v["security_id"])
        for v in id_map.values()
        if v["segment"] == "NSE_EQ"
    ]
    idx_ids = [
        int(v["security_id"])
        for v in id_map.values()
        if v["segment"] == "IDX_I"
    ]

    quote_req = {}
    if nse_eq_ids:
      quote_req["NSE_EQ"] = nse_eq_ids
    if idx_ids:
      quote_req["IDX_I"] = idx_ids

    quote_resp = dhan.quote_data(securities=quote_req)
    if quote_resp.get("status") == "success":
      live_quotes = quote_resp.get("data", {})

  validated_data = {}

  # 3. Pull historical daily candles for each instrument (Rate limit: max 5 req/sec)
  for label, meta in id_map.items():
    sec_id = meta["security_id"]
    segment = meta["segment"]
    inst_type = meta["instrument"]

    try:
      resp = dhan.historical_daily_data(
          security_id=sec_id,
          exchange_segment=segment,
          instrument_type=inst_type,
          from_date=from_date,
          to_date=to_date,
      )

      if resp.get("status") != "success":
        raise ValueError(f"API error: {resp}")

      payload = resp.get("data", resp)
      df = pd.DataFrame({
          "Date": pd.to_datetime(payload["timestamp"], unit="s", utc=True)
          .tz_convert(IST)
          .normalize()
          .tz_localize(None),
          "Open": payload["open"],
          "High": payload["high"],
          "Low": payload["low"],
          "Close": payload["close"],
          "Volume": payload["volume"],
      }).set_index("Date")

      # Sort ascending first for chronological validation & return calculations
      df = df[~df.index.duplicated(keep="last")].sort_index(ascending=True)
      df["Volume"] = df["Volume"].astype("float64")

      if segment == "NSE_EQ":
        df = df[df["Volume"] > 0].copy()

      # 4. Patch today's live intraday bar from batch quote_data
      if (
          is_market_open
          and segment in live_quotes
          and sec_id in live_quotes[segment]
      ):
        q = live_quotes[segment][sec_id]
        ohlc = q.get("ohlc", {})
        ltp = q.get("last_price")
        raw_vol = float(q.get("volume", 0))

        if ltp and ohlc.get("open"):
          final_vol = (
              round(raw_vol * vol_scale, 2) if segment == "NSE_EQ" else raw_vol
          )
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

      if len(df) < 210 and segment == "NSE_EQ":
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
          f"[OK]   {label:<15} (ID:{sec_id:<6}) -> {len(df):>4} bars | Latest:"
          f" {latest_row.name.date()} @ {latest_row['Close']:.2f} (Turnover:"
          f" ₹{latest_row['Turnover_Cr']} Cr)"
      )

    except Exception as e:
      print(f"[FAIL] {label:<15} -> {e}")

    time.sleep(0.25)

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
  market_data = fetch_dhan_strategy_ohlcv(OVERLAP_SYMBOLS, descending=False)
