import io
import os
import time
import warnings
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION & FILE PATHS
# ==============================================================================
TOTAL_CAPITAL = 500000.0        # Total trading capital (INR)
CURRENT_EQUITY = 500000.0       # Current account equity (for 6% drawdown throttle)
PEAK_EQUITY = 500000.0          # Highest recorded account equity peak
BASE_RISK_PCT = 0.01            # Tier-1 base risk per trade (1.0%)
MAX_SLOTS_TIER1 = 5             # Max concurrent positions in Tier-1 Strong Bull
MAX_SLOTS_TIER2 = 3             # Max concurrent positions in Tier-2 Early Recovery
TIME_STOP_DAYS = 15             # Exit stagnant trades after 15 trading sessions
TIME_STOP_MIN_ATR = 1.5         # Minimum required gain (in Entry ATRs) by day 15
PROFIT_BOOK_R_MULT = 2.5        # Book 50% profit at +2.5R (where 1R = 2 * Entry_ATR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HOLDINGS_FILE = os.path.join(BASE_DIR, "my_holdings.csv")
CACHE_FILE = os.path.join(BASE_DIR, "nse_overlap_cache.csv")

ALPHA_30_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty200alpha30list.csv"
MULTICAP_MQ50_CSV_URL = "https://www.niftyindices.com/IndexConstituent/ind_nifty500MulticapMomentumQuality50list.csv"

EMERGENCY_FALLBACK = [
    {"Symbol": "MCX", "Industry": "Financial Services", "Weight_Score": 6.40},
    {"Symbol": "BSE", "Industry": "Financial Services", "Weight_Score": 5.30},
    {"Symbol": "GVT&D", "Industry": "Capital Goods", "Weight_Score": 4.25},
    {"Symbol": "CUMMINSIND", "Industry": "Capital Goods", "Weight_Score": 3.90},
    {"Symbol": "NATIONALUM", "Industry": "Metals & Mining", "Weight_Score": 3.50},
    {"Symbol": "FEDERALBNK", "Industry": "Financial Services", "Weight_Score": 4.10},
]

# ==============================================================================
# 2. STATEFUL PORTFOLIO TRACKER
# ==============================================================================
HOLDINGS_COLS = [
    "Symbol", "Sector", "Entry_Date", "Entry_Price",
    "Entry_ATR", "Shares", "Highest_Close", "Partial_Booked"
]

def load_holdings() -> pd.DataFrame:
    if not os.path.exists(HOLDINGS_FILE):
        pd.DataFrame(columns=HOLDINGS_COLS).to_csv(HOLDINGS_FILE, index=False)
        print(f"[INIT] Created {HOLDINGS_FILE}. Add a row whenever you execute a BUY order.")
        return pd.DataFrame(columns=HOLDINGS_COLS)
    df = pd.read_csv(HOLDINGS_FILE)
    if not df.empty:
        df["Symbol"] = df["Symbol"].astype(str).str.strip()
        df["Partial_Booked"] = df["Partial_Booked"].astype(str).str.lower().isin(["true", "1", "yes"])
    return df

def save_holdings(df: pd.DataFrame):
    df.to_csv(HOLDINGS_FILE, index=False)

# ==============================================================================
# 3. LIVE NSE CONSTITUENTS & WEIGHTAGE FETCHER
# ==============================================================================
def get_market_cap(symbol: str) -> float:
    try:
        market_cap = getattr(yf.Ticker(f"{symbol}.NS").fast_info, "market_cap", 0)
        return float(market_cap or 0)
    except Exception:
        return 0.0


def download_history(symbol: str) -> pd.DataFrame:
    try:
        df = yf.download(
            f"{symbol}.NS",
            period="1y",
            interval="1d",
            progress=False,
            auto_adjust=False,
            threads=False,
        )
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception:
        return pd.DataFrame()


def download_many(symbols: list[str]) -> dict[str, pd.DataFrame]:
    unique_symbols = list(dict.fromkeys(symbols))
    results = {}
    if not unique_symbols:
        return results

    with ThreadPoolExecutor(max_workers=min(6, len(unique_symbols))) as executor:
        future_to_symbol = {
            executor.submit(download_history, symbol): symbol
            for symbol in unique_symbols
        }
        for future in as_completed(future_to_symbol):
            symbol = future_to_symbol[future]
            results[symbol] = future.result()
    return results


def get_live_overlapping_universe() -> pd.DataFrame:
    try:
        session = requests.Session()
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/125.0.0.0 Safari/537.36",
            "Referer": "https://www.niftyindices.com/",
        })
        session.get("https://www.niftyindices.com/", timeout=10)
        time.sleep(0.5)

        r1 = session.get(ALPHA_30_CSV_URL, timeout=15)
        r2 = session.get(MULTICAP_MQ50_CSV_URL, timeout=15)
        r1.raise_for_status()
        r2.raise_for_status()

        df_a = pd.read_csv(io.StringIO(r1.text))
        df_m = pd.read_csv(io.StringIO(r2.text))
        df_a.columns = [c.strip() for c in df_a.columns]
        df_m.columns = [c.strip() for c in df_m.columns]

        overlap = pd.merge(
            df_a[["Symbol", "Company Name", "Industry"]],
            df_m[["Symbol"]],
            on="Symbol",
            how="inner",
        ).drop_duplicates(subset=["Symbol"]).reset_index(drop=True)

        if overlap.empty:
            mcaps = []
        else:
            with ThreadPoolExecutor(max_workers=min(6, len(overlap))) as executor:
                mcaps = list(executor.map(get_market_cap, overlap["Symbol"].tolist()))
        tot = sum(mcaps)
        overlap["Weight_Score"] = [round(min((c / tot) * 100.0, 8.0), 2) if tot > 0 else 1.0 for c in mcaps]
        overlap = overlap.sort_values("Weight_Score", ascending=False).reset_index(drop=True)
        overlap.to_csv(CACHE_FILE, index=False)
        return overlap
    except Exception:
        if os.path.exists(CACHE_FILE):
            return pd.read_csv(CACHE_FILE)
        return pd.DataFrame(EMERGENCY_FALLBACK)

# ==============================================================================
# 4. TECHNICAL INDICATORS & 3-TIER REGIME LADDER
# ==============================================================================
def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["SMA_200"] = df["Close"].rolling(200).mean()
    df["High_20D_Prev"] = df["High"].shift(1).rolling(20).max()
    df["Vol_20D_Avg"] = df["Volume"].shift(1).rolling(20).mean()
    df["Ret_20D"] = (df["Close"] / df["Close"].shift(20) - 1.0) * 100.0

    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["RSI_14"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    return df

def get_3tier_regime_and_benchmark() -> dict:
    with ThreadPoolExecutor(max_workers=2) as executor:
        idx_future = executor.submit(
            yf.download, "^CNX200", period="6mo", interval="1d",
            progress=False, auto_adjust=False, threads=False,
        )
        n50_future = executor.submit(
            yf.download, "^NSEI", period="3mo", interval="1d",
            progress=False, auto_adjust=False, threads=False,
        )
        idx = idx_future.result()
        n50 = n50_future.result()

    if isinstance(idx.columns, pd.MultiIndex):
        idx.columns = idx.columns.get_level_values(0)
    if isinstance(n50.columns, pd.MultiIndex):
        n50.columns = n50.columns.get_level_values(0)

    if idx.empty:
        raise RuntimeError("Could not download CNX200 benchmark data")

    idx["SMA_20"] = idx["Close"].rolling(20).mean()
    idx["SMA_50"] = idx["Close"].rolling(50).mean()

    c = float(idx["Close"].iloc[-1])
    s20 = float(idx["SMA_20"].iloc[-1])
    s50 = float(idx["SMA_50"].iloc[-1])

    n50_ret20 = float((n50["Close"].iloc[-1] / n50["Close"].iloc[-21] - 1.0) * 100.0) if len(n50) >= 21 else 0.0

    if (c > s20) and (s20 > s50):
        tier, risk_mult, max_slots = "TIER 1: STRONG BULL", 1.0, MAX_SLOTS_TIER1
    elif (c > s20) or (c > s50):
        tier, risk_mult, max_slots = "TIER 2: TRANSITION / RECOVERY", 0.5, MAX_SLOTS_TIER2
    else:
        tier, risk_mult, max_slots = "TIER 3: BEAR / FACTOR UNWIND", 0.0, 0

    return {
        "tier": tier, "risk_mult": risk_mult, "max_slots": max_slots,
        "close": c, "sma20": s20, "sma50": s50, "n50_ret20": n50_ret20,
    }

# ==============================================================================
# 5. DAILY EXECUTION ENGINE (PART A: EXITS | PART B: RS-RANKED ENTRIES)
# ==============================================================================
def run_daily_manager_v2():
    print("=" * 94)
    print("STATEFUL NSE PORTFOLIO MANAGER v2 (3-TIER REGIME | +2.5R FREE-ROLL | 15D TIME STOP)")
    print("=" * 94)

    holdings = load_holdings()
    universe = get_live_overlapping_universe()
    active_symbols = set(universe["Symbol"].tolist())
    regime = get_3tier_regime_and_benchmark()
    symbols_to_scan = (
        holdings["Symbol"].dropna().astype(str).str.strip().tolist()
        + universe["Symbol"].dropna().astype(str).str.strip().tolist()
    )
    history_cache = download_many(symbols_to_scan)

    dd = (PEAK_EQUITY - CURRENT_EQUITY) / PEAK_EQUITY if PEAK_EQUITY > 0 else 0.0
    dd_mult = 0.5 if dd >= 0.06 else 1.0
    eff_risk_pct = BASE_RISK_PCT * regime["risk_mult"] * dd_mult

    print(f"Regime Status  : {regime['tier']} [Nifty200: {regime['close']:,.2f} | 20D: {regime['sma20']:,.2f} | 50D: {regime['sma50']:,.2f}]")
    print(f"Risk & Slots   : Eff. Risk/Trade = {eff_risk_pct*100:.2f}% | Max Slots = {regime['max_slots']} | Account DD = {dd*100:.2f}%")
    print(f"Nifty 50 20D   : {regime['n50_ret20']:+.2f}% (Benchmark for Relative Strength ranking)")
    print("-" * 94)

    # PART A: EXISTING HOLDINGS & 4-LAYER EXIT ENGINE
    print("\n[PART A] OPEN POSITIONS & EXIT MONITOR:")
    if holdings.empty:
        print("No open positions in my_holdings.csv.")
    else:
        exit_rows = []
        for idx, h in holdings.iterrows():
            sym = h["Symbol"]
            entry_px = float(h["Entry_Price"])
            entry_atr = float(h["Entry_ATR"])
            shares = int(h["Shares"])
            prev_high = float(h["Highest_Close"])
            partial_done = bool(h["Partial_Booked"])
            entry_dt = pd.to_datetime(h["Entry_Date"])

            df = history_cache.get(sym, pd.DataFrame()).copy()
            if df.empty:
                continue
            df = compute_indicators(df)
            curr = df.iloc[-1]

            close = float(curr["Close"])
            sma10, sma20, sma50 = float(curr["SMA_10"]), float(curr["SMA_20"]), float(curr["SMA_50"])
            atr14 = float(curr["ATR_14"])

            trading_days_held = int((df.index > entry_dt).sum())
            new_high = max(prev_high, close)
            holdings.at[idx, "Highest_Close"] = round(new_high, 2)

            one_r = 2.0 * entry_atr if entry_atr > 0 else 2.0 * atr14
            current_r = (close - entry_px) / one_r if one_r > 0 else 0.0
            target_25r_px = entry_px + (PROFIT_BOOK_R_MULT * one_r)

            atr_trail = new_high - (2.0 * atr14)
            ma_floor = sma50 if partial_done else sma20
            if ("TIER 3" in regime["tier"]) or (sym not in active_symbols):
                ma_floor = max(ma_floor, sma10)

            be_floor = (entry_px * 1.005) if partial_done else 0.0
            effective_stop = round(max(atr_trail, ma_floor, be_floor), 2)

            min_required_gain = TIME_STOP_MIN_ATR * entry_atr
            hit_time_stop = (
                (not partial_done)
                and (trading_days_held >= TIME_STOP_DAYS)
                and ((close - entry_px) < min_required_gain)
            )

            if close < effective_stop:
                action = f"SELL 100% ({shares} sh) - Stop/MA Breached (< {effective_stop})"
            elif hit_time_stop:
                action = f"SELL 100% ({shares} sh) - 15D Time Stop (Stagnant: {current_r:+.2f}R)"
            elif (not partial_done) and (close >= target_25r_px):
                sell_qty = max(1, shares // 2)
                remaining_shares = max(0, shares - sell_qty)
                holdings.at[idx, "Shares"] = remaining_shares
                holdings.at[idx, "Partial_Booked"] = True
                action = f"BOOK 50% ({sell_qty} sh) - Hit +2.5R! Move Stop to BE ({entry_px*1.005:.2f})"
            else:
                action = "HOLD - Trail GTT Stop"

            exit_rows.append({
                "Symbol": sym, "Days": trading_days_held, "Entry": entry_px,
                "Close": round(close, 2), "R_Mult": f"{current_r:+.2f}R",
                "2.5R_Tgt": round(target_25r_px, 2), "GTT_Stop": effective_stop, "Action": action,
            })

        save_holdings(holdings)
        print(pd.DataFrame(exit_rows).to_string(index=False))

    # PART B: RELATIVE-STRENGTH + WEIGHTAGE RANKED ENTRY SCANNER
    open_slots = regime["max_slots"] - len(holdings)
    held_sectors = set(holdings["Sector"].tolist()) if not holdings.empty else set()
    held_symbols = set(holdings["Symbol"].tolist()) if not holdings.empty else set()

    print("\n" + "-" * 94)
    print(f"[PART B] NEW ENTRY SCANNER (Available Slots: {max(0, open_slots)} of {regime['max_slots']}):")

    if eff_risk_pct <= 0 or open_slots <= 0:
        print("No new entries permitted today (Tier-3 Bear Regime or Max Slots Filled).")
        return

    candidates = []
    max_wt = universe["Weight_Score"].max() if not universe.empty else 1.0

    for _, row in universe.iterrows():
        sym = row["Symbol"]
        sector = row.get("Industry", "Unknown")
        weight = float(row.get("Weight_Score", 0.0))

        if sym in held_symbols or sector in held_sectors:
            continue

        df = history_cache.get(str(sym).strip(), pd.DataFrame()).copy()
        if df.empty or len(df) < 200:
            continue
        df = compute_indicators(df)
        curr, prev = df.iloc[-1], df.iloc[-2]

        close = float(curr["Close"])
        sma10, sma20, sma50, sma200 = float(curr["SMA_10"]), float(curr["SMA_20"]), float(curr["SMA_50"]), float(curr["SMA_200"])
        atr14, rsi14 = float(curr["ATR_14"]), float(curr["RSI_14"])
        high20_prev = float(curr["High_20D_Prev"])
        vol_ratio = float(curr["Volume"] / curr["Vol_20D_Avg"]) if curr["Vol_20D_Avg"] > 0 else 0.0
        stock_ret20 = float(curr["Ret_20D"]) if not np.isnan(curr["Ret_20D"]) else 0.0

        trend_aligned = (close > sma50 > sma200) and (sma20 > float(prev["SMA_20"]))
        trigger_bo = trend_aligned and (close > high20_prev) and (vol_ratio > 1.2) and (55.0 <= rsi14 <= 70.0)
        touched_20 = (float(curr["Low"]) <= sma20 * 1.005) or (float(prev["Low"]) <= float(prev["SMA_20"]) * 1.005)
        trigger_pb = trend_aligned and touched_20 and (close > sma10) and (close > float(curr["Open"])) and (rsi14 > 50.0)

        if trigger_bo or trigger_pb:
            rs_alpha_20d = stock_ret20 - regime["n50_ret20"]
            norm_wt = (weight / max_wt) * 100.0 if max_wt > 0 else 0.0
            composite_score = round((0.5 * norm_wt) + (0.5 * rs_alpha_20d), 2)

            stop_dist = 2.0 * atr14
            slot_cap = CURRENT_EQUITY / max(1, regime["max_slots"])
            qty = min(int((CURRENT_EQUITY * eff_risk_pct) // stop_dist), int(slot_cap // close)) if stop_dist > 0 else 0

            if qty > 0:
                candidates.append({
                    "Symbol": sym, "Sector": sector, "Score": composite_score,
                    "Wt%": weight, "RS_20D": f"{rs_alpha_20d:+.1f}%", "Close": round(close, 2),
                    "Entry_ATR": round(atr14, 2), "Trigger": "BREAKOUT" if trigger_bo else "PULLBACK",
                    "Qty": qty, "GTT_Stop": round(close - stop_dist, 2),
                })

    if not candidates:
        print("No valid BUY triggers in unoccupied sectors today.")
    else:
        cand_df = pd.DataFrame(candidates).sort_values("Score", ascending=False)
        dedup = cand_df.drop_duplicates(subset=["Sector"], keep="first").head(open_slots)
        print(dedup.to_string(index=False))

if __name__ == "__main__":
    run_daily_manager_v2()
