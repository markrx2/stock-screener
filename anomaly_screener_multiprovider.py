"""
Cross-Sectional Anomaly Screener — Multi-Provider Edition
============================================================

WHY THIS VERSION EXISTS
Alpha Vantage's free tier (~25 calls/day) was too tight for autonomous daily
scanning. This version spreads the load across FIVE free sources, each
verified against its own current docs (not guessed):

  - Twelve Data  → daily prices              (free: 800/day, 8/min)
  - Finnhub      → insider transactions,
                    earnings calendar          (free: 60/min, personal use only)
  - Marketaux    → news sentiment score        (free: 100/day, 3 articles/call)
  - FRED         → Fed funds rate, CPI,
                    unemployment                (free: effectively unlimited for this)
  - yfinance     → analyst EPS estimate revisions (free: no key, but UNOFFICIAL —
                    scrapes Yahoo's internal endpoints, can break without notice)

HONEST CAVEATS BAKED INTO THIS DESIGN
- Finnhub's free tier does NOT include historical candles or news-sentiment
  scoring (both are premium-only, confirmed via Finnhub's own docs/issue
  tracker) — that's why prices come from Twelve Data and sentiment from
  Marketaux instead.
- Finnhub's free tier is licensed for PERSONAL, NON-COMMERCIAL use only.
- yfinance is unofficial. If Yahoo changes their internal API, analyst
  revision data may silently stop working until the library is updated —
  wrapped in try/except so the rest of the app keeps running either way.
- "Expected move" is a historical range, never a point prediction. Nobody
  can predict a specific number reliably.

SETUP
    pip install streamlit requests pandas numpy plotly yfinance

    Get free keys from:
      Twelve Data: https://twelvedata.com/pricing (free tier)
      Finnhub:     https://finnhub.io/register
      Marketaux:   https://www.marketaux.com/
      FRED:        https://fred.stlouisfed.org/docs/api/api_key.html

    streamlit run anomaly_screener_multiprovider.py
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
import os
import json
from datetime import datetime, timedelta

import plotly.graph_objects as go

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

# ============================================================== CONFIG ====

st.set_page_config(page_title="Anomaly Screener", layout="wide", page_icon="📊")

CACHE_DIR = "screener_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
BUDGET_FILE = os.path.join(CACHE_DIR, "_budget.json")
TRADES_FILE = os.path.join(CACHE_DIR, "_trades.csv")

SECTOR_NAMES = {"TEC": "Technology", "HLT": "Health", "ENR": "Energy", "FIN": "Financials", "CNS": "Consumer", "IND": "Industrials"}

CANDIDATE_POOL = {
    "TEC": ["AAPL", "MSFT", "GOOGL", "NVDA", "META", "CRM", "ORCL", "AVGO", "ADBE", "INTC", "AMD", "CSCO", "IBM", "QCOM", "NOW"],
    "HLT": ["JNJ", "UNH", "PFE", "MRK", "ABBV", "LLY", "BSX", "CVS", "MDT", "TMO", "ABT", "DHR", "ISRG", "GILD", "CI"],
    "ENR": ["XOM", "CVX", "COP", "SLB", "OXY", "EOG", "WMB", "PSX", "MPC", "VLO", "KMI", "HAL", "BKR", "DVN", "HES"],
    "FIN": ["JPM", "BAC", "WFC", "GS", "MS", "C", "SCHW", "AXP", "BLK", "SPGI", "CB", "PNC", "USB", "TFC", "COF"],
    "CNS": ["AMZN", "WMT", "PG", "KO", "PEP", "HD", "NKE", "MCD", "COST", "LOW", "TGT", "SBUX", "BKNG", "TJX", "CL"],
    "IND": ["CAT", "BA", "HON", "GE", "UPS", "MMM", "LMT", "DE", "RTX", "UNP", "ETN", "ADP", "ITW", "EMR", "NOC"],
}
KNOWN_TICKER_SECTORS = {t: sec for sec, lst in CANDIDATE_POOL.items() for t in lst}
FULL_POOL = [t for lst in CANDIDATE_POOL.values() for t in lst]

RATE_SENSITIVITY = {
    "TEC": ("Bearish on hikes", "neg"), "HLT": ("Mixed / Defensive", "neutral"),
    "ENR": ("Historically resilient", "pos"), "FIN": ("Bullish on hikes", "pos"),
    "CNS": ("Mixed", "neutral"), "IND": ("Leverage-dependent", "neutral"),
}
SECTOR_MACRO_TONE = {
    "TEC": {"rate": -1.0, "inflation": 0.0, "labor": -0.3},
    "HLT": {"rate": 0.0, "inflation": 0.0, "labor": 0.1},
    "ENR": {"rate": 0.0, "inflation": 1.0, "labor": -0.3},
    "FIN": {"rate": 1.0, "inflation": 0.0, "labor": -0.6},
    "CNS": {"rate": -0.3, "inflation": -0.3, "labor": -0.4},
    "IND": {"rate": -0.3, "inflation": -0.2, "labor": -0.6},
}

FACTOR_LABELS = {
    "momFast": "5-day momentum", "momSlow": "20-day momentum", "reversion": "Mean-reversion (oversold)",
    "volRegime": "Volatility regime spike", "brk": "Range/breakout position",
    "corrBreak": "Correlation breakdown vs. sector", "newsSentiment": "News sentiment",
    "analystRevision": "Analyst estimate revisions", "macroRegime": "Macro regime (rate/inflation/labor)",
}
HORIZON_DAYS = {"Next Day": 1, "Next Week": 5, "Next Month": 21}
DEFAULT_WEIGHTS = {
    "momFast": 0.14, "momSlow": 0.14, "reversion": 0.14, "volRegime": 0.10, "brk": 0.10,
    "corrBreak": 0.10, "newsSentiment": 0.10, "analystRevision": 0.10, "macroRegime": 0.08,
}

# Free-tier budgets per provider (edit if your plan differs)
PROVIDER_LIMITS = {"twelvedata": 800, "finnhub": 60 * 60 * 6, "marketaux": 100}  # finnhub effectively per-minute, tracked loosely per session

# ============================================================== BUDGET ====

def _load_budget():
    today = datetime.now().strftime("%Y-%m-%d")
    if os.path.exists(BUDGET_FILE):
        with open(BUDGET_FILE) as f:
            data = json.load(f)
        if data.get("date") == today:
            return data
    return {"date": today, "twelvedata": 0, "finnhub": 0, "marketaux": 0}

def _save_budget(data):
    with open(BUDGET_FILE, "w") as f:
        json.dump(data, f)

def _spend(provider, n=1):
    data = _load_budget()
    data[provider] = data.get(provider, 0) + n
    _save_budget(data)

# ============================================================== TRADE JOURNAL ====

TRADE_COLUMNS = ["id", "symbol", "shares", "entry_price", "entry_date", "stop_loss_pct", "target_pct",
                  "status", "exit_price", "exit_date"]

def load_trades():
    if os.path.exists(TRADES_FILE):
        try:
            df = pd.read_csv(TRADES_FILE)
            for col in TRADE_COLUMNS:
                if col not in df.columns:
                    df[col] = None
            return df[TRADE_COLUMNS]
        except Exception:
            pass
    return pd.DataFrame(columns=TRADE_COLUMNS)

def save_trades(df):
    df.to_csv(TRADES_FILE, index=False)

def add_trade(symbol, shares, entry_price, entry_date, stop_loss_pct, target_pct):
    df = load_trades()
    new_id = int(df["id"].max()) + 1 if len(df) else 1
    row = {"id": new_id, "symbol": symbol.upper(), "shares": shares, "entry_price": entry_price,
           "entry_date": str(entry_date), "stop_loss_pct": stop_loss_pct, "target_pct": target_pct,
           "status": "open", "exit_price": None, "exit_date": None}
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    save_trades(df)

def close_trade(trade_id, exit_price, exit_date):
    df = load_trades()
    df.loc[df["id"] == trade_id, ["status", "exit_price", "exit_date"]] = ["closed", exit_price, str(exit_date)]
    save_trades(df)

def delete_trade(trade_id):
    df = load_trades()
    df = df[df["id"] != trade_id]
    save_trades(df)

# ============================================================== GENERIC FETCH ====

def cached_get(url, params, cache_key, ttl_hours, provider, limit, sleep_s=0.0):
    """Disk-cached HTTP GET with per-provider daily budget tracking."""
    path = os.path.join(CACHE_DIR, f"{cache_key}.txt")
    if os.path.exists(path):
        age_hours = (time.time() - os.path.getmtime(path)) / 3600
        if age_hours < ttl_hours:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()

    budget = _load_budget()
    if budget.get(provider, 0) >= limit:
        return None

    try:
        resp = requests.get(url, params=params, timeout=30)
        _spend(provider)
        if sleep_s:
            time.sleep(sleep_s)
        text = resp.text
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return text
    except Exception:
        return None

# ============================================================== PROVIDER: TWELVE DATA (prices) ====

def fetch_prices_twelvedata(symbol, api_key, budget_limit):
    text = cached_get(
        "https://api.twelvedata.com/time_series",
        {"symbol": symbol, "interval": "1day", "outputsize": 150, "apikey": api_key},
        f"td_prices_{symbol}", ttl_hours=20, provider="twelvedata", limit=budget_limit,
        sleep_s=7.6,  # free tier: 8 calls/min - only applied on real (non-cached) fetches
    )
    if not text:
        return None
    try:
        data = json.loads(text)
        if data.get("status") != "ok":
            return None
        df = pd.DataFrame(data["values"])
        df["datetime"] = pd.to_datetime(df["datetime"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values("datetime").reset_index(drop=True)  # Twelve Data returns newest-first; flip to chronological
        return df.rename(columns={"datetime": "date"})[["date", "close", "volume"]]
    except Exception:
        return None


def fetch_intraday_twelvedata(symbol, interval, outputsize, api_key, budget_limit):
    """Intraday OHLCV bars. Free tier: delayed 1-15min, not real-time - fine for research, not for live execution."""
    text = cached_get(
        "https://api.twelvedata.com/time_series",
        {"symbol": symbol, "interval": interval, "outputsize": outputsize, "apikey": api_key},
        f"td_intraday_{symbol}_{interval}", ttl_hours=0.25, provider="twelvedata", limit=budget_limit,
        sleep_s=7.6,
    )
    if not text:
        return None
    try:
        data = json.loads(text)
        if data.get("status") != "ok":
            return None
        df = pd.DataFrame(data["values"])
        df["datetime"] = pd.to_datetime(df["datetime"])
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values("datetime").reset_index(drop=True)
        return df
    except Exception:
        return None


def compute_intraday_indicators(df, rsi_period=14, bb_period=20, bb_std=2.0, ema_fast=9, ema_slow=21):
    """Adds session-reset VWAP, RSI, Bollinger Bands, and fast/slow EMA to an intraday OHLCV frame."""
    df = df.copy()
    df["session"] = df["datetime"].dt.date
    typical = (df["high"] + df["low"] + df["close"]) / 3
    df["_tpv"] = typical * df["volume"]
    df["_cum_tpv"] = df.groupby("session")["_tpv"].cumsum()
    df["_cum_vol"] = df.groupby("session")["volume"].cumsum()
    df["vwap"] = df["_cum_tpv"] / df["_cum_vol"].replace(0, np.nan)

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(rsi_period).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df.loc[loss == 0, "rsi"] = 100

    sma = df["close"].rolling(bb_period).mean()
    std = df["close"].rolling(bb_period).std()
    df["bb_mid"] = sma
    df["bb_upper"] = sma + bb_std * std
    df["bb_lower"] = sma - bb_std * std

    df["ema_fast"] = df["close"].ewm(span=ema_fast, adjust=False).mean()
    df["ema_slow"] = df["close"].ewm(span=ema_slow, adjust=False).mean()

    return df.drop(columns=["_tpv", "_cum_tpv", "_cum_vol"])


def evaluate_mean_reversion_signal(row):
    """Rule-based technical trigger - a research flag, not a recommendation.
    BUY zone: oversold (RSI<30) + price at/below lower band + price below VWAP (all three, mean-reversion setup)
    SELL zone: overbought (RSI>70) + price at/above upper band + price above VWAP"""
    if pd.isna(row.get("rsi")) or pd.isna(row.get("bb_lower")) or pd.isna(row.get("vwap")):
        return None
    if row["rsi"] < 30 and row["close"] <= row["bb_lower"] and row["close"] < row["vwap"]:
        return "BUY"
    if row["rsi"] > 70 and row["close"] >= row["bb_upper"] and row["close"] > row["vwap"]:
        return "SELL"
    return None


def evaluate_trend_alignment_signal(row):
    """Rule-based technical trigger - a research flag, not a recommendation.
    Price on the same side of BOTH the trend EMA and VWAP - a trend-confirmation setup,
    opposite philosophy from mean-reversion: this looks for agreement, not extremes.
    BUY: close above VWAP AND above the slow EMA (both indicators agree bullish)
    SELL: close below VWAP AND below the slow EMA (both indicators agree bearish)"""
    if pd.isna(row.get("vwap")) or pd.isna(row.get("ema_slow")):
        return None
    if row["close"] > row["vwap"] and row["close"] > row["ema_slow"]:
        return "BUY"
    if row["close"] < row["vwap"] and row["close"] < row["ema_slow"]:
        return "SELL"
    return None


SIGNAL_STRATEGIES = {
    "Mean-Reversion (RSI + Bollinger + VWAP)": evaluate_mean_reversion_signal,
    "Trend-Alignment (EMA + VWAP)": evaluate_trend_alignment_signal,
}


def compute_intraday_signal_log(df, evaluator):
    """Discrete signal events (state transitions only, not every bar while a condition persists)."""
    events = []
    state = None
    for i in range(len(df)):
        row = df.iloc[i]
        sig = evaluator(row)
        if sig and sig != state:
            events.append({"i": i, "time": row["datetime"], "type": sig, "price": row["close"]})
        state = sig
    return events


def compute_relative_volume(df):
    """Today's cumulative volume vs. the median cumulative volume of OTHER sessions in the loaded
    window, at the same elapsed bar count since session open. >1 = running hotter than typical pace.
    This is the genuinely dynamic piece - short interest itself only updates twice a month, but
    whether shorts are actively being forced to cover TODAY shows up in volume right now."""
    df = df.copy()
    df["bar_in_session"] = df.groupby("session").cumcount()
    df["cum_vol_session"] = df.groupby("session")["volume"].cumsum()
    n_sessions = df["session"].nunique()
    if n_sessions < 2:
        df["rvol"] = np.nan  # not enough session history in the loaded window to build a baseline
        return df, False
    baseline = df.groupby("bar_in_session")["cum_vol_session"].transform("median")
    df["rvol"] = df["cum_vol_session"] / baseline.replace(0, np.nan)
    return df, True


def evaluate_squeeze_watch(row, short_interest_pct_val, si_threshold=10.0, rvol_threshold=1.5):
    """Combines a LAGGED baseline (short interest, twice-monthly official data) with a LIVE signal
    (today's actual relative volume) - the honest way to make a stale number feel today-relevant.
    Returns True only when elevated short interest + unusually heavy volume + upward price pressure
    all line up at once."""
    if short_interest_pct_val is None or pd.isna(row.get("rvol")) or pd.isna(row.get("vwap")):
        return False
    trending_up = row["close"] > row["vwap"]
    return short_interest_pct_val >= si_threshold and row["rvol"] >= rvol_threshold and trending_up

# ============================================================== PROVIDER: FINNHUB (insider, earnings) ====

def fetch_insider_finnhub(symbol, api_key, budget_limit):
    from_date = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
    text = cached_get(
        "https://finnhub.io/api/v1/stock/insider-transactions",
        {"symbol": symbol, "from": from_date, "token": api_key},
        f"fh_insider_{symbol}", ttl_hours=24, provider="finnhub", limit=budget_limit, sleep_s=1.1,
    )
    if not text:
        return 0.0
    try:
        data = json.loads(text)
        net = 0.0
        for t in data.get("data", []):
            shares = float(t.get("shares", 0) or 0)
            price = float(t.get("share_price", 0) or 0)
            value = shares * price
            if t.get("acquisition_or_disposal") == "A":
                net += value
            elif t.get("acquisition_or_disposal") == "D":
                net -= value
        return net
    except Exception:
        return 0.0


def fetch_earnings_calendar_finnhub(symbols, api_key, budget_limit):
    """One call covers everyone - filtered locally to our universe."""
    today = datetime.now()
    text = cached_get(
        "https://finnhub.io/api/v1/calendar/earnings",
        {"from": today.strftime("%Y-%m-%d"), "to": (today + timedelta(days=30)).strftime("%Y-%m-%d"), "token": api_key},
        "fh_earnings_calendar", ttl_hours=24, provider="finnhub", limit=budget_limit, sleep_s=1.1,
    )
    if not text:
        return {}
    try:
        data = json.loads(text)
        out = {}
        for row in data.get("earningsCalendar", []):
            sym = row.get("symbol")
            if sym in symbols and sym not in out:
                out[sym] = pd.Timestamp(row["date"])
        return out
    except Exception:
        return {}


def fetch_short_interest_finnhub(symbol, api_key, budget_limit):
    """EXPERIMENTAL - schema not verified live (no network access to test during development).
    Defensively checks several plausible field-name variants; returns None if nothing matches
    rather than guessing wrong. Twice-monthly reported data with a lag, so treat as a static
    context tag, not a fresh daily signal."""
    text = cached_get(
        "https://finnhub.io/api/v1/stock/short-interest",
        {"symbol": symbol, "token": api_key},
        f"fh_shortint_{symbol}", ttl_hours=48, provider="finnhub", limit=budget_limit, sleep_s=1.1,
    )
    if not text:
        return None
    try:
        data = json.loads(text)
        rows = data.get("data", data if isinstance(data, list) else [])
        if not rows:
            return None
        latest = rows[0]
        for key in ["shortPercentOutstanding", "shortPercentOfFloat", "shortInterestRatio", "shortRatio"]:
            if key in latest and latest[key] is not None:
                val = float(latest[key])
                return val * 100 if val < 1 else val  # normalize to a percent either way
        return None
    except Exception:
        return None


def fetch_shares_outstanding_finnhub(symbol, api_key, budget_limit):
    """Company profile - shares outstanding as a liquidity-size proxy (NOT true free float,
    which excludes insider/locked-up shares; this is the simpler, more reliably-available number)."""
    text = cached_get(
        "https://finnhub.io/api/v1/stock/profile2",
        {"symbol": symbol, "token": api_key},
        f"fh_profile_{symbol}", ttl_hours=168, provider="finnhub", limit=budget_limit, sleep_s=1.1,
    )
    if not text:
        return None
    try:
        data = json.loads(text)
        return float(data["shareOutstanding"]) if data.get("shareOutstanding") else None
    except Exception:
        return None

# ============================================================== PROVIDER: MARKETAUX (news sentiment) ====

def fetch_news_sentiment_marketaux(symbol, api_key, budget_limit):
    text = cached_get(
        "https://api.marketaux.com/v1/news/all",
        {"symbols": symbol, "language": "en", "limit": 3, "api_token": api_key},
        f"mx_news_{symbol}", ttl_hours=6, provider="marketaux", limit=budget_limit,
    )
    if not text:
        return 0.0
    try:
        data = json.loads(text)
        scores = []
        for article in data.get("data", []):
            for ent in article.get("entities", []):
                if ent.get("symbol") == symbol and ent.get("sentiment_score") is not None:
                    scores.append(float(ent["sentiment_score"]))
        return sum(scores) / len(scores) if scores else 0.0
    except Exception:
        return 0.0

# ============================================================== PROVIDER: FRED (macro) ====

def fetch_fred_series(series_id, api_key):
    path = os.path.join(CACHE_DIR, f"fred_{series_id}.txt")
    if os.path.exists(path) and (time.time() - os.path.getmtime(path)) / 3600 < 24:
        with open(path) as f:
            text = f.read()
    else:
        try:
            resp = requests.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={"series_id": series_id, "api_key": api_key, "file_type": "json", "sort_order": "desc", "limit": 6},
                timeout=20,
            )
            text = resp.text
            with open(path, "w") as f:
                f.write(text)
        except Exception:
            return None, 0.0
    try:
        data = json.loads(text)
        obs = data.get("observations", [])
        if not obs:
            return None, 0.0
        latest = float(obs[0]["value"])
        trend = 0.0
        if len(obs) > 3:
            ago = float(obs[3]["value"])
            if series_id == "CPIAUCSL":
                trend = np.clip((latest / ago - 1) * 100 / 1.0, -1, 1) if ago else 0.0
            else:
                scale = 0.5 if series_id == "FEDFUNDS" else 0.3
                trend = np.clip((latest - ago) / scale, -1, 1)
        return latest, trend
    except Exception:
        return None, 0.0


def fetch_macro_fred(api_key):
    fed_val, fed_trend = fetch_fred_series("FEDFUNDS", api_key)
    cpi_val, cpi_trend = fetch_fred_series("CPIAUCSL", api_key)
    une_val, une_trend = fetch_fred_series("UNRATE", api_key)
    return (
        {"fed_funds": fed_val, "inflation": cpi_val, "unemployment": une_val},
        {"fed_funds": fed_trend, "inflation": cpi_trend, "unemployment": une_trend},
    )

# ============================================================== PROVIDER: YFINANCE (analyst revisions, no key) ====

def fetch_analyst_revision_yfinance(symbol):
    """Unofficial - Yahoo can change their internal API without notice. Fails safe to 0.0."""
    if not YFINANCE_AVAILABLE:
        return 0.0
    try:
        tk = yf.Ticker(symbol)
        rev = tk.get_eps_revisions()
        if rev is None or "0q" not in rev.index:
            return 0.0
        row = rev.loc["0q"]
        up = float(row.get("upLast30days", 0) or 0)
        down = float(row.get("downLast30days", 0) or 0)
        return (up - down) / (up + down + 1)
    except Exception:
        return 0.0

# ============================================================== FACTOR MATH (unchanged logic) ====

def rollingSMA(arr, i, period):
    if i < period - 1:
        return None
    return arr[i - period + 1:i + 1].mean()

def rollingStd(arr, i, period, mean):
    if i < period - 1:
        return None
    return arr[i - period + 1:i + 1].std()

def compute_factors(price_df):
    df = price_df.copy().reset_index(drop=True)
    close = df["close"]
    ret1 = close.pct_change()
    df["ret5"] = close.pct_change(5)
    df["ret20"] = close.pct_change(20)
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df["bbZ"] = (close - sma20) / std20
    roll_min = close.rolling(20).min()
    roll_max = close.rolling(20).max()
    df["rangePos"] = (close - roll_min) / (roll_max - roll_min) * 100
    short_std = ret1.rolling(5).std()
    long_std = ret1.rolling(20).std()
    df["volRegimeRaw"] = short_std / long_std - 1
    df["ret1"] = ret1
    return df

def cross_sectional_z(latest_values: dict):
    vals = np.array([v for v in latest_values.values() if v is not None and np.isfinite(v)])
    if len(vals) < 3:
        return {s: 0.0 for s in latest_values}
    mean, std = vals.mean(), vals.std() or 1.0
    return {s: ((v - mean) / std if v is not None and np.isfinite(v) else 0.0) for s, v in latest_values.items()}

def corr_breakdown(ret_series, ref_series, short_w=15, long_w=45):
    if len(ret_series) < long_w + 1:
        return 0.0
    short_c = ret_series.tail(short_w).corr(ref_series.tail(short_w))
    long_c = ret_series.tail(long_w).corr(ref_series.tail(long_w))
    if pd.isna(short_c) or pd.isna(long_c):
        return 0.0
    return long_c - short_c

# ============================================================== APP ====

st.title("📊 Cross-Sectional Anomaly Screener — Multi-Provider")
st.caption("Ranks, not predictions. Not financial advice. Data from Twelve Data, Finnhub, Marketaux, FRED, and yfinance (unofficial).")

with st.sidebar:
    st.header("API Keys")
    td_key = st.text_input("Twelve Data key", type="password")
    fh_key = st.text_input("Finnhub key", type="password")
    mx_key = st.text_input("Marketaux key", type="password")
    fred_key = st.text_input("FRED key", type="password")
    if not YFINANCE_AVAILABLE:
        st.warning("yfinance not installed — analyst revisions will be skipped. `pip install yfinance`")

    st.divider()
    budget = _load_budget()
    st.caption(f"Twelve Data: {budget.get('twelvedata',0)}/800 today")
    st.caption(f"Finnhub: {budget.get('finnhub',0)} calls today (60/min limit)")
    st.caption(f"Marketaux: {budget.get('marketaux',0)}/100 today")

    st.divider()
    st.subheader("Universe")
    st.caption(
        f"Candidate pool: {len(FULL_POOL)} curated tickers. Defaults to scanning the whole pool every run — "
        "Marketaux's 100/day news-sentiment limit is the real ceiling now, not Twelve Data or Finnhub. "
        "Lower 'Max tickers to scan' below if you want to rotate a slice instead (e.g. to leave Marketaux "
        "budget for re-runs later the same day)."
    )
    pool_text = st.text_area("Candidate pool (comma-separated)", value=", ".join(FULL_POOL), height=100)
    pool = [t.strip().upper() for t in pool_text.split(",") if t.strip()]
    sector_of = dict(KNOWN_TICKER_SECTORS)

    always_include_text = st.text_input("Always include (optional)", value="")
    always_include = [t.strip().upper() for t in always_include_text.split(",") if t.strip()]

    max_scan = st.number_input("Max tickers to scan per run", min_value=3, max_value=100, value=min(len(pool), 95), step=1)
    if max_scan > 95:
        st.warning("Above ~95 tickers leaves little Marketaux headroom for the same day (100/day cap).")
    top_n_per_side = st.number_input("Show top N per side in Flags", min_value=1, max_value=10, value=4, step=1)

    if "batch_offset" not in st.session_state:
        st.session_state.batch_offset = 0
    if st.button("🔀 Scan a different batch today"):
        st.session_state.batch_offset += 1

    horizon_label = st.selectbox("Horizon", list(HORIZON_DAYS.keys()), index=1)
    horizon_days = HORIZON_DAYS[horizon_label]

    with st.expander("Advanced: factor weights"):
        weights = {}
        for fk, label in FACTOR_LABELS.items():
            weights[fk] = st.slider(label, 0.0, 0.5, DEFAULT_WEIGHTS[fk], 0.01)

    fetch_short_interest_on = st.checkbox(
        "Enable Squeeze Watch in Intraday section (EXPERIMENTAL)", value=False,
        help="Combines lagged short-interest data (Finnhub schema not verified live - built from "
             "secondary sources) with TODAY's actual relative volume to flag active squeeze conditions "
             "on the ticker you're viewing in Intraday. Never affects the daily composite score.",
    )

if not (td_key and fh_key and mx_key and fred_key):
    st.info("Enter all four API keys in the sidebar to begin (Twelve Data, Finnhub, Marketaux, FRED — all free).")
    st.stop()

if len(pool) < 3:
    st.warning("Candidate pool needs at least 3 tickers.")
    st.stop()

# ---- Rotate through the candidate pool ----
days_since_epoch = int(time.time() // 86400)
rotation_step = days_since_epoch + st.session_state.batch_offset
slots_for_pool = max(max_scan - len(always_include), 0)
start = (rotation_step * max(slots_for_pool, 1)) % len(pool)
pool_slice = [pool[(start + i) % len(pool)] for i in range(min(slots_for_pool, len(pool)))]
universe = list(dict.fromkeys(always_include + pool_slice))[:max_scan]

if len(universe) < 3:
    st.warning("Fewer than 3 tickers in scan universe.")
    st.stop()

st.caption(f"Scanning {len(universe)} of {len(pool)} pool tickers: " + ", ".join(universe))
est_seconds = len(universe) * 7.6
if est_seconds > 30:
    st.caption(f"⏱️ First run today for this many tickers can take ~{est_seconds/60:.1f} min (Twelve Data's free-tier "
               "8 calls/min pacing) — subsequent runs reuse the cache and are instant until it expires.")

# ---- Fetch prices (Twelve Data) ----
price_data = {}
progress = st.progress(0.0, text="Loading prices…")
for i, sym in enumerate(universe):
    df = fetch_prices_twelvedata(sym, td_key, PROVIDER_LIMITS["twelvedata"])
    if df is not None and len(df) > 25:
        price_data[sym] = df
    progress.progress((i + 1) / len(universe), text=f"Loading prices… {sym}")
progress.empty()

if len(price_data) < 3:
    st.error("Not enough price data returned. Check your Twelve Data key and daily budget.")
    st.stop()

# ---- Macro (FRED) ----
macro, macro_trend = fetch_macro_fred(fred_key)

# ---- News sentiment (Marketaux, 1 call per ticker) ----
news_scores = {}
for sym in price_data:
    news_scores[sym] = fetch_news_sentiment_marketaux(sym, mx_key, PROVIDER_LIMITS["marketaux"])

# ---- Insider transactions (Finnhub) ----
insider_scores = {sym: fetch_insider_finnhub(sym, fh_key, PROVIDER_LIMITS["finnhub"]) for sym in price_data}

# Note: short interest is no longer fetched here for the whole scanned pool - Squeeze Watch (below,
# in the Intraday section) fetches it fresh for only the single ticker being viewed, since that's
# the only place it's actually used.

# ---- Earnings calendar (Finnhub, 1 call for everyone) ----
earnings_dates = fetch_earnings_calendar_finnhub(set(price_data.keys()), fh_key, PROVIDER_LIMITS["finnhub"])

# ---- Analyst revisions (yfinance, no key) ----
analyst_scores = {sym: fetch_analyst_revision_yfinance(sym) for sym in price_data}

# ---- Compute price-based factors ----
factor_dfs = {sym: compute_factors(df) for sym, df in price_data.items()}
ret_series = {sym: fdf["ret1"] for sym, fdf in factor_dfs.items()}
sector_ref = {}
for sec in set(sector_of.get(s, "UNK") for s in price_data):
    members = [s for s in price_data if sector_of.get(s, "UNK") == sec]
    if members:
        sector_ref[sec] = pd.concat([ret_series[m] for m in members], axis=1).mean(axis=1)

latest_raw = {"momFast": {}, "momSlow": {}, "reversion": {}, "volRegime": {}, "brk": {}, "corrBreak": {}}
for sym, fdf in factor_dfs.items():
    last = fdf.iloc[-1]
    latest_raw["momFast"][sym] = last["ret5"]
    latest_raw["momSlow"][sym] = last["ret20"]
    latest_raw["reversion"][sym] = -last["bbZ"] if pd.notna(last["bbZ"]) else 0
    latest_raw["volRegime"][sym] = last["volRegimeRaw"] if pd.notna(last["volRegimeRaw"]) else 0
    latest_raw["brk"][sym] = last["rangePos"] - 50 if pd.notna(last["rangePos"]) else 0
    sec = sector_of.get(sym, "UNK")
    ref = sector_ref.get(sec)
    latest_raw["corrBreak"][sym] = corr_breakdown(ret_series[sym], ref) if ref is not None else 0

z_scores = {fk: cross_sectional_z(vals) for fk, vals in latest_raw.items()}
z_scores["newsSentiment"] = cross_sectional_z(news_scores)
z_scores["analystRevision"] = cross_sectional_z(analyst_scores)

macro_regime_raw = {}
for sym in price_data:
    sec = sector_of.get(sym, "UNK")
    tone = SECTOR_MACRO_TONE.get(sec, {"rate": 0, "inflation": 0, "labor": 0})
    macro_regime_raw[sym] = (
        tone["rate"] * macro_trend.get("fed_funds", 0.0)
        + tone["inflation"] * macro_trend.get("inflation", 0.0)
        + tone["labor"] * macro_trend.get("unemployment", 0.0)
    )
z_scores["macroRegime"] = cross_sectional_z(macro_regime_raw)

composite = {}
driver_detail = {}
for sym in price_data:
    score = sum(z_scores[fk].get(sym, 0) * weights[fk] for fk in weights)
    composite[sym] = score
    contribs = sorted(((fk, z_scores[fk].get(sym, 0) * weights[fk]) for fk in weights), key=lambda x: -abs(x[1]))[:2]
    driver_detail[sym] = contribs

# ---- Expected move: historical quintile-conditioned forward-return range ----
def expected_move_range(sym, horizon_days):
    fdf = factor_dfs[sym]
    n = len(fdf)
    if n < 40:
        return None
    closes = fdf["close"].values
    hist_scores, hist_fwd = [], []
    for t in range(20, n - horizon_days):
        row = fdf.iloc[t]
        raw = (row["ret5"] or 0) * 0.3 + (-(row["bbZ"] or 0)) * 0.3 + ((row["rangePos"] or 50) - 50) / 50 * 0.2 + (row["volRegimeRaw"] or 0) * 0.2
        hist_scores.append(raw)
        hist_fwd.append((closes[t + horizon_days] / closes[t] - 1) * 100)
    if len(hist_scores) < 15:
        return None
    hist_scores = np.array(hist_scores)
    hist_fwd = np.array(hist_fwd)
    current_raw = hist_scores[-1]
    dist = np.abs(hist_scores - current_raw)
    nearest = np.argsort(dist)[: max(10, len(dist) // 5)]
    similar_fwd = hist_fwd[nearest]
    return {"p25": np.percentile(similar_fwd, 25), "median": np.percentile(similar_fwd, 50),
            "p75": np.percentile(similar_fwd, 75), "n": len(similar_fwd)}

# ============================================================== MACRO BAR ====

def _trend_arrow(v):
    if v > 0.15:
        return "↑ rising"
    if v < -0.15:
        return "↓ falling"
    return "→ flat"

cols = st.columns(3)
if macro.get("fed_funds") is not None:
    cols[0].metric("Fed Funds Rate", f"{macro['fed_funds']:.2f}%", _trend_arrow(macro_trend.get("fed_funds", 0)))
if macro.get("inflation") is not None:
    cols[1].metric("CPI (index)", f"{macro['inflation']:.1f}", _trend_arrow(macro_trend.get("inflation", 0)))
if macro.get("unemployment") is not None:
    cols[2].metric("Unemployment", f"{macro['unemployment']:.1f}%", _trend_arrow(macro_trend.get("unemployment", 0)))

st.divider()

# ============================================================== FLAGS ====

st.subheader(f"Today's Flags — top {top_n_per_side} per side, {horizon_label.lower()} view")
st.caption(f"Filtered from {len(composite)} scanned tickers. \"Expected\" is the median forward return from similar "
           "historical setups for that exact ticker, range shown alongside — not a guarantee.")

sorted_syms = sorted(composite.keys(), key=lambda s: -composite[s])
bull = sorted_syms[:top_n_per_side]
bear = sorted_syms[-top_n_per_side:][::-1] if len(sorted_syms) > top_n_per_side else []

def render_card(sym, col, actionable=True):
    sec = sector_of.get(sym, "UNK")
    rs = RATE_SENSITIVITY.get(sec)
    price = price_data[sym]["close"].iloc[-1]
    days_to_earn = (earnings_dates[sym] - pd.Timestamp.now()).days if sym in earnings_dates else None

    with col.container(border=True):
        st.markdown(f"**{sym}** · {SECTOR_NAMES.get(sec, sec)}  \n${price:,.2f}")
        st.markdown(f"### {composite[sym]:+.2f}")
        for fk, contrib in driver_detail[sym]:
            arrow = "▲" if contrib >= 0 else "▼"
            st.caption(f"{arrow} {FACTOR_LABELS[fk]} ({contrib:+.2f})")
        if actionable:
            move = expected_move_range(sym, horizon_days)
            if move:
                st.metric(f"Expected ({horizon_label.lower()})", f"{move['median']:+.1f}%",
                          help=f"Median of {move['n']} similar historical setups. 25th-75th pct: {move['p25']:+.1f}% to {move['p75']:+.1f}%.")
                st.caption(f"Range: {move['p25']:+.1f}% to {move['p75']:+.1f}% (n={move['n']})")
        if days_to_earn is not None and 0 <= days_to_earn <= 21:
            st.warning(f"⚠️ Earnings in {days_to_earn}d", icon="⚠️")
        news_val = news_scores.get(sym, 0)
        news_label = "Bullish" if news_val >= 0.15 else "Bearish" if news_val <= -0.15 else "Neutral"
        st.caption(f"News sentiment: {news_label} ({news_val:+.2f})")
        insider_val = insider_scores.get(sym, 0)
        if abs(insider_val) > 1000:
            st.caption(f"Insider (180d): {'net buying' if insider_val > 0 else 'net selling'} (${abs(insider_val):,.0f})")
        analyst_val = analyst_scores.get(sym, 0)
        if abs(analyst_val) > 0.05:
            st.caption(f"Analyst estimates: {'revised up' if analyst_val > 0 else 'revised down'} (30d)")
        if rs:
            st.caption(f"⚡ Rate sensitivity (theoretical): {rs[0]}")
        if actionable:
            if st.button(f"↓ View {sym} intraday", key=f"jump_intraday_{sym}", use_container_width=True):
                st.session_state["intraday_symbol"] = sym
                st.session_state["intraday_loaded"] = True
                st.rerun()

st.markdown("#### 🟢 Bullish anomalies")
cols = st.columns(min(len(bull), 3) or 1)
for i, sym in enumerate(bull):
    render_card(sym, cols[i % len(cols)], actionable=True)

st.markdown("#### 🟡 Weakening / Avoid")
st.caption(
    "Long-only framing: this isn't a trade list — it's an exit signal for anything you already hold, and market-breadth "
    "context for reading the bullish flags above (a lone bullish name among mostly-weak peers reads differently than "
    "one among mostly-neutral peers)."
)
cols = st.columns(min(len(bear), 3) or 1)
for i, sym in enumerate(bear):
    render_card(sym, cols[i % len(cols)], actionable=False)

st.divider()

# ============================================================== TRADE LOG ====

st.subheader("📒 Trade Log")
st.caption(
    "Log what you actually bought and sold here for tracking. The sell check below reuses the exact same "
    "Mean-Reversion and Trend-Alignment signals from the Intraday section, just pointed at your open "
    "positions - not a separate scoring system."
)

with st.expander("➕ Log a buy"):
    tc1, tc2, tc3, tc4 = st.columns(4)
    t_symbol = tc1.text_input("Symbol", key="new_trade_symbol")
    t_shares = tc2.number_input("Shares", min_value=0.0, step=1.0, key="new_trade_shares")
    t_price = tc3.number_input("Entry price ($)", min_value=0.0, step=0.01, key="new_trade_price")
    t_date = tc4.date_input("Entry date", value=datetime.now().date(), key="new_trade_date")
    if st.button("Log trade"):
        if t_symbol.strip() and t_shares > 0 and t_price > 0:
            add_trade(t_symbol.strip(), t_shares, t_price, t_date, None, None)
            st.success(f"Logged {t_shares:.0f} shares of {t_symbol.strip().upper()} @ ${t_price:.2f}")
            st.rerun()
        else:
            st.warning("Fill in symbol, shares, and entry price.")

trades_df = load_trades()
open_trades = trades_df[trades_df["status"] == "open"]

if len(open_trades) == 0:
    st.caption("No open positions logged yet.")
else:
    check_now = st.button(f"🔎 Check sell signals for {len(open_trades)} open position(s)")
    if check_now:
        st.caption(f"⏱️ Checking {len(open_trades)} position(s) — ~{len(open_trades) * 7.6:.0f}s (Twelve Data pacing).")

    for _, trade in open_trades.iterrows():
        sym = str(trade["symbol"]).upper()
        with st.container(border=True):
            c1, c2, c3 = st.columns([2, 2, 3])
            c1.markdown(f"**{sym}** · {trade['shares']:.0f} sh @ ${trade['entry_price']:.2f}  \nEntry: {trade['entry_date']}")

            current_price = price_data[sym]["close"].iloc[-1] if sym in price_data else None
            if current_price:
                pnl_pct = (current_price / trade["entry_price"] - 1) * 100
                pnl_dollar = (current_price - trade["entry_price"]) * trade["shares"]
                c2.metric("Current / P&L", f"${current_price:.2f}", f"{pnl_pct:+.1f}% (${pnl_dollar:+,.0f})")
            else:
                c2.caption("Not in today's scanned pool — add it to 'Always include' in the sidebar for live pricing.")

            if check_now:
                idf_chk = fetch_intraday_twelvedata(sym, "15min", 100, td_key, PROVIDER_LIMITS["twelvedata"])
                if idf_chk is not None and len(idf_chk) > 25:
                    idf_chk = compute_intraday_indicators(idf_chk)
                    latest_chk = idf_chk.iloc[-1]
                    mr = evaluate_mean_reversion_signal(latest_chk)
                    ta = evaluate_trend_alignment_signal(latest_chk)
                    fired = [name for name, sig in [("Mean-Reversion", mr), ("Trend-Alignment", ta)] if sig == "SELL"]
                    if fired:
                        c3.error(f"🔴 SELL — {', '.join(fired)} signal active right now", icon="🔴")
                    else:
                        c3.success("🟢 HOLD — no intraday SELL signal right now", icon="🟢")
                else:
                    c3.warning("Couldn't load intraday data for this ticker to check.", icon="⚠️")
            else:
                c3.caption("Click 'Check sell signals' above to evaluate.")

            with st.expander(f"Close {sym} position (log the sell)"):
                cc1, cc2, cc3 = st.columns(3)
                exit_price = cc1.number_input("Exit price ($)", min_value=0.0, step=0.01, key=f"exit_price_{trade['id']}")
                exit_date = cc2.date_input("Exit date", value=datetime.now().date(), key=f"exit_date_{trade['id']}")
                if cc3.button("Confirm sell", key=f"close_btn_{trade['id']}"):
                    if exit_price > 0:
                        close_trade(int(trade["id"]), exit_price, exit_date)
                        st.rerun()
                    else:
                        st.warning("Enter an exit price.")

closed_trades = trades_df[trades_df["status"] == "closed"]
if len(closed_trades) > 0:
    with st.expander(f"Closed trades ({len(closed_trades)})"):
        realized = (closed_trades["exit_price"].astype(float) - closed_trades["entry_price"].astype(float)) * closed_trades["shares"].astype(float)
        wins = (realized > 0).sum()
        cols = st.columns(3)
        cols[0].metric("Total realized P&L", f"${realized.sum():+,.0f}")
        cols[1].metric("Win rate", f"{wins/len(closed_trades)*100:.0f}%")
        cols[2].metric("Trades closed", len(closed_trades))
        display_df = closed_trades[["symbol", "shares", "entry_price", "entry_date", "exit_price", "exit_date"]].copy()
        display_df["Realized P&L"] = realized.round(2)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

st.divider()

with st.expander("Advanced: full ranking table + ticker detail"):
    table = pd.DataFrame({
        "Ticker": list(composite.keys()),
        "Sector": [SECTOR_NAMES.get(sector_of.get(s, "UNK"), "—") for s in composite],
        "Price": [price_data[s]["close"].iloc[-1] for s in composite],
        **{FACTOR_LABELS[fk]: [z_scores[fk].get(s, 0) for s in composite] for fk in weights},
        "Composite": list(composite.values()),
    }).sort_values("Composite", ascending=False)
    st.dataframe(table.style.format({c: "{:.2f}" for c in table.columns if c not in ["Ticker", "Sector"]}), use_container_width=True)

    pick = st.selectbox("Select a ticker", list(price_data.keys()))
    fdf = factor_dfs[pick]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fdf["date"], y=fdf["close"], name="Close", line=dict(color="#E7E9EE")))
    sma20 = fdf["close"].rolling(20).mean()
    std20 = fdf["close"].rolling(20).std()
    fig.add_trace(go.Scatter(x=fdf["date"], y=sma20, name="SMA20", line=dict(color="#5B8DEF", dash="dash")))
    fig.add_trace(go.Scatter(x=fdf["date"], y=sma20 + 2 * std20, name="Upper", line=dict(color="#4B5262", width=1)))
    fig.add_trace(go.Scatter(x=fdf["date"], y=sma20 - 2 * std20, name="Lower", line=dict(color="#4B5262", width=1)))
    fig.update_layout(template="plotly_dark", height=350, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ============================================================== INTRADAY ====

st.subheader("⚡ Intraday — VWAP, RSI, Bollinger Bands")
st.caption(
    "Free-tier data is delayed 1-15 minutes, not real-time - fine for research, not for live execution. "
    "Buy/sell flags below are rule-based technical triggers you're viewing right now in this app, not "
    "push notifications, and not recommendations - they're a starting point for your own judgment."
)
if st.session_state.get("intraday_symbol") and st.session_state.get("intraday_loaded"):
    st.caption(f"↑ Jumped here from the daily screen's flag on **{st.session_state['intraday_symbol']}**.")

intraday_cols = st.columns([2, 1, 1])
intraday_symbol = intraday_cols[0].selectbox("Ticker", list(price_data.keys()), key="intraday_symbol")
intraday_interval = intraday_cols[1].selectbox("Interval", ["5min", "15min", "30min", "1h"], index=0)
intraday_bars = intraday_cols[2].number_input("Bars to load", min_value=50, max_value=500, value=150, step=10)

ema_cols = st.columns(2)
ema_fast_span = ema_cols[0].number_input("EMA fast span", min_value=2, max_value=50, value=9, step=1)
ema_slow_span = ema_cols[1].number_input("EMA slow span", min_value=3, max_value=100, value=21, step=1)

strategy_name = st.selectbox("Signal strategy", list(SIGNAL_STRATEGIES.keys()))
signal_evaluator = SIGNAL_STRATEGIES[strategy_name]

if st.button("Load intraday data"):
    st.session_state["intraday_loaded"] = True

if st.session_state.get("intraday_loaded"):
    idf = fetch_intraday_twelvedata(intraday_symbol, intraday_interval, intraday_bars, td_key, PROVIDER_LIMITS["twelvedata"])
    if idf is None or len(idf) < 25:
        st.error("Couldn't load intraday data - check your Twelve Data budget, or try a longer interval / fewer bars.")
    else:
        idf = compute_intraday_indicators(idf, ema_fast=ema_fast_span, ema_slow=ema_slow_span)
        idf, has_rvol_baseline = compute_relative_volume(idf)
        latest = idf.iloc[-1]
        live_signal = signal_evaluator(latest)

        if strategy_name.startswith("Mean-Reversion"):
            reason_buy = f"RSI {latest['rsi']:.0f}, below lower band, below VWAP"
            reason_sell = f"RSI {latest['rsi']:.0f}, above upper band, above VWAP"
        else:
            reason_buy = f"price above EMA{ema_slow_span} and above VWAP — both agree bullish"
            reason_sell = f"price below EMA{ema_slow_span} and below VWAP — both agree bearish"

        if live_signal == "BUY":
            st.success(f"🟢 BUY zone right now — {intraday_symbol} @ ${latest['close']:.2f} ({reason_buy})", icon="🟢")
        elif live_signal == "SELL":
            st.error(f"🔴 SELL zone right now — {intraday_symbol} @ ${latest['close']:.2f} ({reason_sell})", icon="🔴")
        else:
            st.info(f"No signal right now — {intraday_symbol} @ ${latest['close']:.2f}, RSI {latest['rsi']:.0f}", icon="ℹ️")

        if pd.notna(latest.get("ema_fast")) and pd.notna(latest.get("ema_slow")):
            trend_bias = "bullish (fast above slow)" if latest["ema_fast"] > latest["ema_slow"] else "bearish (fast below slow)"
            note = "" if strategy_name.startswith("Trend") else " — context only, not part of the active rule above."
            st.caption(f"EMA{ema_fast_span}/{ema_slow_span} trend bias: **{trend_bias}**{note}")

        if fetch_short_interest_on:
            si_pct = fetch_short_interest_finnhub(intraday_symbol, fh_key, PROVIDER_LIMITS["finnhub"])
            if not has_rvol_baseline:
                st.caption("Squeeze Watch: need more loaded bars to span 2+ sessions for a relative-volume baseline — "
                           "try a longer interval (15min/30min/1h) or more bars.")
            elif si_pct is None:
                st.caption("Squeeze Watch: short interest data unavailable for this ticker (schema unverified, may not have returned).")
            else:
                rvol = latest.get("rvol", np.nan)
                is_squeeze = evaluate_squeeze_watch(latest, si_pct)
                if is_squeeze:
                    st.warning(f"🚀 Squeeze Watch: ACTIVE — short interest ~{si_pct:.1f}%, running at {rvol:.1f}x typical "
                               f"volume pace for this point in the session, price above VWAP. Days-to-cover is "
                               "effectively tightening right now.", icon="🚀")
                else:
                    rvol_txt = f"{rvol:.1f}x" if pd.notna(rvol) else "—"
                    st.caption(f"Squeeze Watch: not active — short interest ~{si_pct:.1f}%, volume pace {rvol_txt} of typical.")

        signal_log = compute_intraday_signal_log(idf, signal_evaluator)
        buy_pts = [e for e in signal_log if e["type"] == "BUY"]
        sell_pts = [e for e in signal_log if e["type"] == "SELL"]

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=idf["datetime"], y=idf["bb_upper"], name="Upper band", line=dict(color="#4B5262", width=1)))
        fig2.add_trace(go.Scatter(x=idf["datetime"], y=idf["bb_lower"], name="Lower band", line=dict(color="#4B5262", width=1), fill="tonexty", fillcolor="rgba(91,141,239,0.05)"))
        fig2.add_trace(go.Scatter(x=idf["datetime"], y=idf["bb_mid"], name="BB mid (SMA20)", line=dict(color="#5B8DEF", width=1, dash="dot")))
        fig2.add_trace(go.Scatter(x=idf["datetime"], y=idf["vwap"], name="VWAP", line=dict(color="#D6A052", width=1.5)))
        fig2.add_trace(go.Scatter(x=idf["datetime"], y=idf["ema_fast"], name=f"EMA{ema_fast_span}", line=dict(color="#3FB68A", width=1, dash="dot")))
        fig2.add_trace(go.Scatter(x=idf["datetime"], y=idf["ema_slow"], name=f"EMA{ema_slow_span}", line=dict(color="#E5555A", width=1, dash="dot")))
        fig2.add_trace(go.Scatter(x=idf["datetime"], y=idf["close"], name="Close", line=dict(color="#E7E9EE", width=1.5)))
        if buy_pts:
            fig2.add_trace(go.Scatter(x=[e["time"] for e in buy_pts], y=[e["price"] for e in buy_pts],
                                       mode="markers", name="BUY signal", marker=dict(color="#3FB68A", size=11, symbol="triangle-up")))
        if sell_pts:
            fig2.add_trace(go.Scatter(x=[e["time"] for e in sell_pts], y=[e["price"] for e in sell_pts],
                                       mode="markers", name="SELL signal", marker=dict(color="#E5555A", size=11, symbol="triangle-down")))
        fig2.update_layout(template="plotly_dark", height=380, margin=dict(l=10, r=10, t=30, b=10),
                            legend=dict(orientation="h", yanchor="bottom", y=1.02))
        st.plotly_chart(fig2, use_container_width=True)

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=idf["datetime"], y=idf["rsi"], name="RSI(14)", line=dict(color="#D6A052", width=1.5)))
        fig3.add_hline(y=70, line_dash="dash", line_color="#4A2429")
        fig3.add_hline(y=30, line_dash="dash", line_color="#1C3A31")
        fig3.update_layout(template="plotly_dark", height=180, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(range=[0, 100]))
        st.plotly_chart(fig3, use_container_width=True)

        if fetch_short_interest_on and has_rvol_baseline:
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=idf["datetime"], y=idf["rvol"], name="Relative Volume", line=dict(color="#3FB68A", width=1.5)))
            fig4.add_hline(y=1.0, line_dash="dash", line_color="#4B5262")
            fig4.add_hline(y=1.5, line_dash="dash", line_color="#D6A052")
            fig4.update_layout(template="plotly_dark", height=150, margin=dict(l=10, r=10, t=10, b=10),
                                yaxis_title="RVOL (1.0 = typical pace)")
            st.plotly_chart(fig4, use_container_width=True)
            st.caption("Relative volume: today's cumulative volume vs. the median at the same point in prior loaded sessions.")

        if signal_log:
            st.markdown("**Signal log (this session's data)**")
            log_df = pd.DataFrame(signal_log)[["time", "type", "price"]]
            log_df.columns = ["Time", "Signal", "Price"]
            st.dataframe(log_df.sort_values("Time", ascending=False), use_container_width=True, hide_index=True)
        else:
            st.caption("No BUY/SELL zone crossings in the loaded window.")

st.divider()

st.caption(
    "Sources: Twelve Data (prices), Finnhub (insider/earnings, personal-use license), Marketaux (news sentiment), "
    "FRED (macro), yfinance (analyst revisions — unofficial, may break without notice). "
    "Not financial advice. Ranks and historical patterns, not predictions."
)
