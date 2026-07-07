"""
data_ingestion.py
=================
Fetches historical price data from Yahoo Finance and computes the two
inputs required by QUBOBuilder:

    mu    — vector of mean daily log-returns, shape (N,)
    sigma — daily covariance matrix of log-returns, shape (N, N)

Public API
----------
fetch_prices(tickers, start, end)          -> pd.DataFrame
compute_log_returns(prices)               -> pd.DataFrame
compute_mu_sigma(log_returns)             -> (mu, sigma, tickers)
load_portfolio_data(tickers, start, end)  -> (mu, sigma, tickers, log_returns)

Preset ticker lists
-------------------
TICKERS_TECH_ENERGY   10-15 major stocks  (dev / local-simulator scale)
TICKERS_DJIA          30 DJIA components  (mid scale)
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Preset ticker baskets
# ---------------------------------------------------------------------------

# 15 large-cap Tech + Energy stocks — good starting point for local QAOA
TICKERS_TECH_ENERGY: list[str] = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "TSLA", "AVGO", "ORCL", "INTC",
    "XOM",  "CVX",  "COP",  "SLB",  "EOG",
]

# 30 Dow Jones Industrial Average components (as of 2024)
TICKERS_DJIA: list[str] = [
    "AAPL", "AMGN", "AXP",  "BA",   "CAT",
    "CRM",  "CSCO", "CVX",  "DIS",  "DOW",
    "GS",   "HD",   "HON",  "IBM",  "INTC",
    "JNJ",  "JPM",  "KO",   "MCD",  "MMM",
    "MRK",  "MSFT", "NKE",  "PG",   "TRV",
    "UNH",  "V",    "VZ",   "WBA",  "WMT",
]

# ---------------------------------------------------------------------------
# Step 1 — Fetch adjusted closing prices
# ---------------------------------------------------------------------------

def fetch_prices(
    tickers: list[str],
    start: str = "2022-01-01",
    end: str   = "2024-01-01",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """
    Download daily adjusted closing prices from Yahoo Finance.

    Parameters
    ----------
    tickers : list[str]
        List of Yahoo Finance ticker symbols.
    start : str
        Start date in "YYYY-MM-DD" format (inclusive).
    end : str
        End date   in "YYYY-MM-DD" format (exclusive).
    auto_adjust : bool
        Whether to use split/dividend-adjusted prices.  Default True.

    Returns
    -------
    prices : pd.DataFrame
        DataFrame of shape (trading_days, N) with columns = tickers.
        Any ticker that could not be fetched is dropped with a warning.
    """
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
    )

    # yfinance returns MultiIndex columns when >1 ticker is requested
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]] if "Close" in raw.columns else raw

    # Drop any ticker whose entire column is NaN (delisted / bad symbol)
    missing = prices.columns[prices.isna().all()].tolist()
    if missing:
        warnings.warn(
            f"Dropping tickers with no data: {missing}",
            stacklevel=2,
        )
        prices = prices.drop(columns=missing)

    # Forward-fill then drop rows still containing NaN (e.g. first row)
    prices = prices.ffill().dropna()

    if prices.empty:
        raise ValueError(
            "No price data returned. Check ticker symbols and date range."
        )

    print(f"Fetched prices for {len(prices.columns)} assets "
          f"over {len(prices)} trading days ({start} → {end}).")
    return prices


# ---------------------------------------------------------------------------
# Step 2 — Compute log-returns
# ---------------------------------------------------------------------------

def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Convert a price DataFrame into daily log-returns.

        r_{t,n} = log(P_{t,n} / P_{t-1,n})

    This is equivalent to  log(1 + simple_return)  and is the standard
    input for Markowitz-style covariance estimation.

    Parameters
    ----------
    prices : pd.DataFrame
        Output of fetch_prices().

    Returns
    -------
    log_returns : pd.DataFrame
        Same shape as prices minus one row (first row is dropped).
    """
    # np.log(P_t / P_{t-1})  — identical to log(1 + pct_change) for small r
    log_returns = np.log(prices / prices.shift(1)).dropna()
    return log_returns


# ---------------------------------------------------------------------------
# Step 3 — Compute μ and Σ
# ---------------------------------------------------------------------------

def compute_mu_sigma(
    log_returns: pd.DataFrame,
    cov_method: str = "standard",
    min_periods: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Compute expected returns vector μ and covariance matrix Σ.

    Parameters
    ----------
    log_returns : pd.DataFrame
        Output of compute_log_returns().
    cov_method : {"standard", "ledoit_wolf"}
        Covariance estimator.  "ledoit_wolf" applies sklearn's shrinkage
        estimator — more stable for high-dimensional problems (S&P500).
        Falls back to "standard" if sklearn is not installed.
    min_periods : int, optional
        Minimum number of observations required for the covariance
        estimate.  Defaults to len(log_returns) // 2.

    Returns
    -------
    mu : ndarray, shape (N,)
        Mean daily log-return per asset.
    sigma : ndarray, shape (N, N)
        Daily covariance matrix (symmetric, positive semi-definite).
    tickers : list[str]
        Ordered list of ticker names corresponding to axis 0 of mu/sigma.
    """
    tickers = list(log_returns.columns)

    mu = log_returns.mean().to_numpy(dtype=float)

    if cov_method == "ledoit_wolf":
        try:
            from sklearn.covariance import LedoitWolf
            lw = LedoitWolf(assume_centered=False)
            sigma = lw.fit(log_returns.to_numpy()).covariance_
            print("Covariance estimated via Ledoit–Wolf shrinkage.")
        except ImportError:
            warnings.warn(
                "scikit-learn not found — falling back to standard covariance.",
                stacklevel=2,
            )
            sigma = log_returns.cov().to_numpy(dtype=float)
    else:
        sigma = log_returns.cov().to_numpy(dtype=float)

    # Symmetrise (guards against tiny floating-point asymmetries)
    sigma = (sigma + sigma.T) / 2.0

    return mu, sigma, tickers


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def load_portfolio_data(
    tickers: list[str],
    start: str = "2022-01-01",
    end:   str = "2024-01-01",
    cov_method: str = "standard",
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """
    One-call pipeline: fetch → log-returns → μ, Σ.

    Returns
    -------
    mu          : ndarray (N,)
    sigma       : ndarray (N, N)
    tickers     : list[str]
    log_returns : pd.DataFrame   (kept for diagnostics / plotting)
    """
    prices      = fetch_prices(tickers, start=start, end=end)
    log_returns = compute_log_returns(prices)
    mu, sigma, tickers_clean = compute_mu_sigma(log_returns, cov_method=cov_method)

    print(f"\nPortfolio inputs ready:")
    print(f"  Assets  : {len(tickers_clean)}")
    print(f"  μ range : [{mu.min():.6f}, {mu.max():.6f}]  (daily)")
    print(f"  σ_diag  : [{np.sqrt(np.diag(sigma)).min():.4f}, "
          f"{np.sqrt(np.diag(sigma)).max():.4f}]  (daily vol)")

    return mu, sigma, tickers_clean, log_returns


# ---------------------------------------------------------------------------
# Annualisation helpers  (252 trading days per year)
# ---------------------------------------------------------------------------

TRADING_DAYS = 252

def annualise_returns(mu_daily: np.ndarray) -> np.ndarray:
    """Convert daily mean log-returns to annualised returns."""
    return mu_daily * TRADING_DAYS

def annualise_volatility(sigma_daily: np.ndarray) -> np.ndarray:
    """Convert a daily covariance matrix to an annualised one."""
    return sigma_daily * TRADING_DAYS

def annualise_vol_scalar(daily_vol: float) -> float:
    """Convert a scalar daily volatility to annualised."""
    return daily_vol * np.sqrt(TRADING_DAYS)
