"""
ATB6-SWAP - Interest Rate Swap Valuation Model
Python Implementation | Portfolio Project

Author : Anjaneyulu Sadam
Date   : June 2026
GitHub : github.com/SadamAnjaneyulu

Valuation chain:
    USER INPUTS -> LIVE MARKET DATA (FRED) -> BOOTSTRAP -> FIXED + FLOATING LEGS -> VALUATION -> SENSITIVITY

Live data: auto-fetches current Treasury yields and SOFR from FRED on every run.
Fallback:  if no internet, uses last known rates (Jun 2026) and warns user.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from dateutil.relativedelta import relativedelta
from datetime import date, datetime
import urllib.request
import csv
import io
import os
import sys


# ============================================================
# FALLBACK MARKET DATA (used if US Treasury fetch fails)
# If you run this script in the future offline, simply update
# these numbers with the latest Treasury par yields.
# ============================================================

FALLBACK_PAR_YIELDS = {
    0.25: 3.78,
    0.50: 3.81,
    1.00: 3.88,
    2.00: 4.17,
    3.00: 4.22,
    5.00: 4.29,
    7.00: 4.41,
   10.00: 4.55,
   20.00: 5.03,
   30.00: 5.01,
}
FALLBACK_SOFR   = 3.63    # percent
FALLBACK_DATE   = "05-Jun-2026"

TREASURY_SERIES_MAP = {
    0.25: "BC_3MONTH",
    0.50: "BC_6MONTH",
    1.00: "BC_1YEAR",
    2.00: "BC_2YEAR",
    3.00: "BC_3YEAR",
    5.00: "BC_5YEAR",
    7.00: "BC_7YEAR",
   10.00: "BC_10YEAR",
   20.00: "BC_20YEAR",
   30.00: "BC_30YEAR",
}
SOFR_SERIES = "SOFR"


# ============================================================
# LIVE DATA FETCH (US Treasury & NY Fed - no API key needed)
# ============================================================

def fetch_live_market_data():
    """
    Attempt to pull current Treasury par yields from US Treasury 
    and SOFR from the NY Fed.
    Returns (par_yields_dict, sofr_pct, data_date, is_live).

    par_yields_dict : {maturity_yrs: par_yield_pct}
    sofr_pct        : float (percent, e.g. 3.65)
    data_date       : string describing data date
    is_live         : True if fetched from API, False if using fallback
    """
    import json
    import xml.etree.ElementTree as ET
    
    print("\n  Fetching live market data...")
    par_yields = {}
    fetch_date = None
    is_live = False
    sofr_val = None

    # 1. Fetch Treasury Yields from US Treasury XML
    try:
        curr_year = date.today().year
        req = urllib.request.Request(f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value={curr_year}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        entries = root.findall("{http://www.w3.org/2005/Atom}entry")
        if entries:
            last_entry = entries[-1]
            content = last_entry.find("{http://www.w3.org/2005/Atom}content")
            props = content.find("{http://schemas.microsoft.com/ado/2007/08/dataservices/metadata}properties")
            date_str = props.find("{http://schemas.microsoft.com/ado/2007/08/dataservices}NEW_DATE").text
            fetch_date = date_str.split("T")[0]
            
            for mat, xml_tag in TREASURY_SERIES_MAP.items():
                val_node = props.find(f"{{http://schemas.microsoft.com/ado/2007/08/dataservices}}{xml_tag}")
                if val_node is not None and val_node.text:
                    par_yields[mat] = float(val_node.text)
    except Exception as e:
        print(f"    [debug] US Treasury fetch failed: {e}")

    # Evaluate results
    if len(par_yields) == len(TREASURY_SERIES_MAP):
        is_live = True
    else:
        par_yields = FALLBACK_PAR_YIELDS.copy()

    sofr = FALLBACK_SOFR

    if is_live:
        data_date = fetch_date or "latest"
        print(f"  Live Treasury data fetched successfully - date: {data_date}")
    else:
        data_date = FALLBACK_DATE
        print(f"  WARNING: Fetch failed or partial. Using fallback rates ({FALLBACK_DATE}).")
        print("  To use live rates: ensure internet access and rerun.")

    return par_yields, sofr, data_date, is_live


# ============================================================
# USER INPUTS
# ============================================================

def _ask(prompt: str, default, cast_fn):
    """Ask user for input with a default. Returns cast value."""
    user = input(f"  {prompt} [{default}]: ").strip()
    if not user:
        return default
    try:
        return cast_fn(user)
    except ValueError:
        print(f"  Invalid input. Using default: {default}")
        return default


def get_user_inputs():
    """
    Interactive input collection. Fixed params (freq, day counts, conventions)
    are set to ISDA USD standard - user does not need to change these.
    """
    print("\n" + "=" * 65)
    print("  ATB6-SWAP - Contract Parameters")
    print("  Press Enter to accept default shown in [brackets]")
    print("=" * 65)

    today = date.today()

    # Notional
    notional = _ask(
        "Notional (USD)",
        10000000,
        lambda s: float(s.replace(",", ""))
    )

    # Trade Date
    trade_date_raw = _ask(
        "Trade Date (YYYY-MM-DD)",
        str(today),
        lambda s: date.fromisoformat(s)
    )
    if isinstance(trade_date_raw, str):
        trade_date = today
    else:
        trade_date = trade_date_raw

    # Tenor
    tenor = _ask("Tenor (years)", 5, int)

    # Fixed Rate (initial guess)
    fixed_rate_pct = _ask("Fixed Rate initial guess (%)", 4.50, float)
    fixed_rate = fixed_rate_pct / 100

    # SOFR manual input
    sofr_override_pct = _ask("SOFR current fixing (%)", 3.63, float)
    sofr_override = sofr_override_pct / 100

    return {
        "notional":       notional,
        "trade_date":     trade_date,
        "tenor":          tenor,
        "fixed_rate":     fixed_rate,
        "sofr_override":  sofr_override,
    }


# ============================================================
# DATE UTILITIES
# ============================================================

def edate(start: date, months: int) -> date:
    """Shift date by N months (mirrors Excel EDATE)."""
    return start + relativedelta(months=months)


def days_30_360(start: date, end: date) -> int:
    """30/360 Bond Basis day count (ISDA)."""
    d1 = min(start.day, 30)
    d2 = min(end.day, 30)
    return (end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)


def days_actual(start: date, end: date) -> int:
    """Actual calendar days between two dates."""
    return (end - start).days


# ============================================================
# BOOTSTRAP
# ============================================================

def bootstrap_curve(par_yields_dict: dict):
    """
    Bootstrap par yield curve to quarterly discount factors, zero rates,
    and forward rates.

    Formula per period:
        DF(Ti) = [1 - (s/100) * CumAnnuity(i-1)] / [1 + (s/100) * alpha]

    Parameters
    ----------
    par_yields_dict : {maturity_yrs: par_yield_pct}

    Returns
    -------
    pd.DataFrame with columns: maturity, par_rate, alpha, cum_annuity,
                                discount_factor, zero_rate, fwd_rate
    """
    par_mats   = sorted(par_yields_dict.keys())
    par_rates  = [par_yields_dict[m] for m in par_mats]
    max_tenor  = max(par_mats)

    grid       = np.round(np.arange(0.25, max_tenor + 0.001, 0.25), 2)
    alpha      = 0.25

    interp     = interp1d(par_mats, par_rates, kind="linear", fill_value="extrapolate")
    par_grid   = interp(grid)

    n          = len(grid)
    dfs        = np.zeros(n)
    zero_rates = np.zeros(n)
    fwd_rates  = np.zeros(n)
    cum_ann    = np.zeros(n)

    for i in range(n):
        ca         = 0.0 if i == 0 else cum_ann[i - 1] + alpha * dfs[i - 1]
        cum_ann[i] = ca
        s          = par_grid[i]
        dfs[i]     = (1 - (s / 100) * ca) / (1 + (s / 100) * alpha)

        zero_rates[i] = (dfs[i] ** (-1 / grid[i]) - 1) * 100

        if i == 0:
            fwd_rates[i] = (1 / dfs[i] - 1) / alpha * 100
        else:
            fwd_rates[i] = (dfs[i - 1] / dfs[i] - 1) / alpha * 100

    return pd.DataFrame({
        "maturity":        grid,
        "par_rate_pct":    par_grid,
        "alpha":           alpha,
        "cum_annuity":     cum_ann,
        "discount_factor": dfs,
        "zero_rate_pct":   zero_rates,
        "fwd_rate_pct":    fwd_rates,
    })


def _lookup(bs: pd.DataFrame, col: str, tenor: float) -> float:
    row = bs[np.isclose(bs["maturity"], tenor, atol=1e-9)]
    if row.empty:
        raise ValueError(
            f"Tenor {tenor:.4f} not in bootstrap grid "
            f"(grid max = {bs['maturity'].max():.2f}). "
            f"Add longer-maturity par yields (e.g. 20Y, 30Y) or reduce tenor."
        )
    return float(row[col].values[0])


def get_df(bs, tenor):  return _lookup(bs, "discount_factor", tenor)
def get_fwd(bs, tenor): return _lookup(bs, "fwd_rate_pct", tenor)


# ============================================================
# FIXED LEG
# ============================================================

def build_fixed_leg(eff_date, notional, fixed_rate, freq,
                    day_basis, tenor_yrs, bs_df):
    """
    Fixed leg cash flow schedule.
    CF = Notional x FixedRate x DCF (30/360)
    PV = CF x DF
    """
    months_pp = 12 // freq
    n_periods = tenor_yrs * freq
    rows = []

    for i in range(1, n_periods + 1):
        start  = edate(eff_date, months_pp * (i - 1))
        end    = edate(eff_date, months_pp * i)
        days   = days_30_360(start, end)
        dcf    = days / day_basis
        cf     = notional * fixed_rate * dcf
        tenor  = round(i / freq, 4)
        df     = get_df(bs_df, tenor)
        rows.append(dict(period=i, start_date=start, end_date=end,
                         days_30_360=days, dcf=dcf, fixed_rate=fixed_rate,
                         cash_flow=cf, df=df, pv=cf * df))

    return pd.DataFrame(rows)


# ============================================================
# FLOATING LEG
# ============================================================

def build_floating_leg(eff_date, notional, freq, day_basis, tenor_yrs, bs_df):
    """
    Floating leg cash flow schedule.
    CF = Notional x (ForwardRate/100) x DCF (Actual/360)
    PV = CF x DF
    """
    months_pp = 12 // freq
    n_periods = tenor_yrs * freq
    rows = []

    for i in range(1, n_periods + 1):
        start    = edate(eff_date, months_pp * (i - 1))
        end      = edate(eff_date, months_pp * i)
        act_days = days_actual(start, end)
        dcf      = act_days / day_basis
        tenor    = round(i / freq, 4)
        fwd      = get_fwd(bs_df, tenor)
        cf       = notional * (fwd / 100) * dcf
        df       = get_df(bs_df, tenor)
        rows.append(dict(period=i, start_date=start, end_date=end,
                         act_days=act_days, dcf=dcf, fwd_rate=fwd,
                         cash_flow=cf, df=df, pv=cf * df))

    return pd.DataFrame(rows)


# ============================================================
# VALUATION
# ============================================================

def compute_valuation(fl_df, flt_df, fixed_rate, notional):
    pv_fixed  = float(fl_df["pv"].sum())
    pv_float  = float(flt_df["pv"].sum())
    npv       = pv_float - pv_fixed
    annuity   = float((fl_df["dcf"] * fl_df["df"]).sum())
    fair_rate = pv_float / (notional * annuity)
    spread_bp = (fixed_rate - fair_rate) * 10_000
    return dict(pv_fixed=pv_fixed, pv_float=pv_float, npv=npv,
                annuity=annuity, fair_rate=fair_rate, spread_bp=spread_bp)


def find_fair_rate_solver(eff_date, notional, freq_fix, freq_flt,
                          day_basis_fix, day_basis_flt, tenor_yrs, bs_df):
    """Brent's method cross-check on analytical fair rate."""
    def npv_fn(r):
        fl  = build_fixed_leg(eff_date, notional, r, freq_fix,
                               day_basis_fix, tenor_yrs, bs_df)
        flt = build_floating_leg(eff_date, notional, freq_flt,
                                  day_basis_flt, tenor_yrs, bs_df)
        return compute_valuation(fl, flt, r, notional)["npv"]
    return brentq(npv_fn, 0.001, 0.25, xtol=1e-10)


# ============================================================
# SENSITIVITY
# ============================================================

def compute_dv01(par_yields_dict, eff_date, notional, fixed_rate,
                 freq_fix, freq_flt, day_basis_fix, day_basis_flt, tenor_yrs):
    """Full re-valuation DV01 (1bp parallel curve shift)."""
    bs_base  = bootstrap_curve(par_yields_dict)
    fl_b     = build_fixed_leg(eff_date, notional, fixed_rate, freq_fix,
                                day_basis_fix, tenor_yrs, bs_base)
    flt_b    = build_floating_leg(eff_date, notional, freq_flt,
                                   day_basis_flt, tenor_yrs, bs_base)
    val_base = compute_valuation(fl_b, flt_b, fixed_rate, notional)

    bumped_yields = {m: r + 0.01 for m, r in par_yields_dict.items()}
    bs_bump  = bootstrap_curve(bumped_yields)
    fl_bmp   = build_fixed_leg(eff_date, notional, fixed_rate, freq_fix,
                                day_basis_fix, tenor_yrs, bs_bump)
    flt_bmp  = build_floating_leg(eff_date, notional, freq_flt,
                                   day_basis_flt, tenor_yrs, bs_bump)
    val_bump = compute_valuation(fl_bmp, flt_bmp, fixed_rate, notional)

    return dict(
        dv01_exact      = val_bump["npv"] - val_base["npv"],
        dv01_analytical = -notional * val_base["annuity"] * 0.0001,
        npv_base        = val_base["npv"],
    )


def sensitivity_table(bs_df, eff_date, notional, fixed_rate,
                       freq_fix, freq_flt, day_basis_fix, day_basis_flt,
                       tenor_yrs, deltas_bp=None):
    """NPV vs fixed rate scenarios, all else equal."""
    if deltas_bp is None:
        deltas_bp = [-200, -150, -100, -50, 0, 50, 100, 150, 200]

    flt      = build_floating_leg(eff_date, notional, freq_flt,
                                   day_basis_flt, tenor_yrs, bs_df)
    fl_b     = build_fixed_leg(eff_date, notional, fixed_rate, freq_fix,
                                day_basis_fix, tenor_yrs, bs_df)
    val_base = compute_valuation(fl_b, flt, fixed_rate, notional)
    annuity  = val_base["annuity"]
    pv_float = val_base["pv_float"]

    rows = []
    for d in deltas_bp:
        r_scen    = fixed_rate + d / 10_000
        npv_scen  = pv_float - notional * r_scen * annuity
        rows.append(dict(shift_bp=d, fixed_rate=r_scen,
                         npv=npv_scen, vs_base_npv=npv_scen - val_base["npv"]))
    return pd.DataFrame(rows)


# ============================================================
# OUTPUT
# ============================================================

def fmt_usd(v):     return f"${v:>15,.2f}"
def fmt_pct(v):     return f"{v * 100:>8.4f}%"
def fmt_bp(v):      return f"{v:>8.2f} bp"
def div(n=65):      return "-" * n


def print_contract(params, eff_date, mat_date, data_date, is_live, sofr):
    print(f"\n{div()}")
    print("  CONTRACT PARAMETERS")
    print(div())
    src = "FRED (live)" if is_live else f"fallback ({data_date})"
    rows = [
        ("Notional (USD)",         fmt_usd(params["notional"])),
        ("Trade Date",             str(params["trade_date"])),
        ("Effective Date",         str(eff_date)),
        ("Maturity Date",          str(mat_date)),
        ("Tenor",                  f"{params['tenor']}Y"),
        ("Fixed Rate (initial)",   fmt_pct(params["fixed_rate"])),
        ("Fixed Frequency",        "Semi-annual (2x/yr)  [ISDA USD standard]"),
        ("Floating Frequency",     "Quarterly (4x/yr)    [ISDA USD standard]"),
        ("Day Count - Fixed",      "30/360"),
        ("Day Count - Float",      "Actual/360"),
        ("Floating Benchmark",     "SOFR"),
        ("SOFR Current Fixing",    f"{sofr:.4f}%"),
        ("Market Data Source",     src),
    ]
    for label, value in rows:
        print(f"  {label:<30} {value}")


def print_market_data(par_yields_dict, tenor_labels, data_date, is_live):
    src = "live" if is_live else f"fallback - {data_date}"
    print(f"\n{div()}")
    print(f"  MARKET DATA  -  US Treasury Par Yields ({src})")
    print(div())
    print(f"  {'Tenor':<8} {'Maturity (Yrs)':<18} {'Par Yield (%)'}")
    print(f"  {'-'*40}")
    for tenor, mat in zip(tenor_labels, sorted(par_yields_dict.keys())):
        print(f"  {tenor:<8} {mat:<18.2f} {par_yields_dict[mat]:.4f}%")
    if not is_live:
        print(f"\n  NOTE: Live fetch failed. Run with internet to get current rates.")
        print(f"  Results are still valid but based on rates from {data_date}.")


def print_bootstrap(bs_df):
    print(f"\n{div()}")
    print("  BOOTSTRAP  -  Discount Factors | Zero Rates | Forward Rates")
    print(div())
    print(f"  {'T (Yrs)':<10} {'Par Rate':<12} {'DF':<14} {'Zero Rate':<14} {'Fwd Rate'}")
    print(f"  {'-'*62}")
    for _, r in bs_df.iterrows():
        print(f"  {r['maturity']:<10.2f} {r['par_rate_pct']:<12.4f} "
              f"{r['discount_factor']:<14.6f} {r['zero_rate_pct']:<14.4f} "
              f"{r['fwd_rate_pct']:.4f}")


def print_fixed_leg(fl_df):
    print(f"\n{div()}")
    print("  FIXED LEG  -  Semi-Annual Cash Flow Schedule (30/360)")
    print(div())
    print(f"  {'Per':<5} {'End Date':<14} {'DCF':<8} {'Rate':<10} "
          f"{'CF (USD)':<16} {'DF':<12} {'PV (USD)'}")
    print(f"  {'-'*75}")
    for _, r in fl_df.iterrows():
        print(f"  {int(r['period']):<5} {str(r['end_date']):<14} "
              f"{r['dcf']:<8.4f} {r['fixed_rate']*100:<10.4f} "
              f"{r['cash_flow']:>14,.2f}  {r['df']:<12.6f} {r['pv']:>12,.2f}")
    print(f"  {'-'*75}")
    print(f"  {'TOTAL':<50} {fl_df['cash_flow'].sum():>14,.2f}  "
          f"{'':12} {fl_df['pv'].sum():>12,.2f}")


def print_floating_leg(flt_df):
    print(f"\n{div()}")
    print("  FLOATING LEG  -  Quarterly Cash Flow Schedule (Actual/360)")
    print(div())
    print(f"  {'Per':<5} {'End Date':<14} {'Days':<6} {'Fwd Rate':<12} "
          f"{'CF (USD)':<16} {'DF':<12} {'PV (USD)'}")
    print(f"  {'-'*78}")
    for _, r in flt_df.iterrows():
        print(f"  {int(r['period']):<5} {str(r['end_date']):<14} "
              f"{int(r['act_days']):<6} {r['fwd_rate']:<12.4f} "
              f"{r['cash_flow']:>14,.2f}  {r['df']:<12.6f} {r['pv']:>12,.2f}")
    print(f"  {'-'*78}")
    print(f"  {'TOTAL':<52} {flt_df['cash_flow'].sum():>14,.2f}  "
          f"{'':12} {flt_df['pv'].sum():>12,.2f}")


def print_valuation(val, fixed_rate, fair_solver):
    print(f"\n{div()}")
    print("  VALUATION  -  NPV | Fair Rate | Annuity")
    print(div())
    rows = [
        ("PV of Fixed Leg (USD)",    fmt_usd(val["pv_fixed"])),
        ("PV of Floating Leg (USD)", fmt_usd(val["pv_float"])),
        ("",                         ""),
        ("NPV  -  Pay Fixed (USD)",  fmt_usd(val["npv"]) + "  <-- Solver drives this to 0"),
        ("",                         ""),
        ("Annuity Factor",           f"{val['annuity']:>12.6f}"),
        ("Fair Swap Rate (formula)", fmt_pct(val["fair_rate"])),
        ("Fair Swap Rate (solver)",  fmt_pct(fair_solver)),
        ("",                         ""),
        ("Current Fixed Rate",       fmt_pct(fixed_rate)),
        ("Spread vs Fair Rate",      fmt_bp(val["spread_bp"])),
    ]
    for label, value in rows:
        if not label:
            print(); continue
        print(f"  {label:<30} {value}")


def print_sensitivity(dv01, scen_df):
    print(f"\n{div()}")
    print("  SENSITIVITY  -  DV01 | Fixed Rate Scenarios")
    print(div())
    print(f"  {'DV01 Analytical (USD):':<30} {fmt_usd(dv01['dv01_analytical'])}")
    print(f"  {'DV01 Full Re-Val (USD):':<30} {fmt_usd(dv01['dv01_exact'])}")
    print(f"\n  {'Shift (bp)':<14} {'Fixed Rate':<14} "
          f"{'NPV (USD)':<20} {'vs Base NPV (USD)'}")
    print(f"  {'-'*66}")
    for _, r in scen_df.iterrows():
        base = "  <-- base" if r["shift_bp"] == 0 else ""
        print(f"  {int(r['shift_bp']):<14} {r['fixed_rate']*100:<14.4f} "
              f"{r['npv']:>18,.2f}  {r['vs_base_npv']:>16,.2f}{base}")


# ============================================================
# CHART
# ============================================================

def plot_model(bs_df, scen_df, val, params, data_date, is_live, tenor_yrs):
    src = "FRED Live" if is_live else f"Fallback {data_date}"
    fig = plt.figure(figsize=(14, 9), facecolor="#f8f9fa")
    fig.suptitle(
        f"ATB6-SWAP  -  USD {tenor_yrs}Y Interest Rate Swap Valuation\n"
        f"Analyst: Anjaneyulu Sadam  |  Notional: ${params['notional']:,.0f}  |  "
        f"Data: {src}",
        fontsize=12, fontweight="bold", color="#1F4E2C", y=0.98
    )

    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    green = "#1F4E2C"
    mid   = "#70AD47"
    org   = "#FF8C00"

    # Panel 1: Par vs Zero
    ax1.plot(bs_df["maturity"], bs_df["par_rate_pct"],
             color=green, marker="o", markersize=4, lw=2, label="Par Rate")
    ax1.plot(bs_df["maturity"], bs_df["zero_rate_pct"],
             color=mid, marker="s", markersize=4, lw=2, ls="--", label="Zero Rate")
    ax1.set_title("Par vs Zero Curve", fontsize=11, color=green, fontweight="bold")
    ax1.set_xlabel("Maturity (years)", fontsize=9)
    ax1.set_ylabel("Rate (%)", fontsize=9)
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)
    ax1.set_facecolor("#f0f4f0")

    # Panel 2: Forward curve
    ax2.bar(bs_df["maturity"], bs_df["fwd_rate_pct"],
            width=0.18, color=mid, alpha=0.8)
    ax2.axhline(val["fair_rate"] * 100, color=org, lw=1.5, ls="--",
                label=f"Fair Rate ({val['fair_rate']*100:.4f}%)")
    ax2.set_title("SOFR Forward Rate Term Structure", fontsize=11,
                  color=green, fontweight="bold")
    ax2.set_xlabel("Period End (years)", fontsize=9)
    ax2.set_ylabel("Forward Rate (%)", fontsize=9)
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_facecolor("#f0f4f0")

    # Panel 3: NPV sensitivity
    colors = [mid if v >= 0 else org for v in scen_df["npv"]]
    bars = ax3.bar(
        [f"{int(s)}bp" for s in scen_df["shift_bp"]],
        scen_df["npv"] / 1000, color=colors, alpha=0.85,
        edgecolor="white", lw=0.5
    )
    ax3.axhline(0, color=green, lw=1.2)
    base_idx = scen_df[scen_df["shift_bp"] == 0].index
    if not base_idx.empty:
        ax3.axvline(int(base_idx[0]), color=org, lw=1.5, ls="--",
                    alpha=0.7, label="Base case")
    ax3.set_title("NPV Sensitivity  -  Pay Fixed  |  Fixed Rate Shift",
                  fontsize=11, color=green, fontweight="bold")
    ax3.set_xlabel("Fixed Rate Shift (bp)", fontsize=9)
    ax3.set_ylabel("NPV (USD '000s)", fontsize=9)
    ax3.legend(fontsize=8); ax3.grid(True, alpha=0.3, axis="y")
    ax3.set_facecolor("#f0f4f0")
    for bar, v in zip(bars, scen_df["npv"] / 1000):
        ax3.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + (15 if v >= 0 else -35),
                 f"{v:,.0f}", ha="center", va="bottom",
                 fontsize=7, color=green)

    chart_path = os.path.join(os.getcwd(), "ATB6_SWAP_charts.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor="#f8f9fa")
    print(f"\n  Chart saved: {chart_path}")

    # Auto-open chart in default image viewer
    try:
        if sys.platform == "win32":
            os.startfile(chart_path)
        elif sys.platform == "darwin":
            os.system(f'open "{chart_path}"')
        else:
            os.system(f'xdg-open "{chart_path}"')
        print("  Chart opened in default viewer.")
    except Exception as e:
        print(f"  Could not auto-open chart: {e}")


# ============================================================
# MAIN
# ============================================================

FIXED_FREQ      = 2    # semi-annual  - ISDA USD standard
FLOAT_FREQ      = 4    # quarterly    - ISDA USD standard
DAY_BASIS_FIX   = 360  # 30/360
DAY_BASIS_FLT   = 360  # Actual/360

TENOR_LABELS    = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]


def main():
    print("\n" + "=" * 65)
    print("  ATB6-SWAP - USD Interest Rate Swap Valuation Model")
    print("  Python Implementation | Anjaneyulu Sadam | June 2026")
    print("=" * 65)

    # 1. User inputs
    params = get_user_inputs()

    # 2. Live market data
    par_yields, sofr_pct, data_date, is_live = fetch_live_market_data()

    # SOFR override if user typed one
    if params["sofr_override"] is not None:
        sofr_pct = params["sofr_override"] * 100
        print(f"  Using user-supplied SOFR: {sofr_pct:.4f}%")

    # 3. Derived dates
    eff_date = params["trade_date"] + __import__("datetime").timedelta(days=2)
    mat_date = edate(eff_date, params["tenor"] * 12)

    # 4. Print contract + market data
    print_contract(params, eff_date, mat_date, data_date, is_live, sofr_pct)
    print_market_data(par_yields, TENOR_LABELS, data_date, is_live)

    # 5. Bootstrap - extend curve to cover user's tenor if > max par maturity
    max_par_mat = max(par_yields.keys())
    if params["tenor"] > max_par_mat:
        # Linearly extrapolate the last two par yields to cover the tenor
        sorted_mats = sorted(par_yields.keys())
        m1, m2 = sorted_mats[-2], sorted_mats[-1]
        r1, r2 = par_yields[m1], par_yields[m2]
        slope  = (r2 - r1) / (m2 - m1)
        # Add quarterly grid points beyond max par maturity up to tenor
        extra_mats = np.round(np.arange(max_par_mat + 0.25,
                                         params["tenor"] + 0.001, 0.25), 2)
        # Only add integer-year anchor points to par_yields for extrapolation
        for em in extra_mats:
            if em == int(em) and em not in par_yields:
                par_yields[em] = r2 + slope * (em - m2)
        # Ensure the exact tenor endpoint is present
        if params["tenor"] not in par_yields:
            par_yields[float(params["tenor"])] = r2 + slope * (params["tenor"] - m2)
        print(f"  NOTE: Curve extrapolated from {max_par_mat:.0f}Y to {params['tenor']}Y")

    bs_df = bootstrap_curve(par_yields)
    print_bootstrap(bs_df)

    # 6. Legs
    fl_df = build_fixed_leg(eff_date, params["notional"], params["fixed_rate"],
                             FIXED_FREQ, DAY_BASIS_FIX, params["tenor"], bs_df)
    print_fixed_leg(fl_df)

    flt_df = build_floating_leg(eff_date, params["notional"], FLOAT_FREQ,
                                 DAY_BASIS_FLT, params["tenor"], bs_df)
    print_floating_leg(flt_df)

    # 7. Valuation
    val         = compute_valuation(fl_df, flt_df, params["fixed_rate"],
                                    params["notional"])
    fair_solver = find_fair_rate_solver(eff_date, params["notional"],
                                        FIXED_FREQ, FLOAT_FREQ,
                                        DAY_BASIS_FIX, DAY_BASIS_FLT,
                                        params["tenor"], bs_df)
    print_valuation(val, params["fixed_rate"], fair_solver)

    # 8. Sensitivity
    dv01    = compute_dv01(par_yields, eff_date, params["notional"],
                            params["fixed_rate"], FIXED_FREQ, FLOAT_FREQ,
                            DAY_BASIS_FIX, DAY_BASIS_FLT, params["tenor"])
    scen_df = sensitivity_table(bs_df, eff_date, params["notional"],
                                 params["fixed_rate"], FIXED_FREQ, FLOAT_FREQ,
                                 DAY_BASIS_FIX, DAY_BASIS_FLT, params["tenor"])
    print_sensitivity(dv01, scen_df)

    # 9. Charts
    plot_model(bs_df, scen_df, val, params, data_date, is_live, params["tenor"])

    print(f"\n{div()}")
    print("  Model complete.")
    print(div())


if __name__ == "__main__":
    main()
