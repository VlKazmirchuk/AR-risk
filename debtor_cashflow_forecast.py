"""
debtor_cashflow_forecast.py
----------------------------
Scores debtors by payment behaviour and produces a probabilistic
cash flow forecast from SAP FBL5N exports.

Scenarios are based on expected payment TIMING only. All invoices are
assumed collectible in full. Only the expected payment date varies by
scenario (Base / Upside / Downside).

Run calibrate.py annually to update RISK_BUCKETS in config.py.

See README.md for full usage and FBL5N extraction guide.
"""

import argparse
import sys
import warnings

import numpy as np
import pandas as pd

from config import (
    HISTORY_MONTHS, RISK_BUCKETS,
    parse_dates, parse_amounts, col, assign_bucket,
    INVOICE_DOC_TYPES,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_cleared(path: str) -> pd.DataFrame:
    """Load and clean FBL5N cleared items export."""
    print(f"  Cleared items : {path}")
    df = pd.read_csv(path, dtype=str, sep=None, engine="python")
    df.columns = df.columns.str.strip()

    if col("doc_type") in df.columns:
        df = df[df[col("doc_type")].str.strip().isin(INVOICE_DOC_TYPES)]

    df["customer"]      = df[col("customer")].str.strip().str.lstrip("0")
    df["due_date"]      = parse_dates(df[col("due_date")])
    df["clearing_date"] = parse_dates(df[col("clearing_date")])
    df["amount"]        = parse_amounts(df[col("amount")]).abs()
    df["customer_name"] = (
        df[col("name")].str.strip() if col("name") in df.columns else df["customer"]
    )

    df = df.dropna(subset=["due_date", "clearing_date", "amount"])
    df = df[df["amount"] > 0]

    cutoff = pd.Timestamp.today() - pd.DateOffset(months=HISTORY_MONTHS)
    df = df[df["clearing_date"] >= cutoff]
    df["days_late"] = (df["clearing_date"] - df["due_date"]).dt.days

    print(f"    {len(df):,} invoices | {df['customer'].nunique():,} customers")
    return df


def load_open(path: str) -> pd.DataFrame:
    """Load and clean FBL5N open items export."""
    print(f"  Open items    : {path}")
    df = pd.read_csv(path, dtype=str, sep=None, engine="python")
    df.columns = df.columns.str.strip()

    if col("doc_type") in df.columns:
        df = df[df[col("doc_type")].str.strip().isin(INVOICE_DOC_TYPES)]

    df["customer"]      = df[col("customer")].str.strip().str.lstrip("0")
    df["due_date"]      = parse_dates(df[col("due_date")])
    df["amount"]        = parse_amounts(df[col("amount")]).abs()
    df["customer_name"] = (
        df[col("name")].str.strip() if col("name") in df.columns else df["customer"]
    )
    df["currency"] = (
        df[col("currency")].str.strip() if col("currency") in df.columns else "EUR"
    )

    df = df.dropna(subset=["due_date", "amount"])
    df = df[df["amount"] > 0]

    print(f"    {len(df):,} invoices | {df['customer'].nunique():,} customers")
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def build_features(cleared: pd.DataFrame) -> pd.DataFrame:
    """Derive payment behaviour features per customer."""
    today  = pd.Timestamp.today()
    recent = cleared[cleared["clearing_date"] >= today - pd.DateOffset(months=6)]
    prior  = cleared[cleared["clearing_date"] <  today - pd.DateOffset(months=6)]

    def _agg(df: pd.DataFrame) -> pd.DataFrame:
        return df.groupby("customer").agg(
            avg_days_late    =("days_late", "mean"),
            median_days_late =("days_late", "median"),
            max_days_late    =("days_late", "max"),
            pct_late         =("days_late", lambda x: (x > 0).mean()),
            pct_very_late    =("days_late", lambda x: (x > 30).mean()),
            invoice_count    =("days_late", "count"),
            total_volume     =("amount", "sum"),
        ).reset_index()

    feat = (
        _agg(cleared)
        .merge(_agg(recent).rename(columns=lambda c: c + "_r" if c != "customer" else c),
               on="customer", how="left")
        .merge(_agg(prior).rename(columns=lambda c: c + "_p" if c != "customer" else c),
               on="customer", how="left")
    )
    feat["dso_trend"] = (
        feat["avg_days_late_r"].fillna(0) - feat["avg_days_late_p"].fillna(0)
    )
    feat = feat.join(cleared.groupby("customer")["customer_name"].first(), on="customer")
    print(f"  Features built for {len(feat):,} customers")
    return feat


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_customers(feat: pd.DataFrame) -> pd.DataFrame:
    """Produce a 0–100 risk score per customer and assign bucket parameters."""

    def _norm(series: pd.Series, invert: bool = False) -> pd.Series:
        mn, mx = series.min(), series.max()
        if mx == mn:
            return pd.Series(0.5, index=series.index)
        n = (series - mn) / (mx - mn)
        return 1 - n if invert else n

    score = (
        _norm(feat["avg_days_late"].fillna(0))               * 0.30 +
        _norm(feat["pct_late"].fillna(0))                    * 0.25 +
        _norm(feat["pct_very_late"].fillna(0))               * 0.20 +
        _norm(feat["max_days_late"].fillna(0))               * 0.10 +
        _norm(feat["dso_trend"].fillna(0))                   * 0.10 +
        _norm(feat["invoice_count"].fillna(0), invert=True)  * 0.05
    ) * 100

    feat = feat.copy()
    feat["risk_score"] = score.round(1)

    buckets = feat["risk_score"].apply(assign_bucket)
    feat["risk_bucket"]    = buckets.apply(lambda x: x[0])
    feat["delay_base"]     = buckets.apply(lambda x: x[1])
    feat["delay_upside"]   = buckets.apply(lambda x: x[2])
    feat["delay_downside"] = buckets.apply(lambda x: x[3])

    print("  Risk distribution:")
    print(feat.groupby("risk_bucket")["customer"].count().to_string())
    return feat


def _default_bucket(scores: pd.DataFrame) -> dict:
    """Parameters for customers with no cleared history."""
    med = scores["risk_score"].median()
    for max_s, label, avg_d, p10_d, p90_d in RISK_BUCKETS:
        if med < max_s:
            return {"risk_score": med,
                    "risk_bucket": f"{label} (no history)",
                    "delay_base": avg_d,
                    "delay_upside": p10_d,
                    "delay_downside": p90_d}
    return {}


# ---------------------------------------------------------------------------
# Apply scores to open items
# ---------------------------------------------------------------------------

def apply_scores(open_items: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """
    Join scores onto open items and compute expected payment dates.
    Invoice amounts are never discounted — full collection is assumed.
    """
    score_cols = [c for c in [
        "customer", "customer_name", "risk_score", "risk_bucket",
        "delay_base", "delay_upside", "delay_downside",
        "avg_days_late", "pct_late", "pct_very_late", "invoice_count",
    ] if c in scores.columns]

    df = open_items.merge(scores[score_cols], on="customer", how="left",
                          suffixes=("", "_hist"))

    default = _default_bucket(scores)
    for k, v in default.items():
        df[k] = df[k].fillna(v)
    df["customer_name"] = df["customer_name"].fillna(df["customer"])

    df["expected_date_base"]     = df["due_date"] + pd.to_timedelta(df["delay_base"],     unit="D")
    df["expected_date_upside"]   = df["due_date"] + pd.to_timedelta(df["delay_upside"],   unit="D")
    df["expected_date_downside"] = df["due_date"] + pd.to_timedelta(df["delay_downside"], unit="D")

    gross        = df["amount"].sum()
    overdue      = df[df["due_date"] < pd.Timestamp.today()]["amount"].sum()
    critical_ar  = df[df["risk_bucket"].str.startswith("Critical", na=False)]["amount"].sum()

    print(f"\n  Open items scored : {len(df):,} invoices")
    print(f"  Gross AR          : EUR {gross:>14,.0f}")
    print(f"  Currently overdue : EUR {overdue:>14,.0f}")
    print(f"  Critical bucket   : EUR {critical_ar:>14,.0f}  (flag for manual review)")
    return df


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------

def build_forecast(scored_open: pd.DataFrame, freq: str = "W") -> pd.DataFrame:
    """Aggregate full invoice amounts by expected payment period."""
    df    = scored_open.copy()
    label = "Week" if freq == "W" else "Month"

    frames = []
    for scenario in ["base", "upside", "downside"]:
        df[f"period_{scenario}"] = df[f"expected_date_{scenario}"].dt.to_period(
            "W" if freq == "W" else "M"
        )
        g = (
            df.groupby(f"period_{scenario}")
            .agg(invoice_count=("amount", "count"),
                 expected_cash=("amount", "sum"))
            .reset_index()
            .rename(columns={f"period_{scenario}": "period"})
        )
        g["scenario"] = scenario.capitalize()
        frames.append(g)

    out   = pd.concat(frames, ignore_index=True)
    pivot = out.pivot_table(index="period", columns="scenario",
                            values="expected_cash", aggfunc="sum").reset_index()
    pivot.columns.name = None
    pivot[label] = pivot["period"].astype(str)
    pivot = pivot.drop(columns="period").sort_values(label)

    for s in ["Base", "Downside", "Upside"]:
        if s in pivot.columns:
            pivot[f"{s} Cumulative"] = pivot[s].cumsum()
    return pivot


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------

def export_excel(
    scores: pd.DataFrame,
    scored_open: pd.DataFrame,
    weekly: pd.DataFrame,
    monthly: pd.DataFrame,
    output_path: str,
) -> None:

    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    H_FILL   = PatternFill("solid", fgColor="1F3864")
    ALT_FILL = PatternFill("solid", fgColor="EBF3FB")
    BUCKET_FILL = {
        "Low Risk":  PatternFill("solid", fgColor="E2EFDA"),
        "Moderate":  PatternFill("solid", fgColor="E2EFDA"),
        "Elevated":  PatternFill("solid", fgColor="FFF2CC"),
        "High Risk": PatternFill("solid", fgColor="FCE4D6"),
        "Critical":  PatternFill("solid", fgColor="FCE4D6"),
    }
    THIN = Border(
        left=Side(style="thin",  color="BFBFBF"), right=Side(style="thin",  color="BFBFBF"),
        top=Side(style="thin",   color="BFBFBF"), bottom=Side(style="thin", color="BFBFBF"),
    )

    def _header(ws, row: int = 1) -> None:
        for cell in ws[row]:
            cell.font      = Font(bold=True, color="FFFFFF", size=10)
            cell.fill      = H_FILL
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border    = THIN

    def _autofit(ws, min_w: int = 8, max_w: int = 45) -> None:
        for col_cells in ws.columns:
            length = max(len(str(c.value or "")) for c in col_cells)
            ws.column_dimensions[get_column_letter(col_cells[0].column)].width = \
                min(max(length + 2, min_w), max_w)

    def _bucket_rows(ws, bucket_col_idx: int, start_row: int = 2) -> None:
        for i, row in enumerate(ws.iter_rows(min_row=start_row), start=start_row):
            bucket = ws.cell(i, bucket_col_idx).value or ""
            fill   = next((v for k, v in BUCKET_FILL.items() if k in bucket), None)
            for cell in row:
                cell.border = THIN
                if fill:
                    cell.fill = fill

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:

        # Summary
        today       = pd.Timestamp.today()
        overdue_ar  = scored_open[scored_open["due_date"] < today]["amount"].sum()
        critical_ar = scored_open[
            scored_open["risk_bucket"].str.startswith("Critical", na=False)
        ]["amount"].sum()

        summary_rows = [
            ["Report generated",           today.strftime("%d.%m.%Y %H:%M")],
            ["History used (months)",      HISTORY_MONTHS],
            [""],
            ["-- OPEN AR --",              ""],
            ["Customers",                  scored_open["customer"].nunique()],
            ["Invoices",                   len(scored_open)],
            ["Gross AR",                   round(scored_open["amount"].sum(), 0)],
            ["Currently overdue",          round(overdue_ar, 0)],
            ["Critical bucket (flag)",     round(critical_ar, 0)],
            [""],
            ["-- SCENARIOS (full amounts, timing only) --", ""],
            ["Base    — latest expected",  scored_open["expected_date_base"].max().strftime("%d.%m.%Y")],
            ["Upside  — latest expected",  scored_open["expected_date_upside"].max().strftime("%d.%m.%Y")],
            ["Downside — latest expected", scored_open["expected_date_downside"].max().strftime("%d.%m.%Y")],
            [""],
            ["-- BY RISK BUCKET --",       ""],
        ]
        for bucket, grp in scored_open.groupby("risk_bucket"):
            summary_rows.append([
                bucket,
                f"{len(grp)} invoices | EUR {grp['amount'].sum():,.0f}",
            ])

        pd.DataFrame(summary_rows, columns=["Metric", "Value"]).to_excel(
            writer, sheet_name="Summary", index=False)
        ws = writer.sheets["Summary"]
        _header(ws)
        _autofit(ws)

        # Customer Scores
        score_out = scores[[
            "customer", "customer_name", "risk_score", "risk_bucket",
            "delay_base", "delay_upside", "delay_downside",
            "avg_days_late", "pct_late", "pct_very_late",
            "max_days_late", "dso_trend", "invoice_count", "total_volume",
        ]].copy()
        score_out.columns = [
            "Customer No.", "Customer Name", "Risk Score (0-100)", "Risk Bucket",
            "Avg Delay Base (d)", "Delay Upside (d)", "Delay Downside (d)",
            "Avg Days Late", "% Late", "% >30d Late",
            "Max Days Late", "DSO Trend (6m)", "# Invoices", "Volume Cleared (EUR)",
        ]
        score_out.sort_values("Risk Score (0-100)", ascending=False).to_excel(
            writer, sheet_name="Customer Scores", index=False)
        ws = writer.sheets["Customer Scores"]
        _header(ws)
        ws.freeze_panes = "A2"
        _bucket_rows(ws, bucket_col_idx=4)
        _autofit(ws)

        # Scored Open Items
        open_out = scored_open[[
            "customer", "customer_name", "due_date", "amount", "currency",
            "risk_bucket", "risk_score",
            "delay_base", "expected_date_base",
            "delay_upside", "expected_date_upside",
            "delay_downside", "expected_date_downside",
        ]].copy()
        open_out.columns = [
            "Customer No.", "Customer Name", "Due Date", "Amount (EUR)", "Currency",
            "Risk Bucket", "Risk Score",
            "Base Delay (d)", "Base Payment Date",
            "Upside Delay (d)", "Upside Payment Date",
            "Downside Delay (d)", "Downside Payment Date",
        ]
        open_out.sort_values("Due Date").to_excel(
            writer, sheet_name="Scored Open Items", index=False)
        ws = writer.sheets["Scored Open Items"]
        _header(ws)
        ws.freeze_panes = "A2"
        _bucket_rows(ws, bucket_col_idx=6)
        _autofit(ws)

        # Weekly Forecast
        weekly.to_excel(writer, sheet_name="Weekly Forecast", index=False)
        ws = writer.sheets["Weekly Forecast"]
        _header(ws)
        ws.freeze_panes = "A2"
        _autofit(ws)

        # Monthly Forecast
        monthly.to_excel(writer, sheet_name="Monthly Forecast", index=False)
        ws = writer.sheets["Monthly Forecast"]
        _header(ws)
        ws.freeze_panes = "A2"
        _autofit(ws)

    print(f"\n  Output: {output_path}")


# ---------------------------------------------------------------------------
# Demo data generator
# ---------------------------------------------------------------------------

def _generate_demo(cleared_path: str, open_path: str, n_customers: int = 60) -> None:
    rng   = np.random.default_rng(42)
    today = pd.Timestamp.today()

    customers = [f"{10000 + i}" for i in range(n_customers)]
    names     = [f"Kunde {c} GmbH" for c in customers]
    profiles  = rng.choice(["good","ok","slow","bad","critical"], size=n_customers,
                            p=[0.30, 0.30, 0.20, 0.15, 0.05])
    base_late = {"good": -2, "ok": 5, "slow": 18, "bad": 40, "critical": 75}
    std_late  = {"good":  3, "ok": 8, "slow": 15, "bad": 25, "critical": 40}

    cleared_rows = []
    for cust, name, profile in zip(customers, names, profiles):
        for _ in range(int(rng.integers(8, 40))):
            inv_date      = today - pd.to_timedelta(int(rng.integers(10, HISTORY_MONTHS * 30)), unit="D")
            due_date      = inv_date + pd.to_timedelta(int(rng.choice([30, 45, 60])), unit="D")
            days_late     = int(rng.normal(base_late[profile], std_late[profile]))
            clearing_date = due_date + pd.to_timedelta(days_late, unit="D")
            if clearing_date > today:
                clearing_date = today - pd.to_timedelta(1, unit="D")
            cleared_rows.append({
                "KUNNR": cust, "NAME1": name, "BLART": "RV",
                "FAEDT": due_date.strftime("%d.%m.%Y"),
                "AUGDT": clearing_date.strftime("%d.%m.%Y"),
                "WRBTR": round(float(rng.lognormal(10.5, 1.0)), 2),
                "WAERS": "EUR",
            })
    pd.DataFrame(cleared_rows).to_csv(cleared_path, index=False)

    open_rows = []
    for cust, name in zip(
        customers[:50] + [f"2{i:04d}" for i in range(5)],
        names[:50]     + [f"Neukunde {i} AG" for i in range(5)],
    ):
        for _ in range(int(rng.integers(1, 6))):
            due_date = today + pd.to_timedelta(int(rng.integers(-30, 90)), unit="D")
            open_rows.append({
                "KUNNR": cust, "NAME1": name, "BLART": "RV",
                "FAEDT": due_date.strftime("%d.%m.%Y"),
                "WRBTR": round(float(rng.lognormal(10.5, 1.0)), 2),
                "WAERS": "EUR",
            })
    pd.DataFrame(open_rows).to_csv(open_path, index=False)

    print(f"  Cleared : {cleared_path}  ({len(cleared_rows)} invoices)")
    print(f"  Open    : {open_path}     ({len(open_rows)} invoices)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Debtor scoring and probabilistic cash flow forecast from FBL5N exports."
    )
    parser.add_argument("--cleared", default=None, help="FBL5N cleared items CSV")
    parser.add_argument("--open",    default=None, help="FBL5N open items CSV")
    parser.add_argument("--output",  default="cashflow_forecast.xlsx")
    parser.add_argument("--demo",    action="store_true",
                        help="Generate synthetic demo data and run")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Debtor Scoring & Cash Flow Forecast")
    print("=" * 60)

    if args.demo or (args.cleared is None and args.open is None):
        print("\n[DEMO] Generating synthetic SAP data...\n")
        args.cleared = "demo_cleared.csv"
        args.open    = "demo_open.csv"
        _generate_demo(args.cleared, args.open)

    if args.cleared is None or args.open is None:
        print("ERROR: provide --cleared and --open, or use --demo")
        sys.exit(1)

    print("\n[1] Loading data...")
    cleared    = load_cleared(args.cleared)
    open_items = load_open(args.open)

    print("\n[2] Building features...")
    features = build_features(cleared)

    print("\n[3] Scoring customers...")
    scores = score_customers(features)

    print("\n[4] Applying scores to open items...")
    scored = apply_scores(open_items, scores)

    print("\n[5] Building forecast & exporting...")
    weekly  = build_forecast(scored, freq="W")
    monthly = build_forecast(scored, freq="M")
    export_excel(scores, scored, weekly, monthly, args.output)

    print("\n" + "=" * 60)
    print("  Done.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
