"""
calibrate.py
-------------
Time-split calibration of RISK_BUCKETS delay parameters.

Run this annually (or after significant portfolio changes) to update the
delay assumptions in config.py with your own observed payment behaviour.

Outputs:
  - calibration_report.xlsx  — current vs actual vs suggested per bucket
  - Prints a paste-ready RISK_BUCKETS block to copy into config.py

Usage:
  python calibrate.py --cleared fbl5n_cleared.csv
  python calibrate.py --cleared fbl5n_cleared.csv --writeoffs writeoffs.csv
  python calibrate.py --demo

See README.md for the FBL5N and write-off export guide.

---
How it works
-------------
The core risk is look-ahead bias: if you score customers using all 24
months of history and measure accuracy over the same period, you used
future information to build the score. The model looks better than it is.

Fix: split cleared history into two non-overlapping windows.

  Full history (24 months)
  ├─────────────────────────────┬──────────────────────┤
  │   Training window           │  Observation window  │
  │   (months 24 → 12 ago)      │  (most recent 12m)   │
  │   Scores built here         │  Actuals measured    │
  │   (no look-ahead)           │  here                │
  └─────────────────────────────┴──────────────────────┘

Step 1 — Score customers using training data only.
Step 2 — Attach those blind scores to observation window invoices.
Step 3 — Measure actual avg / P10 / P90 delay per bucket.
Step 4 — If write-off data is provided, compute write-off rate per bucket
         as a bad-debt reserve indicator (not used to discount amounts).
Step 5 — Output comparison table and paste-ready RISK_BUCKETS block.
"""

import argparse
import sys
import warnings

import numpy as np
import pandas as pd
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from config import (
    HISTORY_MONTHS, CALIBRATION_OBS_MONTHS, RISK_BUCKETS,
    parse_dates, parse_amounts, col, assign_bucket,
    INVOICE_DOC_TYPES,
)
from debtor_cashflow_forecast import load_cleared, build_features, score_customers

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Load write-offs
# ---------------------------------------------------------------------------

def load_writeoffs(path: str) -> pd.DataFrame:
    """
    Load write-off records. Required columns: customer, amount, writeoff_date.
    Used to compute write-off rates per bucket — not to discount invoice amounts.
    """
    print(f"  Write-offs : {path}")
    df = pd.read_csv(path, dtype=str, sep=None, engine="python")
    df.columns = df.columns.str.strip().str.lower()
    df["customer"]      = df["customer"].str.strip().str.lstrip("0")
    df["amount"]        = parse_amounts(df["amount"]).abs()
    df["writeoff_date"] = parse_dates(df["writeoff_date"])
    df = df.dropna(subset=["amount", "writeoff_date"])
    df = df[df["amount"] > 0]
    print(f"    {len(df):,} records | EUR {df['amount'].sum():,.0f} total")
    return df


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate(
    cleared: pd.DataFrame,
    writeoffs: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Time-split calibration of RISK_BUCKETS delay parameters.

    Returns:
      calib_df       — DataFrame with one row per bucket
      suggested_code — paste-ready RISK_BUCKETS string
    """
    today   = pd.Timestamp.today()
    obs_cut = today - pd.DateOffset(months=CALIBRATION_OBS_MONTHS)

    train_data = cleared[cleared["clearing_date"] <  obs_cut].copy()
    obs_data   = cleared[cleared["clearing_date"] >= obs_cut].copy()

    if len(train_data) == 0:
        raise ValueError(
            f"No training data before {obs_cut.date()}. "
            "Increase HISTORY_MONTHS or reduce CALIBRATION_OBS_MONTHS."
        )
    if len(obs_data) == 0:
        raise ValueError(f"No observation data after {obs_cut.date()}.")

    print(f"\n  Training:    {train_data['clearing_date'].min().date()} -> "
          f"{train_data['clearing_date'].max().date()}  ({len(train_data):,} invoices)")
    print(f"  Observation: {obs_data['clearing_date'].min().date()} -> "
          f"{obs_data['clearing_date'].max().date()}  ({len(obs_data):,} invoices)")

    # Step 1 & 2: blind scores from training window only
    print("\n  Scoring on training window (no look-ahead)...")
    train_scores = score_customers(build_features(train_data))[
        ["customer", "risk_score", "risk_bucket"]
    ]

    obs_scored = obs_data.merge(train_scores, on="customer", how="inner")
    skipped    = len(obs_data) - len(obs_scored)
    if skipped > 0:
        print(f"  {skipped} invoices skipped (customers with no training history)")

    # Step 3: measure actual delay per bucket
    delay_df = obs_scored.groupby("risk_bucket")["days_late"].agg(
        actual_avg_delay    ="mean",
        actual_median_delay ="median",
        actual_p10_delay    =lambda x: x.quantile(0.10),
        actual_p90_delay    =lambda x: x.quantile(0.90),
        obs_invoice_count   ="count",
    ).reset_index()

    vol_df   = (
        obs_scored.groupby("risk_bucket")["amount"]
        .sum().rename("obs_cleared_vol").reset_index()
    )
    delay_df = delay_df.merge(vol_df, on="risk_bucket", how="left")

    # Step 4: write-off rate per bucket (indicator only)
    if writeoffs is not None:
        wo_obs = writeoffs[writeoffs["writeoff_date"] >= obs_cut].copy()
        wo_obs = wo_obs.merge(
            train_scores[["customer", "risk_bucket"]], on="customer", how="left"
        )
        wo_obs["risk_bucket"] = wo_obs["risk_bucket"].fillna("Unknown")

        cleared_vol = obs_scored.groupby("risk_bucket")["amount"].sum().rename("cleared_vol")
        wo_vol      = wo_obs.groupby("risk_bucket")["amount"].sum().rename("writeoff_vol")

        pay_df = pd.concat([cleared_vol, wo_vol], axis=1).fillna(0).reset_index()
        pay_df.columns = ["risk_bucket", "cleared_vol", "writeoff_vol"]
        pay_df["total_vol"]     = pay_df["cleared_vol"] + pay_df["writeoff_vol"]
        pay_df["writeoff_rate"] = (pay_df["writeoff_vol"] / pay_df["total_vol"]).round(4)

        delay_df = delay_df.merge(
            pay_df[["risk_bucket", "writeoff_rate", "writeoff_vol"]],
            on="risk_bucket", how="left",
        )
    else:
        delay_df["writeoff_rate"] = None
        delay_df["writeoff_vol"]  = None

    # Step 5: attach current assumptions
    current_df = pd.DataFrame([
        {"risk_bucket": label,
         "current_avg_delay": avg_d,
         "current_p10_delay": p10_d,
         "current_p90_delay": p90_d}
        for _, label, avg_d, p10_d, p90_d in RISK_BUCKETS
    ])
    calib = (
        delay_df
        .merge(current_df, on="risk_bucket", how="outer")
        .sort_values("current_avg_delay")
    )

    calib["suggested_avg_delay"] = (
        calib["actual_avg_delay"].round(0).fillna(calib["current_avg_delay"]).astype(int)
    )
    calib["suggested_p10_delay"] = (
        calib["actual_p10_delay"].round(0).fillna(calib["current_p10_delay"]).astype(int)
    )
    calib["suggested_p90_delay"] = (
        calib["actual_p90_delay"].round(0).fillna(calib["current_p90_delay"]).astype(int)
    )

    # Print results
    print("\n" + "=" * 70)
    print("  CALIBRATION RESULTS")
    print("=" * 70)
    for _, row in calib.iterrows():
        n = int(row["obs_invoice_count"]) if pd.notna(row.get("obs_invoice_count")) else "n/a"
        print(f"\n  [{row['risk_bucket']}]  ({n} invoices in observation window)")
        print(f"    Avg delay — current: {row['current_avg_delay']}d  "
              f"| actual: {row['actual_avg_delay']:.1f}d  "
              f"| suggested: {row['suggested_avg_delay']}d")
        print(f"    P10 delay — current: {row['current_p10_delay']}d  "
              f"| actual: {row['actual_p10_delay']:.0f}d  "
              f"| suggested: {row['suggested_p10_delay']}d")
        print(f"    P90 delay — current: {row['current_p90_delay']}d  "
              f"| actual: {row['actual_p90_delay']:.0f}d  "
              f"| suggested: {row['suggested_p90_delay']}d")
        if pd.notna(row.get("writeoff_rate")):
            print(f"    Write-off rate: {row['writeoff_rate']:.1%}  "
                  f"(EUR {row['writeoff_vol']:,.0f})")
        else:
            print(f"    Write-off rate: n/a (no --writeoffs provided)")

    # Generate paste-ready code block
    lines = [
        "RISK_BUCKETS = [",
        "    # (max_score, label, avg_delay_days, p10_delay_days, p90_delay_days)",
    ]
    for max_s, label, *_ in RISK_BUCKETS:
        row = calib[calib["risk_bucket"] == label]
        if len(row) == 0:
            continue
        r = row.iloc[0]
        lines.append(
            f'    ({max_s:>3},  "{label:<10}", '
            f'{int(r["suggested_avg_delay"]):>3}, '
            f'{int(r["suggested_p10_delay"]):>4}, '
            f'{int(r["suggested_p90_delay"]):>4}),'
        )
    lines.append("]")
    suggested_code = "\n".join(lines)

    print("\n" + "=" * 70)
    print("  SUGGESTED RISK_BUCKETS — paste into config.py:")
    print("=" * 70)
    print(suggested_code)
    print("=" * 70)

    return calib, suggested_code


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------

def export_calibration_report(
    calib_df: pd.DataFrame,
    suggested_code: str,
    output_path: str,
) -> None:

    H_FILL   = PatternFill("solid", fgColor="1F3864")
    BLU_FILL = PatternFill("solid", fgColor="DDEEFF")
    THIN     = Border(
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

    export_cols = {
        "risk_bucket":           "Risk Bucket",
        "obs_invoice_count":     "# Obs. Invoices",
        "obs_cleared_vol":       "Cleared Volume (EUR)",
        "writeoff_vol":          "Written-off Volume (EUR)",
        "writeoff_rate":         "Write-off Rate",
        "current_avg_delay":     "Current Avg Delay (d)",
        "actual_avg_delay":      "Actual Avg Delay (d)",
        "suggested_avg_delay":   ">> Suggested Avg Delay",
        "current_p10_delay":     "Current P10 Delay (d)",
        "actual_p10_delay":      "Actual P10 Delay (d)",
        "suggested_p10_delay":   ">> Suggested P10 Delay",
        "current_p90_delay":     "Current P90 Delay (d)",
        "actual_p90_delay":      "Actual P90 Delay (d)",
        "suggested_p90_delay":   ">> Suggested P90 Delay",
    }
    available = {k: v for k, v in export_cols.items() if k in calib_df.columns}
    display   = calib_df[list(available.keys())].rename(columns=available).copy()
    for c in display.select_dtypes(include="float").columns:
        display[c] = display[c].round(2)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:

        # Calibration Report
        display.to_excel(writer, sheet_name="Calibration Report", index=False)
        ws = writer.sheets["Calibration Report"]
        _header(ws)
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            if cell.value and ">>" in str(cell.value):
                cell.fill = PatternFill("solid", fgColor="2F75B6")
        for i, row in enumerate(ws.iter_rows(min_row=2), start=2):
            for cell in row:
                cell.border = THIN
                if i % 2 == 0:
                    cell.fill = BLU_FILL
        _autofit(ws)

        # Paste-ready code
        code_rows = [
            ["Paste this block into RISK_BUCKETS in config.py:"],
            [""],
        ]
        for line in suggested_code.split("\n"):
            code_rows.append([line])
        pd.DataFrame(code_rows).to_excel(
            writer, sheet_name="Calibration Code", index=False, header=False)
        ws = writer.sheets["Calibration Code"]
        ws.column_dimensions["A"].width = 80
        ws["A1"].font = Font(bold=True, size=11)

    print(f"\n  Output: {output_path}")


# ---------------------------------------------------------------------------
# Demo data generator
# ---------------------------------------------------------------------------

def _generate_demo(cleared_path: str, writeoff_path: str, n_customers: int = 60) -> None:
    rng   = np.random.default_rng(42)
    today = pd.Timestamp.today()

    customers = [f"{10000 + i}" for i in range(n_customers)]
    names     = [f"Kunde {c} GmbH" for c in customers]
    profiles  = rng.choice(["good","ok","slow","bad","critical"], size=n_customers,
                            p=[0.30, 0.30, 0.20, 0.15, 0.05])
    base_late = {"good": -2, "ok": 5, "slow": 18, "bad": 40, "critical": 75}
    std_late  = {"good":  3, "ok": 8, "slow": 15, "bad": 25, "critical": 40}
    wo_prob   = {"good": 0.00, "ok": 0.01, "slow": 0.03, "bad": 0.10, "critical": 0.30}

    cleared_rows, wo_rows = [], []
    for cust, name, profile in zip(customers, names, profiles):
        for _ in range(int(rng.integers(8, 40))):
            inv_date = today - pd.to_timedelta(int(rng.integers(10, HISTORY_MONTHS * 30)), unit="D")
            due_date = inv_date + pd.to_timedelta(int(rng.choice([30, 45, 60])), unit="D")
            amount   = round(float(rng.lognormal(10.5, 1.0)), 2)
            if rng.random() < wo_prob[profile]:
                wo_date = due_date + pd.to_timedelta(int(rng.integers(60, 180)), unit="D")
                if wo_date <= today:
                    wo_rows.append({"customer": cust, "amount": amount,
                                    "writeoff_date": wo_date.strftime("%d.%m.%Y")})
                    continue
            days_late     = int(rng.normal(base_late[profile], std_late[profile]))
            clearing_date = due_date + pd.to_timedelta(days_late, unit="D")
            if clearing_date > today:
                clearing_date = today - pd.to_timedelta(1, unit="D")
            cleared_rows.append({
                "KUNNR": cust, "NAME1": name, "BLART": "RV",
                "FAEDT": due_date.strftime("%d.%m.%Y"),
                "AUGDT": clearing_date.strftime("%d.%m.%Y"),
                "WRBTR": amount, "WAERS": "EUR",
            })

    pd.DataFrame(cleared_rows).to_csv(cleared_path, index=False)
    pd.DataFrame(wo_rows).to_csv(writeoff_path, index=False)

    print(f"  Cleared    : {cleared_path}  ({len(cleared_rows)} invoices)")
    print(f"  Write-offs : {writeoff_path} ({len(wo_rows)} records)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate RISK_BUCKETS delay parameters from FBL5N cleared items."
    )
    parser.add_argument("--cleared",   default=None, help="FBL5N cleared items CSV")
    parser.add_argument("--writeoffs", default=None, help="Write-offs CSV (optional)")
    parser.add_argument("--output",    default="calibration_report.xlsx")
    parser.add_argument("--demo",      action="store_true",
                        help="Generate synthetic demo data and run")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  Calibration")
    print("=" * 60)

    if args.demo or args.cleared is None:
        print("\n[DEMO] Generating synthetic SAP data...\n")
        args.cleared   = "demo_cleared.csv"
        args.writeoffs = "demo_writeoffs.csv"
        _generate_demo(args.cleared, args.writeoffs)

    if args.cleared is None:
        print("ERROR: provide --cleared, or use --demo")
        sys.exit(1)

    print("\n[1] Loading data...")
    cleared   = load_cleared(args.cleared)
    writeoffs = load_writeoffs(args.writeoffs) if args.writeoffs else None

    print("\n[2] Calibrating...")
    calib_df, suggested_code = calibrate(cleared, writeoffs)

    print("\n[3] Exporting report...")
    export_calibration_report(calib_df, suggested_code, args.output)

    print("\n" + "=" * 60)
    print("  Done. Copy RISK_BUCKETS from above into config.py.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
