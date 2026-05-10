# Debtor Scoring & Cash Flow Forecast

Built to fix a problem I kept running into in financial controlling: AR aging reports tell you what's overdue, but they don't tell you when the money is actually going to land. Every cash flow forecast ended up being a manual exercise of going through the open items list and making gut-feel adjustments per customer.

This replaces that with a scoring model derived from SAP FBL5N payment history. Customers are scored by how they've actually behaved — not by credit ratings or gut feel — and that score drives the expected payment timing in the forecast.

---

## What it does

Takes two FBL5N exports (cleared items for history, open items for current AR) and produces:

- A risk score per customer based on their payment behaviour over the last 24 months
- Three cash flow scenarios (Base / Upside / Downside) based on expected payment timing
- Weekly and monthly forecast tables, ready to paste into a treasury or liquidity report

One thing worth being explicit about: invoice amounts are never discounted. In B2B, customers almost always pay in full — they just pay late. The scenarios differ in **when** the cash arrives, not how much. Write-off risk is flagged separately at the Critical bucket level for manual review, not baked into every invoice amount.

---

## Files

```
├── config.py                    # column mapping + RISK_BUCKETS — edit this first
├── debtor_cashflow_forecast.py  # main forecast script
├── calibrate.py                 # annual recalibration of delay parameters
└── README.md
```

`config.py` is the only file you need to touch to adapt this to your SAP layout or update calibrated values. Both other scripts import from it.

---

## Quickstart

```bash
pip install pandas numpy openpyxl
```

```bash
# run with your own data
python debtor_cashflow_forecast.py \
    --cleared  fbl5n_cleared.csv \
    --open     fbl5n_open.csv

# or try the demo first
python debtor_cashflow_forecast.py --demo
```

---

## Scoring

Each customer gets a score from 0 to 100 based on their cleared item history:

| Feature | Weight |
|---|---|
| Average days late | 30% |
| % invoices paid late | 25% |
| % invoices paid >30d late | 20% |
| Worst single payment | 10% |
| DSO trend (last 6m vs prior 6m) | 10% |
| Data confidence | 5% |

Everything is normalised relative to your own portfolio, so the score reflects how a customer compares to your other debtors — not some external benchmark.

The score maps to a risk bucket with three delay parameters (avg / P10 / P90), which drive the Base / Upside / Downside forecast dates. These are set to reasonable defaults and should be calibrated annually once you have enough history.

---

## Calibration

Run `calibrate.py` once a year (or after a big shift in your customer base). It splits cleared history into a training window and an observation window to avoid look-ahead bias — customers are scored on old data, and actual outcomes are measured on newer data they weren't scored on.

```bash
python calibrate.py \
    --cleared   fbl5n_cleared.csv \
    --writeoffs writeoffs.csv      # optional but improves write-off rate stats
```

The output is a paste-ready `RISK_BUCKETS` block to copy into `config.py`.

---

## SAP export — FBL5N

### Cleared items (payment history)

`FBL5N` → **Cleared items** → 24 months back → export CSV

Required columns:

| Field | Description | Note |
|---|---|---|
| `KUNNR` | Customer number | Script strips leading zeros |
| `NAME1` | Customer name | Optional |
| `BLART` | Document type | Filter to `RV` for standard invoices |
| `FAEDT` | Net due date | Use this, not `ZFBDT` or `BLDAT` |
| `AUGDT` | Clearing date | When payment actually arrived |
| `WRBTR` | Amount | Sign stripped automatically |
| `WAERS` | Currency | Optional |

Use **net due date (`FAEDT`)** — it's the contractual deadline after payment terms, which is what you want to measure delay against.

### Open items (current AR)

Same setup, but select **Open items** → key date today. Same columns, no `AUGDT`.

### Write-offs (optional, calibration only)

FBL5N filtered to doc type `AB`/`AU`, or FBL3N on your bad-debt G/L account. Three columns: `customer`, `amount`, `writeoff_date`.

---

## Column mapping

If your SAP layout uses different headers, update `COLUMN_MAP` in `config.py`:

```python
COLUMN_MAP = {
    "customer":      "KUNNR",
    "doc_type":      "BLART",
    "due_date":      "FAEDT",
    "clearing_date": "AUGDT",
    "amount":        "WRBTR",
    "currency":      "WAERS",
    "name":          "NAME1",
}
```

Both German (`1.234,56`) and English (`1,234.56`) number formats are handled automatically, as are all common date formats.

---

## License

MIT
