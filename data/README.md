# data/

The case-study workbook goes here:

```
data/Wastage_Case_Study-_Salman_Aboud.xlsx
```

This file is **not committed** to the repository — it is HungerStation /
Delivery Hero proprietary data. The `.gitignore` excludes `data/*.xlsx` and
`data/*.csv` to prevent accidental commits.

## Expected schema

The pipeline reads sheet `"Simulated Raw Data for Wastage "` (note the trailing
space — preserved from the original workbook) and expects these columns:

| Column                   | Type     | Notes                                     |
|--------------------------|----------|-------------------------------------------|
| `operation_day`          | datetime | Date of order. Locale-flip handled.       |
| `order_state_id`         | string   | `'failed'` or `'success'`                 |
| `picked_up`              | binary   | 0/1 (data-quality limitation flagged)     |
| `customer_id`            | string   | Used for customer-history features        |
| `amount`                 | numeric  | Order value in SAR                        |
| `failure_reason_id`      | int      | NULL for successful orders                |
| `failure_reason_name`    | string   | NULL for successful orders                |
| `payment_method_name`    | string   | `'cash'`, `'card'`, `'wallet'`, etc.      |
| `city_id`                | int      | 79 unique values in production data       |
| `delivery_provider`      | string   | Used as a categorical feature             |

Other columns in the source workbook (lookup tables, blank columns) are
dropped on ingest and logged to the validation report.

## Verifying the workbook before running

```python
import pandas as pd
df = pd.read_excel(
    "data/Wastage_Case_Study-_Salman_Aboud.xlsx",
    sheet_name="Simulated Raw Data for Wastage ",
)
print(f"Rows: {len(df):,}")          # Expected: ~374,875
print(f"Columns: {df.columns.tolist()}")
```
