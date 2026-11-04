# Sales Analysis — AAL Australian Apparel Sales, Q4 2020

A college Course-End Project that analyses the supplied AAL Australian apparel sales dataset using Python, Pandas, NumPy, SciPy, Matplotlib and Seaborn.

The primary deliverable is the executed notebook:

```text
sales_analysis.ipynb
```

The original CSV is used read-only and is not modified.

## Project structure

```text
sales-analysis/
├── data/
│   └── AusApparalSales4thQrt2020.csv
├── sales_analysis.ipynb
├── README.md
└── report/
```

The `report/` folder is reserved for optional exports. No PDF is generated unless it is requested.

## Dataset

| Item | Description |
|---|---|
| Source file | `data/AusApparalSales4thQrt2020.csv` |
| Records | 7,560 |
| Columns | `Date`, `Time`, `State`, `Group`, `Unit`, `Sales` |
| Period | 1 October 2020 – 30 December 2020 (90 observed days) |
| States | NSW, NT, QLD, SA, TAS, VIC, WA |
| Time slots | Morning, Afternoon, Evening |
| Demographic groups | Kids, Men, Seniors, Women |
| Unit | Units sold per record |
| Sales | Revenue in Australian dollars |

The file is a complete grid for each observed date: 7 states × 3 time slots × 4 groups = 84 records per day. Every record has `Sales = Unit × 2,500`, so the data uses a fixed unit price of AUD 2,500. Revenue differences therefore reflect unit-volume differences, not price differences.

### Data quality summary

- Missing cells: **0**
- Exact duplicate rows: **0**
- Negative or zero units/sales: **0**
- Rows where `Sales ≠ Unit × 2,500`: **0**
- Categorical labels with whitespace: all 7,560 rows in `Time`, `State` and `Group` had leading spaces; these were cleaned with `.str.strip()`.
- Calendar coverage: 90 of the 92 calendar days in Q4 2020. `31 Oct 2020` and `31 Dec 2020` are not represented in the file. These dates were documented as a coverage limitation and were **not** filled with zero or imputed values.
- ACT is not present in the state list.

## Objectives

1. Inspect and clean the dataset without changing the original CSV.
2. Describe the distribution of `Sales` and `Unit` using Pandas and SciPy statistics.
3. Compare revenue by state, demographic group, time of day and calendar period.
4. Visualise the key patterns with clear, labelled charts.
5. Produce evidence-based business recommendations while separating observations from assumptions.

## Notebook contents

1. **Project Introduction** — business problem, objectives and dataset description.
2. **Import Libraries** — Pandas, NumPy, SciPy, Matplotlib, Seaborn.
3. **Data Loading and Exploration** — head, tail, shape, columns, data types, descriptive information and unique categorical values.
4. **Data Wrangling** — missing-value checks with `isna()` / `notna()`, duplicate and invalid-value checks, whitespace cleaning, date conversion, missing-record strategy, Min-Max normalisation, and a GroupBy demonstration with aggregation and chunking.
5. **Descriptive Statistical Analysis** — mean, median, mode, standard deviation, variance, quartiles, IQR, skewness and kurtosis; highest/lowest groups; state and group comparisons.
6. **Sales Analysis** — state, group, state × group, daily, weekly, monthly, quarterly and time-of-day summaries, plus a reconciliation check.
7. **Data Visualization** — 10 charts covering state revenue, demographic groups, state × group heatmap, time of day, daily/weekly/monthly/quarterly trends, box plots and distributions.
8. **Business Insights and Recommendations** — high- and low-revenue states, targeted programmes, demographic patterns, peak/off-peak periods, and an observations-versus-assumptions table.
9. **Conclusion** — findings and limitations.
10. **References** — Python library documentation.

## Key findings

All values below come from the executed notebook and the supplied dataset.

- Q4 2020 total: **AUD 340,302,500** from **136,121 units** across **7,560 records**.
- Highest-revenue state: **VIC** — AUD 105,565,000 (**31.02%** of total).
- Next highest: **NSW** — AUD 74,970,000 (22.03%); **SA** — AUD 58,857,500 (17.30%).
- Lowest-revenue state: **WA** — AUD 22,152,500 (6.51%), followed by NT (AUD 22,580,000; 6.64%) and TAS (AUD 22,760,000; 6.69%).
- The top three states (VIC, NSW, SA) account for **70.35%** of Q4 revenue. VIC's revenue is about **4.77×** WA's.
- Demographic groups are almost balanced:
  - Men: AUD 85,750,000 (25.20%)
  - Women: AUD 85,442,500 (25.11%)
  - Kids: AUD 85,072,500 (25.00%)
  - Seniors: AUD 84,037,500 (24.69%)
  - Highest-to-lowest gap: AUD 1,712,500, or **0.50 percentage points**.
- Time of day is also close:
  - Morning: AUD 114,207,500 (33.56%)
  - Afternoon: AUD 114,007,500 (33.50%)
  - Evening: AUD 112,087,500 (32.94%)
  - Morning–Evening gap: AUD 2,120,000 (0.62 percentage points).
- December is the strongest month: AUD 135,330,000 (**39.77%** of Q4), versus October (AUD 114,290,000; 33.58%) and November (AUD 90,682,500; 26.65%).
- Highest full week: **21–27 December 2020** — AUD 31,770,000 (AUD 4,538,571.43 per day).
- Highest day: **14 December 2020** — AUD 4,765,000.
- Lowest day: **2 November 2020** — AUD 2,725,000.
- Sales statistics: mean AUD 45,013.56, median AUD 35,000, mode AUD 22,500, standard deviation AUD 32,253.51, skewness 1.09.
- Unit statistics: mean 18.01 units, median 14 units, mode 9 units, standard deviation 12.90 units.

## Important methodology notes

### Min-Max normalisation

`Unit` and `Sales` are normalised to the range 0–1 using:

```text
x_norm = (x - x_min) / (x_max - x_min)
```

Original columns are preserved. Because `Sales = Unit × 2,500`, the two normalised series are identical; this is expected and confirms the transformation.

### Weekly aggregation

Weeks are Monday-to-Sunday periods (`W-SUN`). The first, last and 26 October–1 November weeks are partial because of the dataset boundaries and the absent 31 October date. The notebook reports days covered and average daily sales, and the weekly chart marks partial weeks. Raw weekly totals should not be compared across partial and full weeks without this adjustment.

### Reconciliation

The notebook checks that daily, weekly, monthly and quarterly totals all reconcile to the same grand total: **AUD 340,302,500**, **136,121 units** and **7,560 records**.

## How to run

The notebook was executed with Python 3.14.4 and the following tested versions:

```text
pandas      3.1.0
numpy       2.5.4
scipy       1.18.1
matplotlib  3.11.2
seaborn     0.13.2
jupyter_core 5.9.1
nbconvert   7.17.2
```

Using the existing virtual environment:

```bash
source .venv/bin/activate
jupyter notebook sales_analysis.ipynb
```

Then select **Kernel → Restart & Run All**.

To execute from the command line:

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute --inplace sales_analysis.ipynb
```

If setting up a new environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy matplotlib seaborn jupyter
```

Run the commands from the project root (`sales-analysis/`) so that the relative path `data/AusApparalSales4thQrt2020.csv` resolves correctly.

## Limitations

- Only one quarter (Q4 2020) is available, so cross-quarter seasonality cannot be measured.
- The file covers 90 of 92 Q4 calendar days; 31 October and 31 December are absent.
- ACT is not included.
- The dataset has no price changes, discounts, costs, profit, store count, population, marketing spend or customer-level information.
- Revenue is exactly proportional to units because of the fixed AUD 2,500 unit price.
- The analysis is descriptive and does not establish causal relationships.
- Recommendations are hypotheses for testing, not proven effects.

## References

- Pandas: <https://pandas.pydata.org/docs/>
- Pandas GroupBy: <https://pandas.pydata.org/docs/user_guide/groupby.html>
- Pandas time series: <https://pandas.pydata.org/docs/user_guide/timeseries.html>
- NumPy: <https://numpy.org/doc/stable/>
- SciPy statistics: <https://docs.scipy.org/doc/scipy/reference/stats.html>
- Matplotlib: <https://matplotlib.org/stable/>
- Seaborn: <https://seaborn.pydata.org/>
- Jupyter: <https://jupyter.org/documentation>

**Dataset:** AAL Australian Apparel Sales Q4 2020, supplied as the course dataset.
