# Cascading Delays: What Actually Makes U.S. Flights Late

CSI 2810 final project by Sameer Alshamiri and Jayden Nguyen. Using the BTS Reporting Carrier On-Time Performance data for 2025 (7.0 million flights), we rebuild each aircraft's daily sequence of flights from its tail number to measure how delay propagates (Q3), decompose delay minutes by cause (Q1), and predict 15-minute departure delays two hours ahead (Q2).

## Getting the data

The data is not in this repository. Download it from BTS TranStats (https://www.transtats.bts.gov) into a folder of your choice, which becomes `DATA_DIR`, with this layout:

```
raw/bts/          12 monthly CSVs, one per month of 2025 (never modified)
raw/weather/      empty (weather was scoped out)
raw/reference/    empty
processed/        pipeline output, written by the final notebook
```

1. Go to transtats.bts.gov > Aviation > Airline On-Time Performance Data > *Reporting Carrier On-Time Performance (1987-present)* > Download.
2. Set **Year = 2025** and **Period = one month**. Repeat steps 2 to 4 for all 12 months.
3. Select the 30 fields below. These are exactly the columns the notebook reads (`src/load.py`, `READ_DTYPES`); the loader stops with an error naming any that are missing, and ignores any extra columns.
4. Download, unzip, and save each CSV unmodified into `raw/bts/` under `DATA_DIR`.
5. **File names.** The loader reads the month from each file name, so every `.csv` file in `raw/bts/` must follow this rule: after removing the text `TransStats`, the name must contain the month name (at least its first three letters, any case) **directly followed by the four-digit year**, with no other letters immediately in front of the month. Exactly one file per month, and each file must contain only that month (the loader checks this against the `MONTH` column). Rename the downloaded CSV if needed; renaming does not change its contents. Example that works: **`TransStatsJAN2025.csv`** (`JAN2025.csv` and `TransStatsJUNE2025.csv` also work; `OnTimeJAN2025.csv` does not).

Fields: `YEAR, MONTH, DAY_OF_MONTH, DAY_OF_WEEK, FL_DATE, OP_UNIQUE_CARRIER, TAIL_NUM, OP_CARRIER_FL_NUM, ORIGIN, ORIGIN_STATE_ABR, DEST, DEST_STATE_ABR, CRS_DEP_TIME, DEP_DELAY, DEP_DELAY_NEW, DEP_DEL15, DEP_TIME_BLK, CRS_ARR_TIME, ARR_DELAY, ARR_DEL15, CANCELLED, CANCELLATION_CODE, DIVERTED, CRS_ELAPSED_TIME, DISTANCE, CARRIER_DELAY, WEATHER_DELAY, NAS_DELAY, SECURITY_DELAY, LATE_AIRCRAFT_DELAY`

## Setup

1. Create and activate a virtual environment (Python 3.13):
   ```
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```
2. Install the pinned course stack: `pip install -r requirements.txt`
3. Copy `config.example.py` to `config.py` and set `DATA_DIR` to the folder that contains `raw/`. `config.py` is gitignored, so each teammate keeps their own path.
4. Start Jupyter (`jupyter notebook`), open `notebooks/sameer_alshamiri_final_project.ipynb`, and choose **Restart & Run All**.

A full run takes about **15 minutes** and needs about **4 GB of free RAM; 8 GB+ recommended**.

## Run order

Run **`notebooks/sameer_alshamiri_final_project.ipynb`** on a fresh kernel (Restart & Run All). It is self-contained: it reads only `raw/bts/` and produces every table, figure and number in the project. All random steps use `SEED = 42`.

| Notebook | Role | Reads | Writes |
|---|---|---|---|
| `notebooks/sameer_alshamiri_final_project.ipynb` | **final project**: data, wrangling, EDA, Q1, Q2, Q3, limitations, conclusions | `raw/bts/` | `processed/flights_2025_clean.parquet`, `figures/*.png` |
| `notebooks/02_progress_submission.ipynb` | progress submission (kept as submitted) | `raw/bts/` | `processed/flights_2025_clean.parquet`, `figures/*.png` |
| `notebooks/03_final_analysis.ipynb` | working notebook for the final analyses, now included in the final notebook | `processed/flights_2025_clean.parquet` (run 02 or the final notebook first) | `figures/*.png` |

## Layout

```
config.example.py   template for config.py (DATA_DIR)
notebooks/          analysis notebooks (see Run order)
src/                reusable code
  load.py           reading the monthly CSVs with compact dtypes
  clean.py          type conversions, scheduled timestamps, missing values, flags, checks
  rotations.py      rebuilding each aircraft's daily sequence of flights
  features.py       model features available two hours before departure
  models.py         input lists, leakage list, logistic regression and gradient boosting pipelines
  evaluate.py       PR-AUC, threshold selection, precision and recall
  propagation.py    Q3: complete aircraft-days, decay regressions, the headline number N
  viz.py            shared plot styling
figures/            exported PNGs for the summary and slides
reports/            proposal, progress summary, final summary
requirements.txt    package versions
```
