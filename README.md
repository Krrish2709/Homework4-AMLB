# HW4 – Who Should Be in the Room (Krrish Singhania, U20240056)

| file | what it is |
|---|---|
| `make_vectors.py` | rebuilds `stocks.csv` and `managers.csv` from `data/` + `external.parquet` (deterministic, no random numbers) |
| `external.parquet` | the one extra data file: for each company, the SIC code, SEC review office, state of incorporation and fiscal year end as recorded on one dated SEC filing, with that filing's form, date, accession number and link |
| `build_external.py` | builds `external.parquet` from SEC EDGAR filing headers |
| `stocks.csv`, `managers.csv` | the two submitted tables (pass `check_tables.py`) |
| `backtest_chrono.py` | chronological backtest of the three tests on 2025 data, using `make_vectors.build_vectors()`; writes `experiments_log.md` |
| `experiments_log.md` | every variant tried, with paired bootstrap intervals, including the rejected ones |

The four supplied files in `data/` are not in the repository; put them in `data/` next to the scripts.

```
python make_vectors.py
python check_tables.py stocks.csv managers.csv
python backtest_chrono.py      # optional, about a minute
```

Requirements: numpy, pandas, pyarrow. `build_external.py` also needs `requests`.
