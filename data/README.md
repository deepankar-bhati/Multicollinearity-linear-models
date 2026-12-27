# Data

## Source and licence

**Air Quality** dataset, UCI Machine Learning Repository.

> Vito, S. (2008). *Air Quality* [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C59K5F

Licence: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
The data is redistributable with attribution. This repository still does **not** commit it
(`data/raw/*` is gitignored), so every run starts from a file that is byte-identical to the
UCI release.

## Manual download

1. Open the dataset page via the DOI above (UCI dataset id 360, "Air Quality").
2. Download the zip archive and extract it.
3. Copy **only** `AirQualityUCI.xlsx` to `data/raw/AirQualityUCI.xlsx`. Do not rename,
   re-save or edit it in Excel.
4. Verify the file before running anything:

   ```powershell
   Get-FileHash data\raw\AirQualityUCI.xlsx -Algorithm SHA256
   ```

   Expected SHA-256:
   `c92d102bb35cd4c0b42c0b6a1336c4065ccdca7069f80a6890ee1b7e3124bd5d`
   (also stored as `RAW_XLSX_SHA256` in `src/config.py`; the audit reports a mismatch).

## Why `.xlsx`, not `.csv`

The archive also ships `AirQualityUCI.csv`. That file rounds several columns: the
`PT08.*` sensors, `NOx(GT)` and `NO2(GT)` to whole numbers, `C6H6(GT)`, `T` and `RH` to one
decimal, and `AH` to four. The workbook keeps the full stored precision. `CO(GT)` and `NMHC(GT)`
are identical in both files.

The workbook values carry single-precision artefacts (for example, `T = -1.8999999761581`
instead of `-1.9`). They are left untouched.

## Layout

Sheet `AirQualityUCI`, 9,357 rows by 15 columns: one row per hour, contiguous from
`2004-03-10 18:00` to `2005-04-04 14:00`. The device was co-located with reference
analysers at road level in an Italian city.

| Column | Meaning | Unit |
|---|---|---|
| `Date`, `Time` | Measurement date and hour (combined into `timestamp`) | — |
| `CO(GT)` | Reference analyser, carbon monoxide | mg/m³ |
| `NMHC(GT)` | Reference analyser, non-methane hydrocarbons | µg/m³ |
| `C6H6(GT)` | "Reference" benzene (see the warning below) | µg/m³ |
| `NOx(GT)` | Reference analyser, nitrogen oxides | ppb |
| `NO2(GT)` | Reference analyser, nitrogen dioxide | µg/m³ |
| `PT08.S1(CO)` … `PT08.S5(O3)` | Metal-oxide sensor responses (nominal target gas in brackets) | arbitrary units |
| `T`, `RH`, `AH` | Temperature, relative humidity, absolute humidity | °C, %, unit undocumented |

## Known quirks (all checked in code; see `results/data_audit.json`)

- **Missing values are coded `-200`**, never NaN. Only the exact value `-200` is treated as
  missing. A rule like `value < 0` would wrongly delete the 14 legitimate negative
  temperatures (minimum -1.9 °C).
- **`NMHC(GT)`** is 90.2% missing (8,443 of 9,357). It is only observed until
  `2004-05-01 00:00`, so it is excluded from every model.
- **Shared sensor outages.** Nine columns (`PT08.S1`–`S5`, `T`, `RH`, `AH` and `C6H6(GT)`)
  share one identical missingness mask: 366 rows, spread over **16 separate runs**
  (longest 76 h, 2005-02-08 17:00 to 2005-02-11 20:00). It is not a single block.
- **`C6H6(GT)` is an exact monotone function of `PT08.S2(NMHC)`** in this release. Each of
  the 3,772 distinct S2 values maps to exactly one benzene value, and benzene rises
  strictly with S2 (Spearman ρ = 1, cubic-polynomial R² = 0.999996). It also shares the
  sensor outage mask rather than the analysers' gaps. Treat it as a sensor-derived
  quantity, not an independent reference measurement. Its Pearson r with S2 depends on
  the sample, so it is always quoted with its n:

  | Sample | n | r(C6H6, S2) |
  |---|---:|---:|
  | All valid pairs | 8,991 | 0.9820 |
  | Primary complete cases | 7,344 | 0.9824 |
  | All 12 non-NMHC columns complete | 6,941 | 0.9827 |
- **`AH` tracks `T` and `RH` almost deterministically, but not linearly.** A linear map
  of the Magnus-formula absolute humidity explains R² = 0.9976 of `AH` (n = 8,991). A
  plain linear regression `AH ~ T + RH` explains only R² = 0.8820. VIF auxiliary
  regressions are linear, so they see only the 0.8820. The rest of the coupling is
  nonlinear and invisible to VIF.
- **Soft check, NO2 ≤ NOx.** NO2 is converted to ppb at 25 °C. It exceeds NOx in 5 of
  7,715 paired hours, which is consistent with the temperature-dependent conversion
  factor. The values are reported, not removed.

## Missing-data policy

**Primary analysis: per-design complete cases, no imputation.** A row enters a model
only if the target and every feature of that design are observed. Original timestamps
are kept (no index reset), so chronological splits see the real gaps.

| Design | Columns required | n |
|---|---|---:|
| Primary: `CO(GT)` from 5 sensors + `T`, `RH`, `AH` | 9 | 7,344 |
| Matched sample for any comparison with designs that add analysers | all 12 non-NMHC columns | 6,941 |

Every reported metric carries its `n`.

**Why predictor interpolation is skipped.** Filling predictor gaps of 3 h or less (only
inside a gap, never at the series edges, never the target) would add **5 rows** to the
primary sample's 7,344 (0.07%). The sensor outage is mostly long runs (16 runs; 12 of
them longer than 3 h), so almost every missing-predictor hour sits in a gap too long to
interpolate honestly. A 0.07% change cannot move any result, and the extra code path is
not justified.

**Why short `CO(GT)` gaps are not interpolated either.** `CO(GT)` has 187 gaps. 155 of
them last 3 h or less and cover 166 hours; 145 are single-hour gaps. Where every primary
sensor is observed, that is 153 gaps covering 164 hours (2.2% of the primary sample).
They are deliberately left missing:

1. **It would manufacture targets.** An interpolated `y` is a weighted average of
   neighbouring observed `y` values, not a measurement. Scoring a model against it
   rewards smoothness rather than calibration skill.
2. **It leaks across fold boundaries.** An imputed hour next to a train/test boundary is
   built from targets on both sides, so test-fold labels would contain training-fold
   information. That defeats the time-series split.
3. **It distorts the residual diagnostics.** Linear interpolation adds artificial
   short-range smoothness. That inflates residual autocorrelation (Durbin-Watson,
   Ljung-Box) and shrinks apparent noise variance, which feeds the σ̂² used by the
   HKB/LW ridge estimators and the analytical coefficient covariance.
4. **The gaps are systematic, not random.** 131 of the 145 single-hour `CO(GT)` gaps fall
   at exactly 04:00, which points to a scheduled daily routine on the analyser
   (probably a calibration or zero check). Interpolating them would impose a
   smoothness assumption on a structured process, and every 04:00 target would be
   synthetic.
5. **The gain is small.** About 2% more rows, at the cost of all four problems above.

The counts come from `target_short_gaps` and `count_recoverable_rows` in
`src/data_prep.py` (`results/data_audit.json`).
