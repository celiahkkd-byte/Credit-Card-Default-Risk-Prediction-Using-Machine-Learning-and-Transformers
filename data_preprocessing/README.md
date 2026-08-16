# Credit Card Default Prediction

A data pipeline for analyzing credit card customer default patterns and preparing datasets for machine learning models.

## Overview

This project processes a credit card dataset with 30,000 records and 23 features to:

- Generate 8 exploratory visualizations
- Create datasets for Random Forest and Transformer models
- Split data into 70/15/15 train/validation/test sets

## Project Structure

```text
.
|-- data_pipeline.py                    # Main processing script
|-- default of credit card clients.xls  # Raw data file
|-- pyproject.toml                      # Poetry project configuration
|-- poetry.lock                         # Locked dependency versions
|-- README.md                           # Project documentation
|-- .gitignore                          # Git ignore rules
|-- plots/                              # Output directory: EDA visualizations
`-- cleaned_data/                       # Output directory: preprocessed datasets
```

## Quick Start

1. Install Poetry if needed: `pip install poetry`
2. Install dependencies: `poetry install`
3. Place `default of credit card clients.xls` in the project folder
4. Run the pipeline: `poetry run python data_pipeline.py`

Outputs are written to:

- `plots/` - 8 visualization charts as PNG files
- `cleaned_data/` - 6 CSV files for model training

## What the Script Does

Visualizations:

1. Default rate pie chart
2. Age distribution histogram
3. Credit limit density plot
4. Repayment status distribution
5. Feature correlations heatmap
6. Payment delay trends by month
7. Default rates by gender, education, and marital status
8. Repayment ratio and bill amounts trends

Data processing:

- Splits data into 21,000 train / 4,500 validation / 4,500 test rows
- Random Forest data: cleans anomalies in `EDUCATION` and `MARRIAGE`
- Transformer data: keeps original categorical values and normalizes continuous features

## Features

- `LIMIT_BAL`: Credit limit
- `SEX`: Gender
- `EDUCATION`: Education level
- `MARRIAGE`: Marital status
- `AGE`: Age in years
- `PAY_0` to `PAY_6`: Repayment status over the past 6 months
- `BILL_AMT1` to `BILL_AMT6`: Bill amounts
- `PAY_AMT1` to `PAY_AMT6`: Payment amounts
- `DEFAULT`: Target variable

## Notes

- Uses `random_state=42` for reproducibility
- Run commands from the project root directory
- Python 3.10+ is required
- The `.xls` data file requires `xlrd`, which is included in the Poetry dependencies
