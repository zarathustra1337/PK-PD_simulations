# PK/PD Simulations - Model Fitting

A Python script for simulating pharmacokinetic (PK) concentration data and fitting multiple mathematical models to test goodness of fit.

## Models Implemented

1. **Inverse Polynomial 1**: `C = B1 + B2/t + B3/t²`
2. **Inverse Polynomial 2**: `C = B1 + B2/t + B3/t² + B4/t³`
3. **Inverse Polynomial 3**: `C = B1 + B2/t + B3/t² + B4/t³ + B5/t⁴`
4. **Exponential Model** (Biologically-rooted): `C = A·exp(-αt) + B·exp(-βt)`

## Features

- Generates synthetic PK data with configurable error distribution
- Automatically installs required dependencies
- Fits all four models using non-linear least squares optimization
- Calculates Residual Sum of Squares (RSS) for model comparison
- Generates comparison plots and residual plots
- Exports results to CSV

## Requirements

- Python 3.7+
- Dependencies automatically installed: numpy, matplotlib, pandas, scipy

## Usage

```bash
python main.py
```

## Output Files

- `pk_simulation.png` - Plot of simulated data
- `model_fits_comparison.png` - 2×2 grid comparing all model fits
- `residual_plots.png` - Residual analysis for each model
- `pk_concentration_data.csv` - Simulated concentration data

## Author

Developed for PK-PD modeling analysis
