# Assignment 1 - Probability Density Function

This repository is a starter scaffold for your assignment work.

## Files

- `app.py`: entry point for your own implementation.
- `.gitignore`: Python ignores.

## Suggested workflow

1. Load the NO2 feature (`x`) from the dataset.
2. Compute your roll-number-dependent constants:
   - `a_r = 0.05 * (r mod 7)`
   - `b_r = 0.3 * (r mod 5 + 1)`
3. Transform each `x` to `z` using:
   - `z = x + a_r * sin(b_r * x)`
4. Fit parameters `lambda`, `mu`, and `c` for:
   - `p_hat(z) = c * exp(-lambda * (z - mu)^2)`
5. Validate the fit and record final parameter values for submission.

## Run

```powershell
python app.py
```

Implement all assignment logic in `app.py` using your own work.
