from flask import Flask, render_template
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import os

app = Flask(__name__)

def pdf_func(z, lam, mu, c):
    """
    Proposed PDF function: p_hat(z) = c * exp(-lambda * (z - mu)^2)
    """
    return c * np.exp(-lam * (z - mu)**2)

def get_learned_parameters():
    # 0. Configuration
    roll_number = 102303052
    dataset_path = 'city_day.csv'
    
    if not os.path.exists(dataset_path):
        return None

    # 1. Load the NO2 feature (x) from the dataset
    df = pd.read_csv(dataset_path)
    if 'NO2' not in df.columns:
        return None
    
    x = df['NO2'].dropna().values
    if len(x) == 0:
        return None

    # 2. Compute roll-number-dependent constants
    r_mod_7 = roll_number % 7
    r_mod_5 = roll_number % 5
    a_r = 0.05 * r_mod_7
    b_r = 0.3 * (r_mod_5 + 1)

    # 3. Transform x to z
    z = x + a_r * np.sin(b_r * x)

    # 4. Fit parameters lambda, mu, and c
    counts, bin_edges = np.histogram(z, bins=100, density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    initial_mu = np.mean(z)
    initial_lam = 1.0 / (2 * np.var(z)) if np.var(z) != 0 else 1.0
    initial_c = np.max(counts)

    try:
        popt, pcov = curve_fit(pdf_func, bin_centers, counts, p0=[initial_lam, initial_mu, initial_c])
        return {
            "roll_number": roll_number,
            "a_r": a_r,
            "b_r": b_r,
            "lambda": popt[0],
            "mu": popt[1],
            "c": popt[2]
        }
    except:
        return None

@app.route('/')
def home():
    params = get_learned_parameters()
    if params is None:
        return "Error loading data or fitting parameters.", 500
    return render_template('index.html', results=params)

if __name__ == "__main__":
    # For local running
    app.run(debug=True, port=int(os.environ.get("PORT", 5000)), host='0.0.0.0')

