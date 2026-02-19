import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
import os

def pdf_func(z, lam, mu, c):
    """
    Proposed PDF function: p_hat(z) = c * exp(-lambda * (z - mu)^2)
    """
    return c * np.exp(-lam * (z - mu)**2)

def main() -> None:
    # 0. Configuration
    roll_number = 102303052
    dataset_path = 'city_day.csv'
    
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found. Please ensure it is in the current directory.")
        return

    # 1. Load the NO2 feature (x) from the dataset
    print(f"Loading data from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    if 'NO2' not in df.columns:
        print("Error: 'NO2' column not found in dataset.")
        return
    
    x = df['NO2'].dropna().values
    print(f"Loaded {len(x)} NO2 samples.")

    # 2. Compute roll-number-dependent constants
    # a_r = 0.05 * (r mod 7)
    # b_r = 0.3 * (r mod 5 + 1)
    r_mod_7 = roll_number % 7
    r_mod_5 = roll_number % 5
    
    a_r = 0.05 * r_mod_7
    b_r = 0.3 * (r_mod_5 + 1)
    
    print(f"Roll Number: {roll_number}")
    print(f"Constants calculated: a_r = {a_r:.4f}, b_r = {b_r:.4f}")

    # 3. Transform each x to z using: z = x + a_r * sin(b_r * x)
    z = x + a_r * np.sin(b_r * x)
    print("Data transformation completed.")

    # 4. Fit parameters lambda, mu, and c
    # We use a histogram to estimate the empirical probability density
    # Then fit the Gaussian-like function to this density.
    
    # Calculate empirical PDF via histogram
    counts, bin_edges = np.histogram(z, bins=100, density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Initial guesses for the parameters
    # lam = 1 / (2 * sigma^2), mu = mean, c = max_height
    initial_mu = np.mean(z)
    initial_lam = 1.0 / (2 * np.var(z)) if np.var(z) != 0 else 1.0
    initial_c = np.max(counts)

    print("Fitting parameters lambda, mu, and c...")
    try:
        popt, pcov = curve_fit(pdf_func, bin_centers, counts, p0=[initial_lam, initial_mu, initial_c])
        lam_val, mu_val, c_val = popt
        
        # 5. Output results
        print("-" * 30)
        print("Final Parameters Learned:")
        print(f"Lambda:   {lam_val:.8f}")
        print(f"Mu:       {mu_val:.8f}")
        print(f"C:        {c_val:.8f}")
        print("-" * 30)
        
        # Save results to a file for reference
        with open("assignment_results.txt", "w") as f:
            f.write(f"Roll Number: {roll_number}\n")
            f.write(f"a_r: {a_r}\n")
            f.write(f"b_r: {b_r}\n")
            f.write(f"Lambda: {lam_val}\n")
            f.write(f"Mu: {mu_val}\n")
            f.write(f"C: {c_val}\n")
            
    except Exception as e:
        print(f"Error during curve fitting: {e}")

if __name__ == "__main__":
    main()
