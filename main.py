import subprocess
import sys

# Check and install required packages
required_packages = ['numpy', 'matplotlib', 'pandas', 'scipy']
for package in required_packages:
    try:
        __import__(package)
    except ImportError:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Define time points:
# First 2 hours: every 30 minutes
# 2 to 6 hours: every hour
# Then at 9 and 12 hours
# After that: at 18, 24, 48, and 72 hours
t_0_2h = np.arange(0, 2.01, 0.5)      # 0, 0.5, 1, 1.5, 2
t_2_6h = np.arange(3, 7, 1)           # 3, 4, 5, 6
t_special = np.array([9, 12, 18, 24, 48, 72])  # 9, 12, 18, 24, 48, 72 hours
t = np.concatenate([t_0_2h, t_2_6h, t_special])

# PK model: C = 8*exp(-0.3*t) + 2*exp(-0.01*t) + error
# Define error distribution (mean = 0, variance = 0.4)
error_std = np.sqrt(0.4)  # Standard deviation (sqrt of variance)

# Calculate true concentration
C_true = 8 * np.exp(-0.3 * t) + 2 * np.exp(-0.01 * t)

# Add random error (normal distribution)
error = np.random.normal(0, error_std, size=len(t))
C_observed = C_true + error

# Create a DataFrame to display results (optional)
import pandas as pd
data = pd.DataFrame({
    'Time (hours)': t,
    'True Concentration': C_true,
    'Error': error,
    'Observed Concentration': C_observed
})

# Display first few rows
print("Simulated PK Concentration Data")
print("=" * 60)
print(data.head(10))
print("\nData Summary:")
print(f"Time range: {t.min():.2f} - {t.max():.2f} hours")
print(f"Concentration range: {C_observed.min():.4f} - {C_observed.max():.4f}")
print(f"Mean concentration: {C_observed.mean():.4f}")
print(f"Standard deviation: {C_observed.std():.4f}")

# Plot the results
plt.figure(figsize=(10, 6))
plt.plot(t, C_true, 'b-', linewidth=2, label='True Concentration')
plt.scatter(t, C_observed, alpha=0.5, s=20, label='Observed Concentration')
plt.xlabel('Time (hours)', fontsize=12)
plt.ylabel('Concentration (ng/mL)', fontsize=12)
plt.title('PK Model Simulation: C = 8exp(-0.3t) + 2exp(-0.01t) + error', fontsize=13)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.xticks(np.arange(0, 73, 12))
plt.tight_layout()
plt.savefig('pk_simulation.png', dpi=300)
plt.close()

# Save data to CSV
data.to_csv('pk_concentration_data.csv', index=False)
print("\nData saved to 'pk_concentration_data.csv'")
print("Plot saved to 'pk_simulation.png'")
print("Proceeding to model fitting...")

# Define the four models
def model1(t, B1, B2, B3):
    """Model 1: C = B1 + B2*(1/t) + B3*(1/t^2)"""
    return B1 + B2/t + B3/(t**2)

def model2(t, B1, B2, B3, B4):
    """Model 2: C = B1 + B2*(1/t) + B3*(1/t^2) + B4*(1/t^3)"""
    return B1 + B2/t + B3/(t**2) + B4/(t**3)

def model3(t, B1, B2, B3, B4, B5):
    """Model 3: C = B1 + B2*(1/t) + B3*(1/t^2) + B4*(1/t^3) + B5*(1/t^4)"""
    return B1 + B2/t + B3/(t**2) + B4/(t**3) + B5/(t**4)

def model4(t, A, alpha, B, beta):
    """Model 4: C = A*exp(-alpha*t) + B*exp(-beta*t)"""
    return A*np.exp(-alpha*t) + B*np.exp(-beta*t)

# Remove first few points where 1/t terms might be unstable (near t=0)
# Use data from t > 0.5 for models 1-3
mask = t > 0.5
t_fit = t[mask]
C_fit = C_observed[mask]

# Dictionary to store results
results = {}

print("\n" + "="*70)
print("STARTING MODEL FITTING...")
print("="*70)

# ============================================================================
# Inverse Polynomial 1 Fit
# ============================================================================
print("\nFitting Inverse Polynomial 1...")
try:
    popt1, _ = curve_fit(model1, t_fit, C_fit, p0=[1, 1, 1], maxfev=5000)
    C_pred1 = model1(t_fit, *popt1)
    rss1 = np.sum((C_fit - C_pred1)**2)
    results['Inverse Poly 1'] = {'params': popt1, 'rss': rss1, 'model': model1, 'param_names': ['B1', 'B2', 'B3']}
    print("\n" + "="*70)
    print("INVERSE POLYNOMIAL 1: C = B1 + B2*(1/t) + B3*(1/t^2)")
    print("="*70)
    print(f"Parameter Estimates:")
    print(f"  B1 = {popt1[0]:.6f}")
    print(f"  B2 = {popt1[1]:.6f}")
    print(f"  B3 = {popt1[2]:.6f}")
    print(f"Residual Sum of Squares (RSS): {rss1:.6f}")
except Exception as e:
    print(f"\nModel 1 fitting failed: {e}")

# ============================================================================
# Inverse Polynomial 2 Fit
# ============================================================================
print("Fitting Inverse Polynomial 2...")
try:
    popt2, _ = curve_fit(model2, t_fit, C_fit, p0=[1, 1, 1, 1], maxfev=5000)
    C_pred2 = model2(t_fit, *popt2)
    rss2 = np.sum((C_fit - C_pred2)**2)
    results['Inverse Poly 2'] = {'params': popt2, 'rss': rss2, 'model': model2, 'param_names': ['B1', 'B2', 'B3', 'B4']}
    print("\n" + "="*70)
    print("INVERSE POLYNOMIAL 2: C = B1 + B2*(1/t) + B3*(1/t^2) + B4*(1/t^3)")
    print("="*70)
    print(f"Parameter Estimates:")
    print(f"  B1 = {popt2[0]:.6f}")
    print(f"  B2 = {popt2[1]:.6f}")
    print(f"  B3 = {popt2[2]:.6f}")
    print(f"  B4 = {popt2[3]:.6f}")
    print(f"Residual Sum of Squares (RSS): {rss2:.6f}")
except Exception as e:
    print(f"\nModel 2 fitting failed: {e}")

# ============================================================================
# Inverse Polynomial 3 Fit
# ============================================================================
print("Fitting Inverse Polynomial 3...")
try:
    popt3, _ = curve_fit(model3, t_fit, C_fit, p0=[1, 1, 1, 1, 1], maxfev=5000)
    C_pred3 = model3(t_fit, *popt3)
    rss3 = np.sum((C_fit - C_pred3)**2)
    results['Inverse Poly 3'] = {'params': popt3, 'rss': rss3, 'model': model3, 'param_names': ['B1', 'B2', 'B3', 'B4', 'B5']}
    print("\n" + "="*70)
    print("INVERSE POLYNOMIAL 3: C = B1 + B2*(1/t) + B3*(1/t^2) + B4*(1/t^3) + B5*(1/t^4)")
    print("="*70)
    print(f"Parameter Estimates:")
    print(f"  B1 = {popt3[0]:.6f}")
    print(f"  B2 = {popt3[1]:.6f}")
    print(f"  B3 = {popt3[2]:.6f}")
    print(f"  B4 = {popt3[3]:.6f}")
    print(f"  B5 = {popt3[4]:.6f}")
    print(f"Residual Sum of Squares (RSS): {rss3:.6f}")
except Exception as e:
    print(f"\nModel 3 fitting failed: {e}")

# ============================================================================
# Exponential Model Fit (exponential model - use all data)
# ============================================================================
print("Fitting Exponential Model...")
try:
    # Initial guess based on true parameters
    popt4, _ = curve_fit(model4, t, C_observed, p0=[8, 0.3, 2, 0.01], maxfev=5000)
    C_pred4 = model4(t, *popt4)
    rss4 = np.sum((C_observed - C_pred4)**2)
    results['Exponential'] = {'params': popt4, 'rss': rss4, 'model': model4, 'param_names': ['A', 'alpha', 'B', 'beta']}
    print("\n" + "="*70)
    print("EXPONENTIAL MODEL: C = A*exp(-alpha*t) + B*exp(-beta*t)")
    print("="*70)
    print(f"Parameter Estimates:")
    print(f"  A     = {popt4[0]:.6f}")
    print(f"  alpha = {popt4[1]:.6f}")
    print(f"  B     = {popt4[2]:.6f}")
    print(f"  beta  = {popt4[3]:.6f}")
    print(f"Residual Sum of Squares (RSS): {rss4:.6f}")
except Exception as e:
    print(f"\nModel 4 fitting failed: {e}")

# ============================================================================
# PLOT RESULTS FOR ALL MODELS
# ============================================================================
print("Creating model comparison plots...")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('PK Model Fitting Comparison', fontsize=16, fontweight='bold')

# Plot Inverse Polynomial 1
if 'Inverse Poly 1' in results:
    ax = axes[0, 0]
    popt = results['Inverse Poly 1']['params']
    C_pred = model1(t_fit, *popt)
    ax.scatter(t_fit, C_fit, alpha=0.5, s=20, label='Observed Data')
    ax.plot(t_fit, C_pred, 'r-', linewidth=2, label='Fitted Model')
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Concentration', fontsize=10)
    ax.set_title(f'Inverse Poly 1 (RSS: {results["Inverse Poly 1"]["rss"]:.4f})', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot Inverse Polynomial 2
if 'Inverse Poly 2' in results:
    ax = axes[0, 1]
    popt = results['Inverse Poly 2']['params']
    C_pred = model2(t_fit, *popt)
    ax.scatter(t_fit, C_fit, alpha=0.5, s=20, label='Observed Data')
    ax.plot(t_fit, C_pred, 'g-', linewidth=2, label='Fitted Model')
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Concentration', fontsize=10)
    ax.set_title(f'Inverse Poly 2 (RSS: {results["Inverse Poly 2"]["rss"]:.4f})', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot Inverse Polynomial 3
if 'Inverse Poly 3' in results:
    ax = axes[1, 0]
    popt = results['Inverse Poly 3']['params']
    C_pred = model3(t_fit, *popt)
    ax.scatter(t_fit, C_fit, alpha=0.5, s=20, label='Observed Data')
    ax.plot(t_fit, C_pred, 'b-', linewidth=2, label='Fitted Model')
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Concentration', fontsize=10)
    ax.set_title(f'Inverse Poly 3 (RSS: {results["Inverse Poly 3"]["rss"]:.4f})', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot Exponential Model
if 'Exponential' in results:
    ax = axes[1, 1]
    popt = results['Exponential']['params']
    C_pred = model4(t, *popt)
    ax.scatter(t, C_observed, alpha=0.5, s=20, label='Observed Data')
    ax.plot(t, C_pred, 'purple', linewidth=2, label='Fitted Model')
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Concentration', fontsize=10)
    ax.set_title(f'Exponential (RSS: {results["Exponential"]["rss"]:.4f})', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_fits_comparison.png', dpi=300)
plt.close()

# ============================================================================
# RESIDUAL PLOTS
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Residual Plots for All Models', fontsize=16, fontweight='bold')

# Residuals Inverse Polynomial 1
if 'Inverse Poly 1' in results:
    ax = axes[0, 0]
    popt = results['Inverse Poly 1']['params']
    C_pred = model1(t_fit, *popt)
    residuals = C_fit - C_pred
    ax.scatter(t_fit, residuals, alpha=0.5, s=20, color='red')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Residuals', fontsize=10)
    ax.set_title('Inverse Poly 1 Residuals', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.grid(True, alpha=0.3)

# Residuals Inverse Polynomial 2
if 'Inverse Poly 2' in results:
    ax = axes[0, 1]
    popt = results['Inverse Poly 2']['params']
    C_pred = model2(t_fit, *popt)
    residuals = C_fit - C_pred
    ax.scatter(t_fit, residuals, alpha=0.5, s=20, color='green')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Residuals', fontsize=10)
    ax.set_title('Inverse Poly 2 Residuals', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.grid(True, alpha=0.3)

# Residuals Inverse Polynomial 3
if 'Inverse Poly 3' in results:
    ax = axes[1, 0]
    popt = results['Inverse Poly 3']['params']
    C_pred = model3(t_fit, *popt)
    residuals = C_fit - C_pred
    ax.scatter(t_fit, residuals, alpha=0.5, s=20, color='blue')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Residuals', fontsize=10)
    ax.set_title('Inverse Poly 3 Residuals', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.grid(True, alpha=0.3)

# Residuals Exponential
if 'Exponential' in results:
    ax = axes[1, 1]
    popt = results['Exponential']['params']
    C_pred = model4(t, *popt)
    residuals = C_observed - C_pred
    ax.scatter(t, residuals, alpha=0.5, s=20, color='purple')
    ax.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax.set_xlabel('Time (hours)', fontsize=10)
    ax.set_ylabel('Residuals', fontsize=10)
    ax.set_title('Exponential Residuals', fontsize=11, fontweight='bold')
    ax.set_xticks(np.arange(0, 73, 12))
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('residual_plots.png', dpi=300)
plt.close()

# ============================================================================
# SUMMARY TABLE
# ============================================================================
print("\n" + "="*70)
print("MODEL COMPARISON SUMMARY")
print("="*70)
print(f"{'Model':<20} {'RSS':<15} {'Description':<45}")
print("-"*80)
for model_name in ['Inverse Poly 1', 'Inverse Poly 2', 'Inverse Poly 3', 'Exponential']:
    if model_name in results:
        rss = results[model_name]['rss']
        if model_name == 'Inverse Poly 1':
            desc = "C = B1 + B2/t + B3/t^2"
        elif model_name == 'Inverse Poly 2':
            desc = "C = B1 + B2/t + B3/t^2 + B4/t^3"
        elif model_name == 'Inverse Poly 3':
            desc = "C = B1 + B2/t + B3/t^2 + B4/t^3 + B5/t^4"
        else:
            desc = "C = A*exp(-alpha*t) + B*exp(-beta*t) [BIOLOGICAL]"
        print(f"{model_name:<20} {rss:<15.6f} {desc:<45}")

print("\nPlots saved to 'model_fits_comparison.png' and 'residual_plots.png'")
print("\n" + "="*70)
print("MODEL FITTING COMPLETE!")
print("="*70)
