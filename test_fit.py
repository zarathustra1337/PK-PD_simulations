import numpy as np
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

# Load the data
import pandas as pd
data = pd.read_csv('pk_concentration_data.csv')
t = data['Time (hours)'].values
C_observed = data['Observed Concentration'].values

print(f"Data shape: t={t.shape}, C={C_observed.shape}")
print(f"Time range: {t.min():.2f} to {t.max():.2f}")

# Define model 1
def model1(t, B1, B2, B3):
    return B1 + B2/t + B3/(t**2)

# Remove first few points
mask = t > 0.5
t_fit = t[mask]
C_fit = C_observed[mask]

print(f"Fitting data shape: t_fit={t_fit.shape}, C_fit={C_fit.shape}")
print("Starting fit...")

try:
    popt1, _ = curve_fit(model1, t_fit, C_fit, p0=[1, 1, 1], maxfev=5000)
    print(f"Model 1 fit successful!")
    print(f"Parameters: B1={popt1[0]:.6f}, B2={popt1[1]:.6f}, B3={popt1[2]:.6f}")
    
    C_pred1 = model1(t_fit, *popt1)
    rss1 = np.sum((C_fit - C_pred1)**2)
    print(f"RSS: {rss1:.6f}")
except Exception as e:
    print(f"Model 1 fit failed: {e}")
    import traceback
    traceback.print_exc()
