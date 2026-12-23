import numpy as np

# Given data for three cure degrees
phi = np.array([...])

taup_list = np.array([...])  # s

# Fit ln(taup) with quadratic polynomial
coeffs_tau = {}
for name, data in [
    ('taup',  taup_list),
]:
    log_y = np.log(data)
    coeffs_tau[name] = np.polyfit(phi, log_y, deg=2)

# Print results
print("\nQuadratic fit for ln(tau) parameters (ln(taup)=a*phi^2 + b*phi + c):")
for name, (a, b, c) in coeffs_tau.items():
    print(f"{name}: a={a:.6e}, b={b:.6e}, c={c:.6e}")
