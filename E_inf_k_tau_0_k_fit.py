import numpy as np

# Given data for three cure degrees
phi = np.array([...])

# Prony parameters at these cure degrees
E_inf_list = np.array([...])  # MPa
E1_list    = np.array([...])
E2_list    = np.array([...])
E3_list    = np.array([...])

tau1_list  = np.array([...])  # s
tau2_list  = np.array([...])
tau3_list  = np.array([...])

# Fit E_inf, E1, E2, E3 with quadratic polynomial: P(phi) = a*phi^2 + b*phi + c
coeffs_E = {}
for name, data in [
    ('E_inf', E_inf_list),
    ('E1',    E1_list),
    ('E2',    E2_list),
    ('E3',    E3_list),
]:
    coeffs_E[name] = np.polyfit(phi, data, deg=2)

# Fit ln(tau1), ln(tau2), ln(tau3) with quadratic polynomial
coeffs_tau = {}
for name, data in [
    ('tau1',  tau1_list),
    ('tau2',  tau2_list),
    ('tau3',  tau3_list),
]:
    log_y = np.log(data)
    coeffs_tau[name] = np.polyfit(phi, log_y, deg=2)

# Print results
print("Quadratic fit for E parameters (P(phi)=a*phi^2 + b*phi + c):")
for name, (a, b, c) in coeffs_E.items():
    print(f"{name}: a={a:.6e}, b={b:.6e}, c={c:.6e}")

print("\nQuadratic fit for ln(tau) parameters (ln(tau)=a*phi^2 + b*phi + c):")
for name, (a, b, c) in coeffs_tau.items():
    print(f"{name}: a={a:.6e}, b={b:.6e}, c={c:.6e}")
