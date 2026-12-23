import numpy as np

# Given data for three cure degrees
phi = np.array([...])

# ===== E_inf =====
E_inf_list = np.array([...])  # MPa

# ===== E_k (k=1..7) =====
E1_list = np.array([...])
E2_list = np.array([...])
E3_list = np.array([...])
E4_list = np.array([...])
E5_list = np.array([...])

E6_list = np.array([...])

E7_list = np.array([...])

# ===== tau_k (k=1..7) =====
tau1_list = np.array([...])  # s
tau2_list = np.array([...])
tau3_list = np.array([...])
tau4_list = np.array([...])
tau5_list = np.array([...])

tau6_list = np.array([...])

tau7_list = np.array([...])

# Fit E_inf, E1, E2, E3 with quadratic polynomial: P(phi) = a*phi^2 + b*phi + c
coeffs_E = {}
for name, data in [
    ('E_inf', E_inf_list),
    ('E1',    E1_list),
    ('E2',    E2_list),
    ('E3',    E3_list),
    ('E4',    E4_list),
    ('E5',    E5_list),
    ('E6',    E6_list),
    ('E7',    E7_list),
]:
    coeffs_E[name] = np.polyfit(phi, data, deg=2)

# Fit ln(tau1), ln(tau2), ln(tau3) with quadratic polynomial
coeffs_tau = {}
for name, data in [
    ('tau1',  tau1_list),
    ('tau2',  tau2_list),
    ('tau3',  tau3_list),
    ('tau4',  tau4_list),
    ('tau5',  tau5_list),
    ('tau6',  tau6_list),
    ('tau7',  tau7_list),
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
    
# =========================
# ADD: ln-fit for Ek (E1..E7) to guarantee Ek > 0
# (Original code above is untouched; this is appended.)
# =========================
coeffs_E_log = {}
for name, data in [
    ('E1',    E1_list),
    ('E2',    E2_list),
    ('E3',    E3_list),
    ('E4',    E4_list),
    ('E5',    E5_list),
    ('E6',    E6_list),
    ('E7',    E7_list),
]:
    log_y = np.log(data)
    coeffs_E_log[name] = np.polyfit(phi, log_y, deg=2)

print("\nQuadratic fit for ln(Ek) parameters (ln(Ek)=a*phi^2 + b*phi + c):")
for name, (a, b, c) in coeffs_E_log.items():
    print(f"{name}: a={a:.6e}, b={b:.6e}, c={c:.6e}")

# (Optional helper) evaluate Ek at a given phi0 using ln-fit:
# phi0 = 0.85
# E1_phi0 = np.exp(np.polyval(coeffs_E_log['E1'], phi0))
