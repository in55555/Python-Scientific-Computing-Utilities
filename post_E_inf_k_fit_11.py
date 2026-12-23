import numpy as np

# Given data for three cure degrees
phi = np.array([...])

# ===== E_inf =====
E_inf_list = np.array([
    ...])  # MPa

# ===== E_k (k=1..11) =====
E1_list  = np.array([...])
E2_list  = np.array([...])
E3_list  = np.array([...])
E4_list  = np.array([...])
E5_list  = np.array([...])
E6_list  = np.array([...])
E7_list  = np.array([...])
E8_list  = np.array([...])
E9_list  = np.array([...])
E10_list = np.array([...])
E11_list = np.array([...])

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
    ('E8',    E8_list),
    ('E9',    E9_list),
    ('E10',   E10_list),
    ('E11',   E11_list),
]:
    coeffs_E[name] = np.polyfit(phi, data, deg=2)

# Print results
print("Quadratic fit for E parameters (P(phi)=a*phi^2 + b*phi + c):")
for name, (a, b, c) in coeffs_E.items():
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
    ('E8',    E8_list),
    ('E9',    E9_list),
    ('E10',   E10_list),
    ('E11',   E11_list),
]:
    log_y = np.log(data)
    coeffs_E_log[name] = np.polyfit(phi, log_y, deg=2)

print("\nQuadratic fit for ln(Ek) parameters (ln(Ek)=a*phi^2 + b*phi + c):")
for name, (a, b, c) in coeffs_E_log.items():
    print(f"{name}: a={a:.6e}, b={b:.6e}, c={c:.6e}")

# (Optional helper) evaluate Ek at a given phi0 using ln-fit:
# phi0 = 0.85
# E1_phi0 = np.exp(np.polyval(coeffs_E_log['E1'], phi0))
