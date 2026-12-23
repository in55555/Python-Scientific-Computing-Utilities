import numpy as np
from scipy.optimize import least_squares

# === User: replace the following arrays with your data ===
omega = 2 * np.pi * np.array([...])
E_prime = np.array([...])
E_doubleprime = np.array([...])

N = 11  # number of Prony branches

def fit_prony(omega, E_exp, Et_exp, N):
    E_inf0 = E_exp[0]
    deltaE = E_exp[-1] - E_inf0
    E_k0 = np.full(N, deltaE / N)
    # tau_min, tau_max = 1/omega.max(), 1/omega.min()
    tau_min0, tau_max0 = 1/omega.max(), 1/omega.min()

    tau_floor_factor = 1.0  # <-- 抬高下限10倍（可改成 2,5,20...）
    tau_min = tau_min0 * tau_floor_factor
    tau_max = tau_max0
    tau_k0 = np.logspace(np.log10(tau_min), np.log10(tau_max), N)
    logtau0 = np.log(tau_k0)
    p0 = np.empty(1 + 2*N)
    p0[0] = E_inf0
    p0[1:1+2*N:2] = E_k0
    # p0[2:1+2*N:2] = tau_k0
    p0[2:1+2*N:2] = logtau0

    def residuals(p, omega, E_exp, Et_exp):
        E_inf = p[0]
        E_k = p[1:1+2*N:2]
        # tau_k = p[2:1+2*N:2]
        tau_k = np.exp(p[2:1+2*N:2])  # 永远 > 0
        E_model = E_inf + sum(E_k[i] * (omega**2 * tau_k[i]**2) / (1 + omega**2 * tau_k[i]**2)
                              for i in range(N))
        Et_model = sum(E_k[i] * (omega * tau_k[i]) / (1 + omega**2 * tau_k[i]**2)
                       for i in range(N))
        return np.concatenate([E_model - E_exp, Et_model - Et_exp])
        # wE  = 1.0 / (np.mean(np.abs(E_exp))  + 1e-12)
        # wEt = 1.0 / (np.mean(np.abs(Et_exp)) + 1e-12)

        # r1 = (E_model  - E_exp)  * wE
        # r2 = (Et_model - Et_exp) * wEt
        # return np.concatenate([r1, r2])

    # res = least_squares(residuals, p0, args=(omega, E_exp, Et_exp))
    # --- bounds: E_inf>=0, E_k>=0, logtau free (or bounded if you want) ---
    lb = np.full_like(p0, -np.inf)
    ub = np.full_like(p0,  np.inf)
    lb[0] = 0.0
    lb[1:1+2*N:2] = 0.0  # E_k >= 0
    
    # add bounds for logtau to prevent overflow / nonphysical search
    # tau_min, tau_max = 1/omega.max(), 1/omega.min()
    # lb[2:1+2*N:2] = np.log(tau_min/1)
    # ub[2:1+2*N:2] = np.log(tau_max*1000)
    tau_min0, tau_max0 = 1/omega.max(), 1/omega.min()

    tau_floor_factor = 1/1000  # <-- 必须和上面一致
    lb[2:1+2*N:2] = np.log(tau_min0 * tau_floor_factor)   # 抬高下限
    ub[2:1+2*N:2] = np.log(tau_max0 * 1000)               # 上限仍放宽

    res = least_squares(residuals, p0, args=(omega, E_exp, Et_exp), bounds=(lb, ub), max_nfev=20000)

    p = res.x
    E_inf = p[0]
    E_k = p[1:1+2*N:2]
    # tau_k = p[2:1+2*N:2]
    tau_k = np.exp(p[2:1+2*N:2])   # <-- 这行改掉
    return E_inf, E_k, tau_k

# Perform fit
E_inf, E_k, tau_k = fit_prony(omega, E_prime, E_doubleprime, N)

# Print results
print("Fitted Prony parameters (N=11):")
print(f"E_inf = {E_inf:.6e}")
for i in range(N):
    print(f"E_{i+1} = {E_k[i]:.6e}, tau_0_{i+1} = {tau_k[i]:.6e}")
