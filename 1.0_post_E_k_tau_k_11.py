import numpy as np
from scipy.optimize import lsq_linear  # <-- NEW: 用线性最小二乘（带约束）替代 least_squares

# === User: replace the following arrays with your data ===
omega = 2 * np.pi * np.array([...])
E_prime = np.array([...])
E_doubleprime = np.array([...])

N = 11  # <-- CHANGED: 11 个支路

# ====== 你已有的 taup（单位：s）放这里 ======
taup = ...  # <-- TODO: 改成你的 taup 数值，比如 taup = ...

# def generate_tau_k_from_taup(taup, omega, N):
    # """
    # 用 taup 生成 N 个 tau_k。

    # 推荐方案（更稳）：让 tau_k 覆盖你的频率窗口对应的时间窗 [1/omega_max, 1/omega_min]，
    # 且以 taup 为中心在 log10 轴上均匀展开。
    # """
    # tau_min, tau_max = 1.0 / omega.max(), 1.0 / omega.min()

    # 在 log10 轴上，让 tau_k 覆盖 [tau_min, tau_max]
    # m_min = np.log10(tau_min / taup)
    # m_max = np.log10(tau_max / taup)
    # m_k = np.linspace(m_min, m_max, N)   # 11 个支路的指数 m_k
    # tau_k = taup * (10.0 ** m_k)
    # return tau_k, m_k
    
# def generate_tau_k_from_taup(taup, omega, N):
    # """
    # O’Brien 风格：tau_k = taup * 10^{m_k}
    # N=11 -> m_k = [-5,-4,-3,-2,-1,0,1,2,3,4,5]
    # """
    # assert N % 2 == 1, "N must be odd for symmetric integer decades."
    # half = N // 2
    # m_k = np.arange(-half, half + 1, 1)      # 整数 decade
    # tau_k = taup * (10.0 ** m_k)
    # return tau_k, m_k
    
def generate_tau_k_from_taup(taup, omega, N):
    """
    真·缩范围版本（推荐）：
    - 让 tau_k 覆盖 DMA 可观测时间窗附近，而不是 taup*10^{±5} 那种乱来。
    - mk 不是整数 decade，而是一组“固定的浮点 decade 位置”，这样 N=11 才能塞得下且尽量都有效。
    - 如果你后面要对不同 phi 做拟合并保持支路一一对应：mk 必须固定不变。
      本函数支持“第一次调用生成 mk_fixed，以后永远复用” -> 你不用改主程序。

    你只要改 pad_decades 就能控制缩得更紧/更松：
      pad_decades=1.0  -> 覆盖 [tau_min/10, tau_max*10]
      pad_decades=0.5  -> 更集中（更容易让每根 Ek 都不为0）
    """

    pad_decades = 1.0  # 觉得还有支路无效就改成 0.5；更宽就 1.5

    tau_min = 1.0 / omega.max()
    tau_max = 1.0 / omega.min()

    tau_lo = tau_min / (10.0 ** pad_decades)
    tau_hi = tau_max * (10.0 ** pad_decades)

    # ---------- 关键：mk 固定 ----------
    # 第一次调用：根据“参考 taup”生成固定 mk；后续调用：直接复用同一组 mk
    # 默认把第一次的 taup 当作参考 taup_ref（你现在就是 taup=...），不用你改主程序。
    if not hasattr(generate_tau_k_from_taup, "_m_k_fixed"):
        taup_ref = ...  # 第一次调用时的 taup 当作参考

        m_min = np.log10(tau_lo / taup_ref)
        m_max = np.log10(tau_hi / taup_ref)

        # 用 N 个点均匀铺在 [m_min, m_max]，mk 是固定浮点
        generate_tau_k_from_taup._m_k_fixed = np.linspace(m_min, m_max, N)

    m_k = generate_tau_k_from_taup._m_k_fixed

    # 用当前 taup 生成 tau_k（支路位置随 taup 平移，但 mk 不变 -> 一一对应）
    tau_k = taup * (10.0 ** m_k)
    return tau_k, m_k

def fit_prony_fixed_tau(omega, E_exp, Et_exp, tau_k):
    """
    固定 tau_k，只拟合 E_inf 和 E_k（并强制非负）。
    通过构造线性方程组来拟合：
        E'(ω)  = E_inf + Σ E_k * (ω^2 τ_k^2)/(1+ω^2 τ_k^2)
        E''(ω) =         Σ E_k * (ω τ_k)/(1+ω^2 τ_k^2)
    """
    omega = np.asarray(omega)
    E_exp = np.asarray(E_exp)
    Et_exp = np.asarray(Et_exp)
    tau_k = np.asarray(tau_k)

    w = omega[:, None] * tau_k[None, :]
    denom = 1.0 + w**2

    f = (w**2) / denom          # 对应 E' 的每支路系数
    g = (w) / denom             # 对应 E'' 的每支路系数

    M = omega.size
    # A 的列： [E_inf, E1, E2, ..., EN]
    A1 = np.hstack([np.ones((M, 1)), f])        # E' 部分：E_inf 系数=1
    A2 = np.hstack([np.zeros((M, 1)), g])       # E'' 部分：E_inf 系数=0
    A = np.vstack([A1, A2])

    y = np.concatenate([E_exp, Et_exp])

    # 可选：给 E' 和 E'' 做量级归一（避免 E' 权重大过 E''）
    # wE  = 1.0 / (np.mean(np.abs(E_exp))  + 1e-12)
    # wEt = 1.0 / (np.mean(np.abs(Et_exp)) + 1e-12)
    # W = np.concatenate([np.full(M, wE), np.full(M, wEt)])
    # A_w = A * W[:, None]
    # y_w = y * W

    # 非负约束：E_inf>=0, E_k>=0
    lb = np.zeros(1 + len(tau_k))
    ub = np.full(1 + len(tau_k), np.inf)

    res = lsq_linear(A, y, bounds=(lb, ub), max_iter=20000)
    p = res.x
    E_inf = p[0]
    E_k = p[1:]
    return E_inf, E_k, res

# ====== 生成 tau_k，并拟合 ======
tau_k, m_k = generate_tau_k_from_taup(taup, omega, N)
E_inf, E_k, res = fit_prony_fixed_tau(omega, E_prime, E_doubleprime, tau_k)

# ====== 打印结果 ======
print(f"Fixed-tau Prony fit (N={N}) using taup={taup:.6e} s")
print(f"E_inf = {E_inf:.6e}")
for i in range(N):
    print(f"E_{i+1} = {E_k[i]:.6e}, tau_{i+1} = {tau_k[i]:.6e} (m={m_k[i]:+.3f})")

print("\nSolver status:", res.status, "| cost:", res.cost, "| optimality:", res.optimality)
