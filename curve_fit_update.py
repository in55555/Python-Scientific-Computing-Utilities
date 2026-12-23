import numpy as np
from scipy.optimize import curve_fit

# === 1. 分别准备你的 5 条实验数据列表（请替换 [...] 为实际数据） ===
c1_list, T1_list, dcdt1_list = [...]
c2_list, T2_list, dcdt2_list = [...]
c3_list, T3_list, dcdt3_list = [...]
c4_list, T4_list, dcdt4_list = [...]
c5_list, T5_list, dcdt5_list = [...]

# Kissinger 初估活化能（可选，用于 initial）
eps1_kiss = ...
eps2_kiss = 0.5 * eps1_kiss

all_c, all_T, all_dcdt = [], [], []

# === 2. 对每条曲线分别处理：清洗、截断、裁剪 ===
for c_list, T_list, dcdt_list in [
    (c1_list, T1_list, dcdt1_list),
    (c2_list, T2_list, dcdt2_list),
    (c3_list, T3_list, dcdt3_list),
    (c4_list, T4_list, dcdt4_list),
    (c5_list, T5_list, dcdt5_list),
]:
    # 转为 NumPy 数组
    c = np.array(c_list, dtype=float)
    T = np.array(T_list, dtype=float)
    dcdt = np.array(dcdt_list, dtype=float)

    # 清洗：剔除 c<=0, T<=0, NaN, Inf
    mask = (
        (c > 0) & (T > 0) &
        np.isfinite(c) & np.isfinite(T) & np.isfinite(dcdt)
    )
    c, T, dcdt = c[mask], T[mask], dcdt[mask]

    # 截断：找第一个 dc/dt > 0 的位置，丢掉之前的负吸热段
    positive_idxs = np.where(dcdt > 0)[0]
    if positive_idxs.size > 0:
        idx0 = positive_idxs[0]
        c, T, dcdt = c[idx0:], T[idx0:], dcdt[idx0:]

    # 裁剪 c 防止溢出
    c = np.clip(c, 1e-8, 1 - 1e-8)

    # 累积
    all_c.append(c)
    all_T.append(T)
    all_dcdt.append(dcdt)

# === 3. 合并所有实验数据 ===
c_data   = np.concatenate(all_c)
T_data   = np.concatenate(all_T)
dcdt_data= np.concatenate(all_dcdt)

# === 4. 定义拟合模型（不加 R） ===
def model(vars, A1, A2, E1, E2, m, n):
    c, T = vars
    term1 = A1 * np.exp(-E1 / (T + 273.15))
    term2 = A2 * np.exp(-E2 / (T + 273.15)) * c**m
    return (1 - c)**n * (term1 + term2)

# === 5. 初始猜测 & 边界 ===
initial      = [...]
lower_bounds = [1e-6, 1e-3, 1000, 1000, 0.01, 0.1]
upper_bounds = [10.0, 1e8, 20000, 20000, 2.0, 5.0]

# === 6. 全局拟合 ===
popt, pcov = curve_fit(
    model,
    (c_data, T_data),
    dcdt_data,
    p0=initial,
    bounds=(lower_bounds, upper_bounds),
    maxfev=20000
)

# === 7. 打印结果 ===
A1_fit, A2_fit, E1_fit, E2_fit, m_fit, n_fit = popt
print("Fitted parameters:")
print(f"A1 = {A1_fit:.3e}")
print(f"A2 = {A2_fit:.3e}")
print(f"E1 = {E1_fit:.3f}")
print(f"E2 = {E2_fit:.3f}")
print(f"m  = {m_fit:.3f}")
print(f"n  = {n_fit:.3f}")
