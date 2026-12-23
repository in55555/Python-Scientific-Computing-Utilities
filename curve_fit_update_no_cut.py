import numpy as np
from scipy.optimize import curve_fit
from scipy.optimize import differential_evolution, least_squares

# === 1. 准备你的 5 条实验数据列表（请替换 [...] 为实际数据） ===
c1_list, T1_list, dcdt1_list = [...]
c2_list, T2_list, dcdt2_list = [...]
c3_list, T3_list, dcdt3_list = [...]
c4_list, T4_list, dcdt4_list = [...]
c5_list, T5_list, dcdt5_list = [...]

# Kissinger 初估活化能（可选，用于 initial）
eps1_kiss = ...
eps2_kiss = 0.8 * eps1_kiss

all_c, all_T, all_dcdt = [], [], []

# === 2. 对每条曲线分别处理：替换负值、裁剪c防溢出 ===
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

    # 替换负值：将 c 和 dcdt 中小于 0 的值设为 0
    c[c < 0] = 0.0
    dcdt[dcdt < 0] = 0.0

    # 裁剪 c 防止溢出
    c = np.clip(c, 1e-8, 1 - 1e-8)

    # 累积
    all_c.append(c)
    all_T.append(T)
    all_dcdt.append(dcdt)

# === 3. 合并所有实验数据 ===
c_data    = np.concatenate(all_c)
T_data    = np.concatenate(all_T)
dcdt_data = np.concatenate(all_dcdt)

# === 4. 定义拟合模型（T in °C，内部转换为 K） ===
def model(vars, A1, A2, E1, E2, m, n):
    c, T = vars
    Tk = T + 273.15
    term1 = A1 * np.exp(-E1 / Tk)
    term2 = A2 * np.exp(-E2 / Tk) * c**m
    return (1 - c)**n * (term1 + term2)

# === 5. 初始猜测 & 边界 ===

initial      = [...]
lower_bounds = [...]
upper_bounds = [...]
bounds = list(zip(lower_bounds, upper_bounds))

# --- 预先找出“起始平坦零段”结束的温度 T_onset ---
# 用一个小阈值判定非零点
threshold = 1e-6
idx_nonzero = np.where(dcdt_data > threshold)[0]
if idx_nonzero.size == 0:
    raise ValueError("没有检测到非零段，请检查 dcdt_data")
T_onset = T_data[idx_nonzero[0]]
print(f"Detected onset at T = {T_onset:.2f} °C")

# 定义模型（和你的 model 一致）
def model_rate(params, c, T):
    A1, A2, E1, E2, m, n = params
    Tk = T + 273.15
    return (1 - c)**n * (
        A1 * np.exp(-E1 / Tk)
      + A2 * np.exp(-E2 / Tk) * c**m
    )

# 残差函数：在 T<T_onset 时强制残差为 0
def residuals(params, c, T, dcdt):
    pred = model_rate(params, c, T)
    res  = pred - dcdt
    # 对平坦零段，把残差清零
    res[T < T_onset] = 0.0
    return res

# 目标函数给差分进化用
def obj_fun(params):
    r = residuals(params, c_data, T_data, dcdt_data)
    return np.sum(r**2)

# 1) 全局搜索
result_de = differential_evolution(obj_fun, bounds, maxiter=500, tol=1e-6, polish=False)
x0 = result_de.x

# 2) 局部微调
res_ls = least_squares(
    residuals,
    x0,
    bounds=(lower_bounds, upper_bounds),
    args=(c_data, T_data, dcdt_data),
    xtol=1e-12, ftol=1e-12
)
popt = res_ls.x

# === 7. 打印结果 ===
A1_fit, A2_fit, E1_fit, E2_fit, m_fit, n_fit = popt
print("Fitted parameters:")
print(f"A1 = {A1_fit:.3e}")
print(f"A2 = {A2_fit:.3e}")
print(f"E1 = {E1_fit:.3f}")
print(f"E2 = {E2_fit:.3f}")
print(f"m  = {m_fit:.3f}")
print(f"n  = {n_fit:.3f}")
