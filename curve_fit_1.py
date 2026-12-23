import numpy as np
from scipy.optimize import curve_fit

# 1. 准备数据：数组 c_data, T_data, dcdt_data
c_data_list=[...]
T_data_list=[...]
dcdt_data_list=[...]
eps1_kiss=...
eps2_kiss=0.5 * eps1_kiss

c_data = np.array(c_data_list, dtype=float)
T_data = np.array(T_data_list, dtype=float)
dcdt_data = np.array(dcdt_data_list, dtype=float)

# 2. 现在就可以做掩码筛选
mask = (c_data > 0) & (T_data > 0) & np.isfinite(c_data) & np.isfinite(T_data) & np.isfinite(dcdt_data)

# 3. 用掩码过滤，得到“干净”的数据
c_data = c_data[mask]
T_data = T_data[mask]
dcdt_data = dcdt_data[mask]

c_data = np.clip(c_data, 1e-8, 1.0-1e-8)

# 2. 定义模型函数
def model(vars, A1, A2, E1, E2, m, n):
    c, T = vars
    term1 = A1 * np.exp(-E1 / T)
    term2 = A2 * np.exp(-E2 / T) * c**m
    return (1 - c)**n * (term1 + term2)

# 3. 初始猜测
initial = [...]

lower_bounds = [1e-6, 1e-3, 1000, 1000, 0.01, 0.1]
upper_bounds = [10.0, 1e8, 20000, 20000, 2.0, 5.0]

# 4. 拟合
popt, pcov = curve_fit(
    model,
    (c_data, T_data),
    dcdt_data,
    p0=initial,
    bounds=(lower_bounds, upper_bounds),
    maxfev=20000
)

# popt 就是最优 [A1, A2, E1, E2, m, n]
print(popt)
