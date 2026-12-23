import numpy as np
from scipy.optimize import curve_fit

# --- 1. 你的实验数据 ---
# 温度数组 (°C)
T = np.array([...])
# 对应高频储能模量 E'(100Hz,T) (MPa)
E_hf = np.array([...])

# --- 2. 计算 b_T ---
bT = E_hf / E_hf[-1]   # 参考点是最后的 120°C -> bT(120)=1

# --- 3a. 用二次多项式拟合 bT(T) ---
coeffs_poly = np.polyfit(T, bT, deg=2)
poly = np.poly1d(coeffs_poly)

# --- 3b. 用对数线性拟合 ln(bT)=A*T+B ---
def linlog(T, A, B):
    return A*T + B
popt, _ = curve_fit(linlog, T, np.log(bT))
A, B = popt

# 打印拟合系数
print("二次多项式 b_T=c2 T^2+c1 T+c0 :", coeffs_poly)
print("对数线性 ln b_T=A T + B:  A =", A, "B =", B)
