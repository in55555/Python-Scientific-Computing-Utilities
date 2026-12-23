import numpy as np

# 1. 替换为你的真实数据
phi = np.array([...])         # 固化度
K   = np.array([...])  # 对应的Arrhenius斜率

# 2. 二次多项式拟合： K(phi) = a*phi^2 + b*phi + c
coeffs = np.polyfit(phi, K, deg=2)
a, b, c = coeffs

# 3. 生成拟合曲线
phi_fit = np.linspace(phi.min(), phi.max(), 100)
K_fit   = a*phi_fit**2 + b*phi_fit + c

# 5. 打印拟合系数
print(f"拟合系数: a = {a:.3e}, b = {b:.3e}, c = {c:.3e}")
