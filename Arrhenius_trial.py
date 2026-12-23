import numpy as np
from scipy.optimize import least_squares

# 用户数据：温度列表 T_i (℃) 和对应的 Δlog10(alpha_T) 数据
T_i = np.array([...])  # 替换为你的数据，最后一项可包含 Δlogα=0
delta_log_alpha = np.array([...])  # 替换为你的 Δlog10(alpha_T)

# 参考温度
T0 = 120.0  # ℃

# 转换到开尔文，并计算 x = (1/T - 1/T0)
T_K = T_i + 273.15
T0_K = T0 + 273.15
x = 1.0/T_K - 1.0/T0_K
y = delta_log_alpha  # 已经是 log10(alpha_T) 差值

# 定义残差函数： y_pred = K * x
def residuals(params, x, y):
    K = params[0]
    return K * x - y

# 初始猜测
init = [1.0]

# 拟合
res = least_squares(residuals, init, args=(x, y))
K_fit = res.x[0]

# 计算活化能 E_a (J/mol)，气体常数 R=8.314 J/mol·K
R = 8.314
E_a = K_fit * 2.303 * R  # 2.303: ln->log10

# 输出结果
print(f"Arrhenius 拟合斜率 K = {K_fit:.3f}")
print(f"对应活化能 E_a = {E_a:.1f} J/mol")
