import numpy as np
from scipy.optimize import least_squares

# 用户已输入的 Δlog10(alpha_T) 和对应温度 T_i
T_i = np.array([...])        # 示例温度列表，请替换为真实数据
delta_log_alpha = np.array([...])  # 示例 Δlog10(alpha_T)，请替换

# 参考温度
T0 = 80.0

# 构造 x = T_i - T0, y = delta_log_alpha (已是 log10(alpha_T) 差值)
x = T_i - T0
y = delta_log_alpha

# 定义残差函数
def residuals(params, x, y):
    C1, C2 = params
    # WLF 公式： log10(alpha) = -C1 * x / (C2 + x)
    return -C1 * x / (C2 + x) - y

# 合理的初始猜测，C2 应大于 max(x)
init_params = [10.0, max(abs(x))*2]

# 拟合
res = least_squares(residuals, init_params, args=(x, y))
C1_fit, C2_fit = res.x

print(f"拟合结果: C1 = {C1_fit:.3f}, C2 = {C2_fit:.3f}")
