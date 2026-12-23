import torch
print(torch.__version__)          # 应含 "cu118" 等字样
print(torch.cuda.is_available())  # 应为 True
print(torch.cuda.get_device_name(0)) # 应显示 RTX 4060

import cupy as cp
print(cp.cuda.runtime.getDeviceCount())  # 应输出 1
x = cp.random.randn(1000, 1000)
print(type(x @ x.T))  # cupy.ndarray