
import torch
from torch import Tensor

# 1. 定义并注册自定义算子
@torch.library.custom_op(
    "demo2::my_square",
    mutates_args=()
)
def my_square(x: Tensor) -> Tensor:
    print("执行真实计算")
    return x * x

# 2. 注册 FakeTensor 实现
@my_square.register_fake
def my_square_fake(x):
    return torch.empty_like(x)

# 3. 普通调用
x = torch.tensor([1.0, 2.0, 3.0])
y = my_square(x)
print("普通调用:", y)


# 4. 通过 torch.ops 调用
y = torch.ops.demo2.my_square(x)
print("算子调用:", y)


# 5. 使用 Meta Tensor 验证 Fake 实现
meta_x = torch.empty(2, 3, device="meta")
meta_y = my_square(meta_x)

print("输出 shape:", meta_y.shape)
print("输出 device:", meta_y.device)
