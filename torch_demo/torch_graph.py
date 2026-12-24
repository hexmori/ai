
import torch
import torch_npu

# 1. 准备一个静态输入张量（它的内存地址会被“固定”进图里）
a = torch.full((1000,), 1, device="npu")

# 2. 创建 NPUGraph 对象
g = torch_npu.npu.NPUGraph()

# 3. 捕获阶段：with 块内的 NPU 操作被“录制”，而不是立即执行
with torch_npu.npu.graph(g):
    b = a
    for _ in range(10):
        b = b + 1   # 这 10 次加法被记录成图结构，并未真正计算

# 4. 重放阶段：真正执行捕获的 10 次加法
g.replay()
torch_npu.npu.synchronize()
print(f"第一次 replay 后 b.sum() = {b.sum().item()}")  # 1000 * 11 = 11000

# 5. 用 copy_ 更新输入数据（必须写回原地址！）
a.copy_(torch.full((1000,), 10, device="npu"))

# 6. 再次重放：用新数据执行同一张图
g.replay()
torch_npu.npu.synchronize()
print(f"第二次 replay 后 b.sum() = {b.sum().item()}")  # 1000 * 20 = 20000