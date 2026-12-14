
import torch
from torch.library import Library

# 1. 创建命名空间
lib = Library("demo", "DEF")
# 2. 定义算子 Schema
lib.define("my_add(Tensor x, Tensor y) -> Tensor")
# 3. 编写 CPU 实现
def my_add_cpu(x, y):
    print("执行 my_add CPU 实现")
    return x + y
# 4. 注册 CPU 实现
lib.impl("my_add", my_add_cpu, "CPU")
# 5. 创建输入数据
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])
print("res", a+b)
# 6. 通过 PyTorch 算子接口调用
c = torch.ops.demo.my_add(a, b)
print("计算结果:", c)

#=====================================================
from torch.profiler import profile, ProfilerActivity
with profile(
    activities=[ProfilerActivity.CPU],
    record_shapes=True,
    with_stack=True
) as prof:
    c = torch.ops.demo.my_add(a, b)
print(
    prof.key_averages().table(
        sort_by="cpu_time_total"
    )
)
prof.export_chrome_trace("demo_trace.json")
#=====================================================
# 查看注册的算子名称
ops = torch._C._dispatch_get_all_op_names()
print("算子是否注册:", "demo::my_add" in ops)
# 查看算子 Schema
print(torch.ops.demo.my_add.default._schema)
# 查看 Dispatcher 注册信息
print(torch._C._dispatch_dump("demo::my_add"))
# 查看 DispatchTable
print(torch._C._dispatch_dump_table("demo::my_add"))



