import torch
from torch.profiler import record_function

"""
出现 aten::index 的几种情况 
使用 Python List 进行索引 y = x[[1, 0, 2]] 
使用张量进行索引 indices = torch.tensor([2, 0]) y = x[indices]
使用bool进行索引 y = x[x > 6]
多维整数索引 
rows = torch.tensor([0, 2])
cols = torch.tensor([1, 3])
y = x[rows, cols]
切片和索引混用 y = x[:, [0, 2]]

对比项	aten::select	aten::slice	aten::index
示例	   x[1]	               x[0:2]	x[[2,0]]
索引类型	单个整数	         范围切片	整数数组、布尔 Mask


PyTorch API	   主要 ATen 算子
x[[1, 0, 2]]	aten::index
x[torch.tensor([1, 0, 2])]	aten::index
x[x > 6]	aten::gt、aten::index
x[:, [0, 2]]	aten::slice、aten::index
x[[0, 2], [1, 3]]	aten::index
x[mask]	aten::index
x[..., indices]	aten::index
torch.ops.aten.index.Tensor(x, [indices])	aten::index
x[0]	aten::select
x[0:2]	aten::slice
torch.index_select(x, 0, indices)	aten::index_select
torch.gather(x, 0, indices)	aten::gather
torch.masked_select(x, mask)	aten::masked_select
x[indices] = value	aten::index_put_
"""
# x = torch.randn(1024, 1024)
x = torch.tensor([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12]
])
with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
        ],
        record_shapes=True,
        with_stack=True,
) as prof:
    # # 实验 1：dtype 转换
    # y = x.to(torch.float16)
    #
    # # 实验 2：clone
    # z = x.clone()
    #
    # # 实验 3：contiguous
    # a = x.contiguous()
    #
    # # 实验 4：加法
    # b = x + x
    #
    # # 实验 5：矩阵乘法
    # c = torch.matmul(x, x)

    with record_function("case1_test"):
        # print(x[0])  # 第一行 aten:select
        # print(x[0:2])  # 前两行 aten::slice
        # print(x[0, :])  # aten:select
        # print(x[0, 0:2])  # aten:select + aten:slice
        """
        使用 Python List 作为索引,先将 Python List 转换成 Tensor，
        因此出现了 aten::empty、aten::to、aten::lift_fresh
        torch.empty() 的作用是创建一个指定 shape、dtype、device 的 Tensor
        aten::to 主要对应 Tensor 的 .to() 方法。
        x.to(dtype=torch.float32) x.to(device="cpu") x.to(device="cuda") x.to(device="npu")
        PyTorch Tensor 构造过程中，C++ 代码会先创建 Tensor，并写入 Python List 中的数据，
        然后调用 .to()，确保最终的 Tensor 满足目标 dtype 和 device 等要求
        """
        print(x[[1, 0, 2]]) # aten:empty aten:to aten:lift_fresh aten::index
        # rows = torch.tensor([0, 2])
        # cols = torch.tensor([1, 3])
        # y = x[rows, cols] # 第 (0,1) (2,3)个元素
        # print(y)
        """
        x > 6 本身就是一个 Tensor 运算，其返回值已经是 Tensor，
        因此不需要再执行 Python List 到 Tensor 的转换过程
        """
        y = x[x > 6]  # aten::gt aten::index
        # print(y)

        # 2*4 大小的 数值全是3.6的张量
        x = torch.full((2,4), 3.6)
        with record_function("case2_test"):
            print(x[0])
            # 参考已有 Tensor 的属性创建全零 Tensor ,默认继承原始 Tensor 的 dtype 和 device
            print(x.new_zeros((5,7)))
# print(
#     prof.key_averages().table(
#         sort_by="self_cpu_time_total",
#         row_limit=50
#     )
# )

prof.export_chrome_trace("trace.json")

# print(
#     torch._C._dispatch_dump_table(
#         "aten::add.Tensor"
#     )
# )
