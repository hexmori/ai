import torch

x = torch.randn(1024, 1024)

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
    ],
    record_shapes=True,
    with_stack=True,
) as prof:

    # 实验 1：dtype 转换
    y = x.to(torch.float16)

    # 实验 2：clone
    z = x.clone()

    # 实验 3：contiguous
    a = x.contiguous()

    # 实验 4：加法
    b = x + x

    # 实验 5：矩阵乘法
    c = torch.matmul(x, x)

print(
    prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=50
    )
)

prof.export_chrome_trace("trace.json")

# print(
#     torch._C._dispatch_dump_table(
#         "aten::add.Tensor"
#     )
# )