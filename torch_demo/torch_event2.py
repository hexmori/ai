import torch
import time

from torch.profiler import record_function

# True：Ascend NPU
# False：NVIDIA CUDA
USE_NPU = False

if USE_NPU:
    import torch_npu
    backend = torch.npu
    device = "npu:0"
else:
    backend = torch.cuda
    device = "cuda:0"

backend.set_device(0)

stream1 = backend.Stream()
stream2 = backend.Stream()

event1 = backend.Event()
event2 = backend.Event()

# 提前创建 Tensor，避免干扰 Profile
x = torch.randn(
    (2048, 2048),
    device=device
)
w = torch.randn(
    (2048, 2048),
    device=device
)
# 确保初始化完成
backend.synchronize()

def run_test():

    # ===================================
    # 实验一：Event::record
    # ===================================
    with backend.stream(stream1):
        with record_function("case1_matmul"):
            a = torch.matmul(x, w)
        with record_function("case1_event_record"):
            event1.record(stream1)

    # ===================================
    # 实验二：Event::wait
    # ===================================
    with backend.stream(stream2):
        with record_function("case2_event_wait"):
            event1.wait(stream2)
        with record_function("case2_relu"):
            b = torch.relu(a)
        # ===================================
        # 实验三：aten::record_stream
        # ===================================
        with record_function("case3_record_stream"):
            a.record_stream(stream2)
        event2.record(stream2)

    # ===================================
    # 实验四：Event::synchronize
    # ===================================
    with record_function("case4_event_synchronize"):
        start = time.perf_counter()
        event2.synchronize()
        end = time.perf_counter()
    print(
        "CPU synchronize elapsed:",
        (end - start) * 1_000_000,
        "us"
    )
    return b


# 预热
for _ in range(3):
    run_test()

backend.synchronize()

# 开启 Profile
if USE_NPU:
    with torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        on_trace_ready=(
            torch_npu.profiler.tensorboard_trace_handler(
                "./event_profile"
            )
        )
    ) as prof:
        for _ in range(3):
            result = run_test()
else:
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA
        ],
        record_shapes=True,
        profile_memory=True,
        with_stack=True
    ) as prof:
        for _ in range(3):
            result = run_test()

    prof.export_chrome_trace(
        "event_profile.json"
    )

print("Profile finished")