import torch
import torch_npu

#==============Event::record：记录设备事件==============
event = torch.cuda.Event()
# 方式一：记录到当前 Stream
event.record()
# 方式二：记录到指定 Stream
event.record(stream)
# 方式三：通过 Stream 记录
stream.record_event(event)

stream = torch.npu.Stream()
event = torch.npu.Event()
event.record(stream)

#==============Event::synchronize：CPU 等待设备事件完成==============
with torch.npu.stream(stream):
    a = torch.matmul(x, y)
    event.record(stream)
event.synchronize()
print("CPU 继续执行")

#==============Event::wait：设备 Stream 等待另一个 Stream==============
# 方式一
event.wait(stream2)
# 方式二
stream2.wait_event(event)
# 方式三：间接使用 Event
stream2.wait_stream(stream1)

#==============aten::record_stream：管理 Tensor 的内存生命周期==============
tensor.record_stream(stream)

"""
然后删除x的引用，引用计数减一
问题是，CPU 执行 del x 时，Stream2 中的乘法 Kernel 可能还没有完成。
如果缓存内存分配器不知道 Stream2 还在使用 x 的内存，就可能过早复用这块内存。
导致stream2 上的任务结果计算错误
"""
del x

"""
理解 x.record_stream(stream2) 的关键，是区分两个概念：
- Tensor 对象的生命周期：由 Python/C++ 引用计数等机制管理。
- Tensor 底层设备内存的生命周期：由 PyTorch 的设备内存分配器管理。
with torch.npu.stream(stream2):
    y = x * 2
修改为
with torch.npu.stream(stream2):
    y = x * 2    
    x.record_stream(stream2) 
告诉内存分配器， x 的底层内存还被 Stream2 使用，释放 Tensor 时不能忽略 Stream2 中尚未完成的工作。
"""

stream1 = torch.npu.Stream()
stream2 = torch.npu.Stream()

# 在 stream1 中创建 x
with torch.npu.stream(stream1):
    x = torch.ones((2, 3), device="npu")

# 保证 x 初始化完成后，stream2 才能使用
stream2.wait_stream(stream1)

# 在 stream2 中使用 x
with torch.npu.stream(stream2):
    y = x * 2
    x.record_stream(stream2) # 在 stream2上这行代码之前的代码执行完之前，不要提前复用x这块内存。

# 删除 x
del x

# 在 stream1 中创建 z
with torch.npu.stream(stream1):
    z = torch.zeros((2, 3), device="npu")

#==============destroy_event：销毁一个设备 Event 对象，释放该 Event 对应的底层运行时资源==============
# 方式1
stream = torch.npu.Stream()
event = torch.npu.Event()
event.record(stream)
del event
# 方式二： 函数退出，自动触发destroy_event
def run():
    event = torch.npu.Event()
    event.record()
    event.synchronize()
run()
# 方式三：  xxxxxxxxxxxxxxxxxxxxxxxxxxx !!!!!!!!!!!!!!
stream2.wait_stream(stream1)
#相当于
event = torch.npu.Event()
event.record(stream1)
stream2.wait_event(event)
del event