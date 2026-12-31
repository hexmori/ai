import torch

print("=====================一维和二维区别=====================")
"""
PyTorch（和 NumPy）中，张量的“维数”由嵌套层数决定，而不是由“向量应不应该写成行/列”决定。
"""
x = torch.tensor(5)  # 0 层括号 → 0 维（标量），shape: ()
x = torch.tensor([5])  # 1 层括号 → 1 维，shape: (1,)
x = torch.tensor([1, 2])  # 1 层括号 → 1 维，shape: (2,)
x = torch.tensor([[1, 2]])  # 2 层括号 → 2 维，shape: (1, 2)
x = torch.tensor([[1], [2]])  # 2 层括号 → 2 维，shape: (2, 1)
x = torch.tensor([[[1, 2]]])  # 3 层括号 → 3 维，shape: (1, 1, 2)

a = torch.randn(3, 4)
print(a.shape)
print(a)
print("==================")
b = torch.randn(4, 10)
print(b.shape)
print(b)
print("==================")
print(a.shape[0])
print(a.shape[1])
print(b.shape[0])
print(b.shape[1])
print(a.t().shape)

x = torch.tensor([1 + 2j, 3 + 4j])
"""
PyTorch 默认采用 Lazy Conjugation（延迟共轭）机制。
对于普通复数 Tensor，torch.conj() 不会立即修改底层 Storage 中的数据，
而是创建一个 Tensor View，并翻转共轭标记。
这个标记可以通过 is_conj() 获取。
"""
y = torch.conj(x)  # 对复数做共轭计算

print(x)
print(y)

print(x.is_conj())  # False
print(y.is_conj())  # True

print(x.data_ptr())
print(y.data_ptr())

print("====================")
z = torch.resolve_conj(y)

print(z)
print(z.is_conj())
print(z.data_ptr())

print("=====================select:张量增加一维=====================")
"""
沿着 Tensor 的指定维度，选取指定下标的数据，并移除该维度，返回一个新的 Tensor View（视图）
torch.select(input, dim, index)
dim	在哪个维度上进行选择  0 行 1 列
index	选择该维度上的哪个下标
"""
x = torch.tensor([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12]
])
# 第一行
y = torch.select(x, dim=0, index=1)
print(y)
print(y.shape)
# 第二列
y = torch.select(x, dim=1, index=2)
print(y)
print(y.shape)

# 第0行
print(x[0])
print(x[0, :])
# 第0行，截取对应的列
print(x[0, 0:1])
print(x[0, 0:2])
print(x[0, 0:3])
# 第0列
print(x[:, 0])

print("=====================unsqueeze:张量增加一维=====================")
x = torch.tensor([1, 2, 3])  # 形状: (3,)
print(x.shape)
print(x)
# 在第 0 维插入
y = x.unsqueeze(0)  # 形状: (1, 3)
# 相当于把 1D 变成 2D 的行向量（1行3列）
print("y:")
print(y.shape)
print(y)
# 在第 1 维插入
z = x.unsqueeze(1)  # 形状: (3, 1)
# 相当于把 1D 变成 2D 的列向量（3行1列）
print("z:")
print(z.shape)
print(z)

# 使用负数索引
w = x.unsqueeze(-1)  # 等价于 unsqueeze(1)，形状: (3, 1)
print("w:")
print(z.shape)
print(z)
# 对 2D 张量操作
a = torch.randn(2, 3)  # 形状: (2, 3)
b = a.unsqueeze(0)  # 形状: (1, 2, 3)
c = a.unsqueeze(1)  # 形状: (2, 1, 3)
d = a.unsqueeze(2)  # 形状: (2, 3, 1)

tensor_a = torch.tensor([3, 10])  # 2
tensor_b = torch.tensor([1, 2, 3, 4])  # 4
#              1 * 2                  4 * 1
#              3,10                   1,1
#              3,10                   2,2
#              3,10                   3,3
#              3,10                   4,4
less_tensor = tensor_a.unsqueeze(0) < tensor_b.unsqueeze(1)
print("less_tensor")
print(less_tensor)

sum_tensor = tensor_a.unsqueeze(0) + tensor_b.unsqueeze(1)
print("sum_tensor")
print(sum_tensor)

where_tensor = torch.where(less_tensor, sum_tensor, -1)
print("where_tensor")
print(where_tensor)

# window_sum = window_col.unsq

print("=====================arang:创建等差的张量=====================")
# 单参数：默认 start=0, step=1
x = torch.arange(int(5), device="cpu", dtype=torch.int64)
print("x")
print(x)
print(x.shape)
# 双参数：指定 start 和 end
y = torch.arange(2, 7)  # tensor([2, 3, 4, 5, 6])
# 三参数：指定步长
z = torch.arange(1, 10, 2)  # tensor([1, 3, 5, 7, 9])
# 浮点数步长
w = torch.arange(0.0, 1.0, 0.2)  # tensor([0.0000, 0.2000, 0.4000, 0.6000, 0.8000])
# 负数步长
n = torch.arange(5, 0, -1)  # tensor([5, 4, 3, 2, 1])

print("=====================full:全部元素相同的张量=====================")
bs = 2
query_token_num = 5
buf = torch.full(
    (bs, query_token_num),
    int(101),
    dtype=torch.long,
    device="cpu",
)
print(buf[:bs])

print("=====================numel:number of elements: 获取张量元素个数 =====================")
x = torch.Tensor([[1, 2, 3], [4, 5, 6]])
print(f"c {x.numel()}")

print("=====================view改变张量形状=====================")
# view 和 reshape 都能改变张量形状，核心区别在于：view 强制要求内存兼容、绝不复制数据；
# reshape 更宽松，能 view 就 view，不能就自动复制一份再变形
x = torch.arange(6)  # tensor([0, 1, 2, 3, 4, 5])

print(x.view(2, 3))  # ✅ (2, 3)
print(x.view(3, 2))  # ✅ (3, 2)
print(x.view(6))  # ✅ (6,)
print(x.view(-1, 3))  # ✅ (2, 3)，-1 自动推断为 2
print(x.view(2, -1))  # ✅ (2, 3)
print(x.view(2, 3, 1))  # ✅ (2, 3, 1)
print(x.view(-1))  # ✅ (6)

print("=====================expand 改变张量形状=====================")
"""
将张量沿大小为 1 的维度扩展到更大尺寸
tensor.expand(*sizes)
传入目标形状（可多个整数，或一个元组/列表）
只能扩展大小为 1 的维度
"""
x = torch.tensor([1, 2, 3])  # 形状 (3,)
y = x.expand(4, 3)
print(y.shape)
print(y)

x = torch.randn(2, 1, 4)
print(x)
y = x.expand(2, 5, 4)  # (2, 5, 4)，第 1 维从 1 扩到 5
print(y)

print("=====================repeat_interleave 重复指定元素=====================")
x = torch.tensor([1, 2, 3])
y = x.repeat_interleave(3)  # 每个元素重复三次
print(y)

print("=====================cat 张量拼接=====================")
a = torch.tensor([[1, 2], [3, 4]])  # (2, 2)
b = torch.tensor([[5, 6]])  # (1, 2)

print(a.view(-1))
print(b.view(-1))
# 沿 dim=0 拼接（竖直堆叠，增加行数）
torch.cat([a, b], dim=0)
# tensor([[1, 2],
#         [3, 4],
#         [5, 6]])       形状: (3, 2)

# 沿 dim=1 拼接（水平拼接，增加列数）
c = torch.tensor([[7], [8]])  # (2, 1)
torch.cat([a, c], dim=1)
# tensor([[1, 2, 7],
#         [3, 4, 8]])    形状: (2, 3)

# 多维张量：沿最后一维拼接
x = torch.randn(2, 3, 4)
y = torch.randn(2, 3, 5)
torch.cat([x, y], dim=-1).shape  # torch.Size([2, 3, 9])

# 拼接三个及以上张量
torch.cat([a, b, b], dim=0).shape  # torch.Size([4, 2])

t1 = torch.tensor([1, 2, 3])
t2 = torch.tensor([4, 5, 6])
print(t1.cpu().tolist())
print(t2.cpu().tolist())
# list1 = [1,2,3]
# list2 = [4,5,6]
for a, b in zip(t1.cpu().tolist(), t2.cpu().tolist()):
    print(str(a) + ": " + str(b))

x = torch.tensor([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12]
])
print(x[:, 0])

print("=====================stride: 查询张量在内存中如何布局=====================")
"""
这些“张量工厂”函数在 C++ 层面的共同流程是：
计算元素总数 = shape 各维乘积（sym_numel()）。
分配一块 Storage：按 元素总数 × dtype 字节数 申请一块连续内存。
按行优先顺序填充数据（或留给后续填充）。
设置元数据：shape 为目标形状，stride 为行优先标准步长（如 (4, 1)），storage_offset = 0。
"""
# is_contiguous  按照先行后列的书序，读取数据，在内存中是否连续
x = torch.arange(6).view(2, 3)
# x 的存储: [0, 1, 2, 3, 4, 5]（一维连续）
print(x.shape)  # torch.Size([2, 3])
print(x.is_contiguous())
"""
  结果为 (3, 1) 
- 行索引增加 1，需要跨过 3 个元素。
- 列索引增加 1，需要跨过 1 个元素。
"""
print(x.stride())  # 结果为 (3, 1)

x = torch.arange(6).reshape([3, 2])
print(x)
print(x.shape)
print(x.is_contiguous())
print(x.stride())

y = x.t()
print(y)
print(y.shape)
print(y.is_contiguous())
print(y.stride())

z = torch.arange(10)[::2]  # 步长切片
print(z)
print(z.is_contiguous())  # False
print(z.stride())  # (2,)
"""
.contiguous() 的作用是：如果张量的内存布局不是连续的，就分配一块新的连续内存，
把数据按逻辑顺序复制过去；如果已经是连续的，则什么都不做、直接返回自身。
"""
print(z.contiguous())

print("=====================维度不同的张量进行相加/相减=====================")
x = torch.tensor([1, 2, 3, 4, 5])  # shape (2,)
y = torch.tensor(10)  #
print(x + y)

print("=====================概率相关张量=====================")
x = torch.randn(10)  # 10个元素的标准正太分布 均值为0 标准差为1
print(x)
# 任意均值和标准差的正太分布 torch.normal(mean, std, size=...)
x = torch.normal(0, 1, size=(2, 3))
print(x)
x = torch.normal(torch.tensor([1.0, 2.0, 3.0]), 0.5)
print(x)

print("=====================特殊取下标逻辑=====================")
bs = 2
req_pool_indices = [0, 1]
print(req_pool_indices[:bs])
req_to_token = torch.Tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
print(req_to_token[req_pool_indices[:bs], 0:5:2])  # 0:5:2代表 从0到5步长为2，取出这些列
req_to_token[:bs, 2:].fill_(0)
print(req_to_token)

print("=====================where=====================")
"""
最常见的调用方式是 torch.where(condition, input, other)。
它的逻辑定义非常直接：
当 condition 对应位置为 True（非零）时，输出该位置的 input 值。
当 condition 对应位置为 False（零）时，输出该位置的 other 值。
"""
req_to_token = torch.Tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
data1 = torch.full([2, 6], 1)
data2 = torch.zeros(2, 6)
condition = req_to_token > 5
print(condition)
print(torch.where(condition, data1, data2))

req_to_token = torch.Tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]])
page_size = 3
max_len = 18
