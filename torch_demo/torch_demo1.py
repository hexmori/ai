import torch
import inspect

def greet(name: str, age: int = 18, *args, **kwargs) -> str:
    """打招呼"""
    return f"Hello {name}"

tensor = torch.tensor([1.0], dtype=torch.float)
print(f"tensor {tensor}")
lists: list[int] = [1, 4, 1, 2]
torch.tensor(lists, dtype=torch.int64)

print(hasattr(torch, "to"))
print(hasattr(torch.Tensor, "to"))
# 这一行输出 <class 'method_descriptor'>
# 它说明 Tensor.to() 并不是一个普通的 Python 函数，而是由底层扩展类型暴露给 Python 的方法。
print(type(torch.Tensor.to))

sig = inspect.signature(greet)
print(sig)

# 是否函数、是否协程、是否生成器
print(inspect.isfunction(greet))    # True
print(inspect.iscoroutinefunction(greet))  # False
print(inspect.isgeneratorfunction(greet))  # False
# 获取源码
print(inspect.getsource(greet))
print(inspect.signature(torch.Tensor.to))