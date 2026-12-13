import mytorch
import time

# 一个模块级内置属性，由 Python 在导入模块时自动设置，表示当前模块对应的源文件路径
print(mytorch.__file__)
print(mytorch.add)
print(mytorch.add(10, 20))
print("===================================")

class Dog:
    def __init__(self, name):
        self.name = name
        self.age = 0

    def show(self):
        print(self.name)
        print(self.age)

# 类的 __dict__ 只包含类体里直接定义的东西
# name age是实例里面的属性 不会出现在Dog.__dict__的结果中
print(Dog.__dict__)
print("show" in  Dog.__dict__)

import torch
print(torch.__file__)
print(torch._C.__file__) # 结果为一个so文件，表明这个模块是C++编写的


"""
打印 torch.Tensor 的方法解析顺序（MRO），即属性查找时依次经过的类。
(<class 'torch.Tensor'>, <class 'torch._C.TensorBase'>, <class 'object'>)
这说明查找 tensor.to 时，先在 torch.Tensor 里找，找不到再去 torch._C.TensorBase 找。
"""
print(torch.Tensor.__mro__)
"""
__objclass__ 是方法所属的类。对于一个从类上取到的函数/方法，__objclass__ 告诉你"这个方法是在哪个类里定义的"。
输出是：<class 'torch._C.TensorBase'>
这直接证明了：torch.Tensor.to 虽然能通过 torch.Tensor 访问到，
但它真正定义在 torch._C.TensorBase，是继承来的，不是 torch.Tensor 自己的。
"""
print(torch.Tensor.to.__objclass__)
"""
__dict__ 是类自身直接定义的属性字典，不含继承来的成员。
to 不在其中，输出 False。意思是：torch.Tensor 类自己没有直接定义 to 方法，它是从父类继承的。

"""
print("to" in torch.Tensor.__dict__)  # false
"""
torch._C.TensorBase 是 C++ 层暴露的基类，
to 就定义在它身上（C++ 的 TensorBase 通过绑定暴露为 Python 方法）。
"""
print("to" in torch._C.TensorBase.__dict__) # true