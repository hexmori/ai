
"""
g++ -std=c++17 -O2 -shared -fPIC \
    $(python3-config --includes) \
    mini_tensor.cpp \
    -o mini_tensor$(python3-config --extension-suffix)
"""

import mini_tensor

x = mini_tensor.Tensor(10)
print("x:", x.value())
y = x.to(2)
print("y:", y.value())
print("x:", x.value())
print("Method:", mini_tensor.Tensor.to)
print("Method type:", type(mini_tensor.Tensor.to))