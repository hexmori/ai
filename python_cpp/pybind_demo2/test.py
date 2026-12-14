"""
g++ -O2 -Wall -shared -std=c++17 -fPIC \
    $(python3 -m pybind11 --includes) \
    pybind_tensor.cpp \
    -o pybind_tensor$(python3-config --extension-suffix)
"""
import pybind_tensor

x = pybind_tensor.Tensor(10)

y = x.to(2)

print("x:", x.value())
print("y:", y.value())

print(type(x))