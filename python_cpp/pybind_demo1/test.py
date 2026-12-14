
"""
g++ -std=c++17 -O2 -shared -fPIC \
    $(python3-config --includes) \
    pybind_demo1.cpp \
    -o mini_tensor$(python3-config --extension-suffix)
"""
import pybind_demo

result = pybind_demo.add(10, 20)

print("Result:", result)