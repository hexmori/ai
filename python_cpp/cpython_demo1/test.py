
"""
g++ -std=c++17 -O2 -shared -fPIC \
    $(python3-config --includes) \
    c_api_demo.cpp \
    -o mini_tensor$(python3-config --extension-suffix)
"""

import c_api_demo

print("Module:", c_api_demo.__file__)
print("Function:", c_api_demo.add)
result = c_api_demo.add(10, 20)
print("Result:", result)