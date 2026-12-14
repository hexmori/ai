#include <pybind11/pybind11.h>
#include <iostream>

namespace py = pybind11;

// 真正的 C++ 业务函数
int cpp_add(int a, int b) {
    std::cout << "Executing C++ cpp_add()" << std::endl;

    return a + b;
}

// Python 模块定义
PYBIND11_MODULE(pybind_demo, m) {

    m.doc() = "pybind11 demo";

    // python函数和c++函数的绑定
    m.def(
        "add",
        &cpp_add,
        "Add two integers"
    );
}