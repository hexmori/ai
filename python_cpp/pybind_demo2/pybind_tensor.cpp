#include <pybind11/pybind11.h>

namespace py = pybind11;

// 真正的 C++ Tensor 类
class CppTensor {

private:
    int data;

public:
    explicit CppTensor(int value)
        : data(value) {}

    int value() const {
        return data;
    }

    CppTensor to(int factor) const {
        return CppTensor(data * factor);
    }
};

// Python Binding
PYBIND11_MODULE(pybind_tensor, m) {

    py::class_<CppTensor>(m, "Tensor") //  将 C++ 的 CppTensor 类注册为 Python 的 Tensor 类

        // 绑定构造函数
        .def(py::init<int>()) // .def(py::init<int>())

        // 绑定 value 方法
        .def("value", &CppTensor::value)

        // 绑定 to 方法
        .def("to", &CppTensor::to);
}