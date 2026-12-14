#include <Python.h>
#include <iostream>

// 1. 真正的 C++ 业务函数
int cpp_add(int a, int b) {
    std::cout << "Executing C++ cpp_add()" << std::endl;
    return a + b;
}

// 2. Python Binding 函数
static PyObject* py_add(
    PyObject* self,
    PyObject* args
) {
    int a;
    int b;

    // 将 Python 参数转换成 C++ 参数
    // ii表示两个int类型参数
    if (!PyArg_ParseTuple(args, "ii", &a, &b)) {
        return nullptr;
    }

    // 调用真正的 C++ 函数
    int result = cpp_add(a, b);

    // 将 C++ 返回值转换为 Python 对象
    return PyLong_FromLong(result);
}

// 3. Python 方法注册表
static PyMethodDef methods[] = {
    {
        "add",
        py_add,
        METH_VARARGS,
        "Add two integers"
    },
    {nullptr, nullptr, 0, nullptr}
};

// 4. Python 模块定义
// 此时 Python 建立了方法名称与 C++ 函数指针之间的对应关系：
// 所以python中就有了 c_api_demo.add() 方法
static PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "c_api_demo",
    "CPython C API Demo",
    -1,
    methods
};

// 5. Python 模块初始化入口
PyMODINIT_FUNC PyInit_c_api_demo(void) {
    return PyModule_Create(&module);
}