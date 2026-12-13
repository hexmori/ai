#include <Python.h>

// 真正的 C++ 业务函数
int cpp_add(int a, int b) {
    return a + b;
}

// Python 和 C++ 之间的桥梁
static PyObject* py_add(
    PyObject* self,
    PyObject* args
) {
    int a;
    int b;

    // 将 Python 参数转换为 C++ int
    if (!PyArg_ParseTuple(args, "ii", &a, &b)) {
        return nullptr;
    }

    // 调用真正的 C++ 函数
    int result = cpp_add(a, b);

    // 将 C++ int 转换为 Python 对象
    return PyLong_FromLong(result);
}

// Python 方法注册表
static PyMethodDef methods[] = {
    {
        "add",
        py_add,
        METH_VARARGS,
        "Add two integers"
    },
    {nullptr, nullptr, 0, nullptr}
};

// 定义 Python 模块
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "mytorch",
    nullptr,
    -1,
    methods
};

// Python 模块初始化入口
PyMODINIT_FUNC PyInit_mytorch(void) {
    return PyModule_Create(&module);
}