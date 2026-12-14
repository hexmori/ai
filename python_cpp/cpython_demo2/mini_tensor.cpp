#include <Python.h>
#include <new>

// =====================================
// 1. 真正的 C++ Tensor 类
// =====================================

class CppTensor {
public:
    int data;

    explicit CppTensor(int value)
        : data(value) {}

    int value() const {
        return data;
    }

    CppTensor to(int factor) const {
        return CppTensor(data * factor);
    }
};

// =====================================
// 2. Python Tensor 对象
// =====================================

typedef struct {
    PyObject_HEAD

    CppTensor* tensor;

} PyTensor;

// =====================================
// 3. Python 对象初始化
// =====================================

static int tensor_init(
    PyTensor* self,
    PyObject* args,
    PyObject* kwargs
) {
    int value;

    if (!PyArg_ParseTuple(args, "i", &value)) {
        return -1;
    }

    CppTensor* tensor = new (std::nothrow) CppTensor(value);

    if (!tensor) {
        PyErr_NoMemory();
        return -1;
    }

    delete self->tensor;
    self->tensor = tensor;

    return 0;
}

// =====================================
// 4. Python 对象销毁
// =====================================

static void tensor_dealloc(PyTensor* self) {
    delete self->tensor;

    Py_TYPE(self)->tp_free(
        reinterpret_cast<PyObject*>(self)
    );
}

// =====================================
// 5. Python value() 方法
// =====================================

static PyObject* tensor_value(
    PyTensor* self,
    PyObject* args
) {
    if (!self->tensor) {
        PyErr_SetString(PyExc_RuntimeError, "Uninitialized Tensor");
        return nullptr;
    }

    int result = self->tensor->value();

    return PyLong_FromLong(result);
}

// =====================================
// 6. Python to() 方法
// =====================================

static PyObject* tensor_to(
    PyTensor* self,
    PyObject* args
) {
    int factor;

    if (!PyArg_ParseTuple(args, "i", &factor)) {
        return nullptr;
    }

    if (!self->tensor) {
        PyErr_SetString(PyExc_RuntimeError, "Uninitialized Tensor");
        return nullptr;
    }

    // 调用真正的 C++ Tensor::to()
    CppTensor result = self->tensor->to(factor);

    // 创建一个新的 Python Tensor 对象
    return PyObject_CallFunction(
        reinterpret_cast<PyObject*>(Py_TYPE(self)),
        "i",
        result.value()
    );
}

// =====================================
// 7. Tensor 方法注册表
// =====================================

static PyMethodDef tensor_methods[] = {
    {
        "value",
        reinterpret_cast<PyCFunction>(tensor_value),
        METH_NOARGS,
        nullptr
    },
    {
        "to",
        reinterpret_cast<PyCFunction>(tensor_to),
        METH_VARARGS,
        nullptr
    },
    {nullptr, nullptr, 0, nullptr}
};

// =====================================
// 8. 定义 Python Tensor 类型
// =====================================

static PyTypeObject TensorType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

// =====================================
// 9. 定义 Python 模块
// =====================================

static PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "mini_tensor",
    nullptr,
    -1,
    nullptr
};

// =====================================
// 10. 初始化模块
// =====================================

PyMODINIT_FUNC PyInit_mini_tensor(void) {

    TensorType.tp_name = "mini_tensor.Tensor";
    TensorType.tp_basicsize = sizeof(PyTensor);
    TensorType.tp_flags = Py_TPFLAGS_DEFAULT |
                          Py_TPFLAGS_BASETYPE;

    TensorType.tp_new = PyType_GenericNew;
    TensorType.tp_init = reinterpret_cast<initproc>(tensor_init);
    TensorType.tp_dealloc = reinterpret_cast<destructor>(tensor_dealloc);
    TensorType.tp_methods = tensor_methods;

    if (PyType_Ready(&TensorType) < 0) {
        return nullptr;
    }

    PyObject* m = PyModule_Create(&module);

    if (!m) {
        return nullptr;
    }

    Py_INCREF(&TensorType);

    if (PyModule_AddObject(
        m,
        "Tensor",
        reinterpret_cast<PyObject*>(&TensorType)
    ) < 0) {
        Py_DECREF(&TensorType);
        Py_DECREF(m);
        return nullptr;
    }

    return m;
}