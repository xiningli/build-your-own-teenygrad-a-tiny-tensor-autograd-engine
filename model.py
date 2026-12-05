"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    res = 1
    for item in shape:
        res = res * item
    return res

# Step 2 - argsort
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    return sorted(list(range(len(values))), key=lambda i: values[i])

# Step 3 - make_op_enums
from enum import Enum, auto

class UnaryOps(Enum):
    NEG = auto()
    RELU = auto()
    LOG = auto()
    EXP = auto()
    SQRT = auto()
    SIGMOID = auto()

class BinaryOps(Enum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    CMPLT = auto()
    MAX = auto()

class ReduceOps(Enum):
    SUM = auto()
    MAX = auto()

class MovementOps(Enum):
    RESHAPE = auto()
    EXPAND = auto()
    PERMUTE = auto()

def make_op_enums():
    return UnaryOps, BinaryOps, ReduceOps, MovementOps

# Step 4 - LazyBuffer
class LazyBuffer:
    def __init__(self, np_array):
        self._np = np.asarray(np_array)
        self.shape = self._np.shape
        self.dtype = self._np.dtype

# Step 5 - lazybuffer_const
def const(value, shape):
    return LazyBuffer(np.full(shape, value, dtype=np.float32))

LazyBuffer.const = staticmethod(const)

# Step 6 - rand
def rand(shape, seed=None):
    rng = np.random.default_rng(seed)
    data = rng.random(size=shape, dtype=np.float32)
    return LazyBuffer(data)

LazyBuffer.const = staticmethod(const)

# Step 7 - lazybuffer_unary_e
import numpy as np


def e(self, op):
  # 获取底层数组（请根据你前面 step 4 中 LazyBuffer 实际存储数组的属性名调整，常见为 self.np 或 self._np）
  x = self._np

  if op == UnaryOps.NEG:
    res = -x
  elif op == UnaryOps.RELU:
    res = np.maximum(x, 0)
  elif op == UnaryOps.LOG:
    res = np.log(x)
  elif op == UnaryOps.EXP:
    res = np.exp(x)
  elif op == UnaryOps.SQRT:
    res = np.sqrt(x)
  elif op == UnaryOps.SIGMOID:
    res = 1.0 / (1.0 + np.exp(-x))
  else:
    raise NotImplementedError(f"Unsupported unary op: {op}")

  # 保持 dtype（如 float32）一致并包装为全新的 LazyBuffer，不修改原 buffer
  return LazyBuffer(res)


LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    x, y = self._np, other._np
    if op == BinaryOps.ADD:
        res = x + y
    elif op == BinaryOps.SUB:
        res = x - y
    elif op == BinaryOps.MUL:
        res = x * y
    elif op == BinaryOps.DIV:
        res = x / y
    elif op == BinaryOps.CMPLT:
        res = (x < y).astype(x.dtype)
    elif op == BinaryOps.MAX:
        res = np.maximum(x, y)
    else:
        raise NotImplementedError(f"Unsupported binary op: {op}")

    return LazyBuffer(res.astype(x.dtype, copy=False))

# Step 9 - lazybuffer_r
def r(self, op, axis):
    x = self._np
    if op == ReduceOps.SUM:
        res = x.sum(axis=axis, keepdims=True)
    elif op == ReduceOps.MAX:
        res = x.max(axis=axis, keepdims=True)
    else:
        raise NotImplementedError(f"Unsupported reduce op: {op}")
    return LazyBuffer(res)

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    return LazyBuffer(self._np.reshape(new_shape))

# Step 11 - lazybuffer_expand
def expand(self, new_shape):
    return LazyBuffer(np.broadcast_to(self._np, new_shape))

# Step 12 - lazybuffer_permute
def permute(self, order):
    return LazyBuffer(np.transpose(self._np, order))

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        self.needs_input_grad = [t.requires_grad for t in tensors]
        flags = self.needs_input_grad
        if any(f is True for f in flags):
            self.requires_grad = True
        elif any(f is None for f in flags):
            self.requires_grad = None
        else:
            self.requires_grad = False

        if self.requires_grad:
            self.parents = tensors

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} does not implement forward"
        )

    def backward(self, *args, **kwargs):
        raise NotImplementedError(
            f"{type(self).__name__} does not implement backward"
        )

    Function.forward = forward
    Function.backward = backward

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    # TODO: build the Function, run forward on the input buffers, wrap in a
    # Tensor, and link out._ctx when a gradient is needed.
    ctx = cls(*tensors)
    out_buf = ctx.forward(*[t.lazydata for t in tensors], **kwargs)
    out = Tensor(out_buf, requires_grad=ctx.requires_grad)
    if any(getattr(t, "requires_grad", False) for t in tensors):
        out._ctx = ctx
    return out


# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
class Neg(Function):
    def forward(self, x):
        return LazyBuffer(-x._np)

    def backward(self, grad_output):
        return LazyBuffer(-grad_output._np)

# Step 17 - Relu (not yet solved)
# TODO: implement

# Step 18 - Log (not yet solved)
# TODO: implement

# Step 19 - Exp (not yet solved)
# TODO: implement

# Step 20 - Sqrt (not yet solved)
# TODO: implement

# Step 21 - Sigmoid (not yet solved)
# TODO: implement

# Step 22 - Add (not yet solved)
# TODO: implement

# Step 23 - Sub (not yet solved)
# TODO: implement

# Step 24 - Mul (not yet solved)
# TODO: implement

# Step 25 - Div (not yet solved)
# TODO: implement

# Step 26 - sum_function_forward (not yet solved)
# TODO: implement

# Step 27 - sum_function_backward (not yet solved)
# TODO: implement

# Step 28 - max_function_forward (not yet solved)
# TODO: implement

# Step 29 - max_function_backward (not yet solved)
# TODO: implement

# Step 30 - Reshape (not yet solved)
# TODO: implement

# Step 31 - expand_function_forward (not yet solved)
# TODO: implement

# Step 32 - expand_function_backward (not yet solved)
# TODO: implement

# Step 33 - permute_function_forward_backward (not yet solved)
# TODO: implement

# Step 34 - Tensor (not yet solved)
# TODO: implement

# Step 35 - tensor_from_data (not yet solved)
# TODO: implement

# Step 36 - tensor_creation_helpers (not yet solved)
# TODO: implement

# Step 37 - tensor_randn (not yet solved)
# TODO: implement

# Step 38 - build_topological_order (not yet solved)
# TODO: implement

# Step 39 - tensor_backward (not yet solved)
# TODO: implement

# Step 40 - bind_unary_tensor_methods (not yet solved)
# TODO: implement

# Step 41 - broadcasted (not yet solved)
# TODO: implement

# Step 42 - bind_binary_tensor_methods (not yet solved)
# TODO: implement

# Step 43 - bind_movement_tensor_methods (not yet solved)
# TODO: implement

# Step 44 - bind_reduce_tensor_methods (not yet solved)
# TODO: implement

# Step 45 - tensor_mean (not yet solved)
# TODO: implement

# Step 46 - tensor_transpose (not yet solved)
# TODO: implement

# Step 47 - tensor_matmul_2d (not yet solved)
# TODO: implement

# Step 48 - tensor_softmax (not yet solved)
# TODO: implement

# Step 49 - tensor_log_softmax (not yet solved)
# TODO: implement

# Step 50 - sparse_categorical_cross_entropy (not yet solved)
# TODO: implement

# Step 51 - Linear (not yet solved)
# TODO: implement

# Step 52 - MLP (not yet solved)
# TODO: implement

# Step 53 - sgd_step (not yet solved)
# TODO: implement

# Step 54 - zero_grad (not yet solved)
# TODO: implement

# Step 55 - make_toy_digit_dataset (not yet solved)
# TODO: implement

# Step 56 - accuracy (not yet solved)
# TODO: implement

# Step 57 - train_mlp (not yet solved)
# TODO: implement

# Step 58 - evaluate_mlp (not yet solved)
# TODO: implement

