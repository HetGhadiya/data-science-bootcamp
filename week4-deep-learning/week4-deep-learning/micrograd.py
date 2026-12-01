"""
micrograd.py - a tiny scalar autograd engine + MLP, in pure Python.
Inspired by Karpathy's micrograd. Run `python micrograd.py` for a self-test:
  1) numerical gradient check  2) training a small MLP on a toy 2-class dataset.
"""
import math, random


class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    # ---- basic ops: each defines its LOCAL derivative (chain rule piece) ----
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad          # d(a+b)/da = 1
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad   # d(ab)/da = b
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float)), "only int/float powers"
        out = Value(self.data ** k, (self,), f"**{k}")
        def _backward():
            self.grad += k * (self.data ** (k - 1)) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")
        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")
        def _backward():
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")
        def _backward():
            self.grad += s * (1 - s) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")
        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")
        def _backward():
            self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    # ---- backward: topological order, then apply chain rule in reverse ----
    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for c in v._prev:
                    build(c)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()

    # ---- sugar ----
    def __neg__(self): return self * -1
    def __radd__(self, o): return self + o
    def __sub__(self, o): return self + (-o)
    def __rsub__(self, o): return (-self) + o
    def __rmul__(self, o): return self * o
    def __truediv__(self, o): return self * (o ** -1 if not isinstance(o, Value) else o ** -1)
    def __rtruediv__(self, o): return o * (self ** -1)
    def __repr__(self): return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


# ----------------------------- neural net -----------------------------
class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0
    def parameters(self):
        return []


class Neuron(Module):
    def __init__(self, nin, act="relu"):
        self.w = [Value(random.uniform(-1, 1) * (2 / nin) ** 0.5) for _ in range(nin)]
        self.b = Value(0.0)
        self.act = act
    def __call__(self, x):
        s = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return s.relu() if self.act == "relu" else s.tanh() if self.act == "tanh" else s
    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, nin, nout, **kw):
        self.neurons = [Neuron(nin, **kw) for _ in range(nout)]
    def __call__(self, x):
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out
    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i + 1], act="relu" if i < len(nouts) - 1 else "linear")
                       for i in range(len(nouts))]
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    def parameters(self):
        return [p for l in self.layers for p in l.parameters()]


# ------------------------------ self-test ------------------------------
def grad_check():
    """Compare autograd gradients to numerical (finite-difference) gradients."""
    def f(a, b):
        return ((a * b + b ** 3).tanh() + (a - b).relu() * 2).sigmoid()
    a, b = Value(0.7), Value(-0.4)
    f(a, b).backward()
    eps = 1e-6
    na = (f(Value(0.7 + eps), Value(-0.4)).data - f(Value(0.7 - eps), Value(-0.4)).data) / (2 * eps)
    nb = (f(Value(0.7), Value(-0.4 + eps)).data - f(Value(0.7), Value(-0.4 - eps)).data) / (2 * eps)
    print(f"grad check  da: autograd={a.grad:.6f} numeric={na:.6f}")
    print(f"grad check  db: autograd={b.grad:.6f} numeric={nb:.6f}")
    assert abs(a.grad - na) < 1e-5 and abs(b.grad - nb) < 1e-5


def make_toy(n=100, seed=0):
    """Two interleaving half-circles (labels -1 / +1)."""
    rnd = random.Random(seed)
    X, y = [], []
    for i in range(n):
        t = math.pi * rnd.random()
        if i % 2 == 0:
            X.append([math.cos(t) + rnd.gauss(0, 0.1), math.sin(t) + rnd.gauss(0, 0.1)]); y.append(1)
        else:
            X.append([1 - math.cos(t) + rnd.gauss(0, 0.1), 0.5 - math.sin(t) + rnd.gauss(0, 0.1)]); y.append(-1)
    return X, y


def train_toy(steps=100):
    random.seed(1)
    X, y = make_toy()
    model = MLP(2, [16, 16, 1])
    print(f"params: {len(model.parameters())}")
    for k in range(steps):
        scores = [model(x) for x in X]
        # SVM max-margin hinge loss + L2 regularisation
        data_loss = sum((1 + -yi * s).relu() for yi, s in zip(y, scores)) * (1.0 / len(X))
        reg = 1e-4 * sum((p * p for p in model.parameters()), Value(0))
        loss = data_loss + reg
        acc = sum((yi > 0) == (s.data > 0) for yi, s in zip(y, scores)) / len(y)
        model.zero_grad()
        loss.backward()
        lr = 1.0 - 0.9 * k / steps                     # simple linear LR decay
        for p in model.parameters():
            p.data -= lr * p.grad
        if k % 10 == 0 or k == steps - 1:
            print(f"step {k:3d}  loss {loss.data:.4f}  acc {acc * 100:.1f}%")
    return acc


if __name__ == "__main__":
    grad_check()
    final_acc = train_toy()
    assert final_acc > 0.9, "toy MLP should reach >90% train accuracy"
    print("micrograd OK")