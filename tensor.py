from graph import Node
from operators import get_operator


class Tensor(Node):
    def __init__(self, value, requires_grad: bool = False, graph=None, parent=None):
        super().__init__()
        self.value = value
        self.requires_grad = requires_grad
        self.grad = 0
        self.operator = None
        self.graph = graph
        self.parent = parent
        self.graph.add_node(self) if graph else None

    def __repr__(self):
        parent_str = f", parent={self.parent}" if self.parent else ""
        return f"Tensor(value={self.value}, requires_grad={self.requires_grad}{parent_str}, id={self.id})"

    def __add__(self, other):
        if isinstance(other, Tensor):
            add = get_operator("add")(self, other)
            return add.forward()
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, Tensor):
            mul = get_operator("mul")(self, other)
            return mul.forward()
        return NotImplemented

    def __neg__(self):
        mul = get_operator("mul")(Tensor(-1, graph=self.graph), self)
        return mul.forward()

    def __sub__(self, other):
        if isinstance(other, Tensor):
            neg_other = -other
            add = get_operator("add")(self, neg_other)
            return add.forward()
        return NotImplemented
    
    def __pow__(self, power):
        power_op = get_operator("pow")(self, power)
        return power_op.forward()

    def backward(self, grad=1):
        if self.requires_grad:
            self.grad += grad
            print(self, self.__class__, self.grad)
            if self.parent:
                self.parent.backward(grad)
