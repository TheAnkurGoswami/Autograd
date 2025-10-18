        

class Node:
    def __init__(self):
        self.id = id(self)
        self._inputs = []


class Operator(Node):
    def __init__(self):
        super().__init__()
    
    def forward(self, *inputs):
        raise NotImplementedError("Forward method not implemented.")
    
    def backward(self):
        raise NotImplementedError("Backward method not implemented.")
    
class Graph:
    def __init__(self):
        self.nodes = {}

    def add_node(self, node: Node):
        self.nodes[node.id] = node

class Add(Operator):
    def __init__(self, left: Node, right: Node):
        super().__init__()
        self.left = left
        self.right = right

    def forward(self):
        return Tensor(
            value = self.left.value + self.right.value,
            requires_grad=self.left.requires_grad or self.right.requires_grad)
    
    def backward(self):
        self.left.grad = 1
        self.right.right = 1
    

class Mul(Operator):
    def __init__(self, left: Node, right: Node):
        super().__init__()
        self.left = left
        self.right = right

    def forward(self):
        return Tensor(
            value = self.left.value * self.right.value,
            requires_grad=self.left.requires_grad or self.right.requires_grad)
    
    def backward(self):
        grad_left = self.right
        grad_right = self.left
        return grad_left, grad_right


class Tensor(Node):
    def __init__(self, value, requires_grad=False, graph=None):
        super().__init__()
        self.value = value
        self.requires_grad = requires_grad
        self.grad = None
        self.operator = None
        self.graph = graph
        self.graph.add_node(self) if graph else None

    def __repr__(self):
        return f"Tensor(value={self.value}, requires_grad={self.requires_grad})"
    
    def __add__(self, other):
        if isinstance(other, Tensor):
            add = Add(self, other)
            return add.forward()
        return NotImplemented
    
    def __mul__(self, other):
        if isinstance(other, Tensor):
            mul = Mul(self, other)
            return mul.forward()
        return NotImplemented
    
    def __neg__(self):
        mul = Mul(self, Tensor(-1, graph=self.graph))
        return mul.forward()
    
    def __sub__(self, other):
        if isinstance(other, Tensor):
            neg_other = -other
            add = Add(self, neg_other)
            return add.forward()
        return NotImplemented
