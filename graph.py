        

class Node:
    def __init__(self):
        self.id = id(self)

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
        print(self.__class__, left, right)
        self.left = left
        self.right = right

    def forward(self):
        return Tensor(
            value = self.left.value + self.right.value,
            requires_grad=self.left.requires_grad or self.right.requires_grad,
            graph=self.left.graph,
            parent=self)
    
    def backward(self, grad):
        self.left.backward(grad * 1)
        self.right.backward(grad * 1)
    

class Mul(Operator):
    def __init__(self, left: Node, right: Node):
        super().__init__()
        print(self.__class__, left, right)
        self.left: Tensor = left
        self.right: Tensor = right

    def forward(self):
        return Tensor(
            value = self.left.value * self.right.value,
            requires_grad=self.left.requires_grad or self.right.requires_grad,
            graph=self.left.graph,
            parent=self)
    
    def backward(self, grad):
        grad_left = self.right.value
        grad_right = self.left.value
        self.left.backward(grad * grad_left)
        self.right.backward(grad * grad_right)


class Tensor(Node):
    def __init__(self, value, requires_grad: bool=False, graph=None, parent=None):
        super().__init__()
        self.value = value
        self.requires_grad = requires_grad
        self.grad = 0
        self.operator = None
        self.graph = graph
        self.parent = parent
        self.graph.add_node(self) if graph else None

    def __repr__(self):
        parent_str = f", parent={self.parent}" if self.parent else ''
        return f"Tensor(value={self.value}, requires_grad={self.requires_grad}{parent_str}, id={self.id})"
    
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
        mul = Mul(Tensor(-1, graph=self.graph), self)
        return mul.forward()
    
    def __sub__(self, other):
        if isinstance(other, Tensor):
            neg_other = -other
            add = Add(self, neg_other)
            return add.forward()
        return NotImplemented
    
    def backward(self, grad=1):
        if self.requires_grad:
            self.grad += grad
            print(self, self.__class__, self.grad)
            if self.parent:
                self.parent.backward(grad)
