from graph import Node
from operators.base import Operator
from tensor import Tensor


class Add(Operator):
    def __init__(self, left: Node, right: Node):
        super().__init__()
        print(self.__class__, left, right)
        self.left = left
        self.right = right

    def forward(self):
        requires_grad = self.left.requires_grad or self.right.requires_grad
        return Tensor(
            value=self.left.value + self.right.value,
            requires_grad=requires_grad,
            graph=self.left.graph,
            parent=self,
        )

    def backward(self, grad):
        self.left.backward(grad * 1)
        self.right.backward(grad * 1)
