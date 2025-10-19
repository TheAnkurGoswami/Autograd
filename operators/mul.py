from graph import Node
from operators.base import Operator
from tensor import Tensor


class Mul(Operator):
    def __init__(self, left: Node, right: Node):
        super().__init__()
        print(self.__class__, left, right)
        self.left: Tensor = left
        self.right: Tensor = right

    def forward(self):
        return Tensor(
            value=self.left.value * self.right.value,
            requires_grad=self.left.requires_grad or self.right.requires_grad,
            graph=self.left.graph,
            parent=self,
        )

    def backward(self, grad):
        grad_left = self.right.value
        grad_right = self.left.value
        self.left.backward(grad * grad_left)
        self.right.backward(grad * grad_right)
