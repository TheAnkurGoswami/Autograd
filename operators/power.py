from operators.base import Operator
from operators.mul import Mul
from tensor import Tensor


class Power(Operator):
    def __init__(self, base: Tensor, pow, pow_tree=None):
        super().__init__()
        self.base: Tensor = base
        self.pow = pow
        self.pow_tree = {1: self.base} if pow_tree is None else pow_tree

    def forward(self):
        # print("Computing power for pow =", self.pow, "on tree:", self.pow_tree)
        if self.pow_tree.get(self.pow, None):
            # print("Power tree hit for pow =", self.pow)
            return self.pow_tree[self.pow]
        
        pow_left = int(self.pow // 2)
        pow_right = self.pow - pow_left

        self.left = Power(self.base, pow_left, self.pow_tree)
        self.right = Power(self.base, pow_right, self.pow_tree)
        result = Mul(self.left.forward(), self.right.forward())
        self.pow_tree[self.pow] = result.forward()
        return Tensor(
            value=self.pow_tree[self.pow].value,
            requires_grad=self.base.requires_grad,
            graph=self.base.graph,
            parent=self,
        )

    def backward(self, grad):
        ...