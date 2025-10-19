from graph import Node


class Operator(Node):
    def __init__(self):
        super().__init__()

    def forward(self, *inputs):
        raise NotImplementedError("Forward method not implemented.")

    def backward(self):
        raise NotImplementedError("Backward method not implemented.")
