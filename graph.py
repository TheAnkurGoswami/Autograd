class Node:
    def __init__(self):
        self.id = id(self)


class Graph:
    def __init__(self):
        self.nodes = {}

    def add_node(self, node: Node):
        self.nodes[node.id] = node
