from graph import Graph
from tensor import Tensor

g = Graph()

y_hat = Tensor(value=3, requires_grad=True, graph=g)
y = Tensor(value=5, requires_grad=False, graph=g)

# print(y,y_hat)
# ans = y_hat + y
# print(ans)
# print(id(y_hat), y_hat.id)
# y_hat.value = 4
# print(y_hat-y)


# print(g.nodes)

# ans = y - y_hat
# print(ans)
# ans.backward()
# print("y_hat grad:", y_hat.grad)


y_hat = Tensor(value=3, requires_grad=True)
ans = y_hat**4
ans.backward()
print(ans.grad, y_hat.grad)
