def get_operator(name: str):
    from operators.add import Add
    from operators.mul import Mul

    operators = {
        "add": Add,
        "mul": Mul,
    }
    return operators.get(name, None)
