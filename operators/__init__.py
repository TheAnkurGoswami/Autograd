

def get_operator(name: str):
    from operators.add import Add
    from operators.mul import Mul
    from operators.power import Power

    operators = {
        "add": Add,
        "mul": Mul,
        "pow": Power,
    }
    return operators.get(name, None)
