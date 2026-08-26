import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    input = np.asarray(x, dtype=float)
    output = np.where(input >= 0, 1/(1+np.exp(-1*input)), np.exp(input)/(1+np.exp(input)) )
    return output
    