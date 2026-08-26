import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here
    loss = []
    for i, y in enumerate(y_true):
        eps = 1e-7
        y_hat = np.clip(y_pred[i][y], eps, 1-eps)
        loss.append(np.log(y_hat))
    cross_entropy_loss = -1 * np.mean(loss)
    return cross_entropy_loss