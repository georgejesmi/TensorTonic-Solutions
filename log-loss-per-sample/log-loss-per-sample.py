import math

def log_loss(y_true: list, y_pred: list, eps: float = 1e-15) -> list:
    """
    Returns a list of loss values.
    """
    res = []
    for i in range(len(y_true)):
        y = y_true[i]
        y_hat = max(eps, min(y_pred[i], 1 - eps))
        log_loss = -1 * (y * math.log(y_hat) + (1 - y) * math.log(1 - y_hat))
        res.append(log_loss)
    return res
        
    