import math

def log_loss(y_true: list, y_pred: list, eps: float = 1e-15) -> list:
    """
    Returns a list of loss values.
    """
    losses = []
    for y, y_hat in zip(y_true, y_pred):
        y_hat = max(eps, min(1-eps, y_hat))
        loss = -1 * (y * math.log(y_hat) + (1-y) * math.log(1 -  y_hat))
        losses.append(loss)
    return losses
        
    