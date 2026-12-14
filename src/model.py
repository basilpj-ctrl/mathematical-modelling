from dataclasses import dataclass
from dataclasses import dataclass


@dataclass
class ModelParameters:
    alpha: float = 1.1
    beta: float = 0.4
    delta: float = 0.1
    gamma: float = 0.4


def lotka_volterra(t, state, params):

    x, y = state

    dx_dt = params.alpha * x - params.beta * x * y
    dy_dt = params.delta * x * y - params.gamma * y

    return [dx_dt, dy_dt]


def logistic_lotka_volterra(t, state, params, K=100):

    x, y = state

    dx_dt = (
        params.alpha * x * (1 - x / K)
        - params.beta * x * y
    )

    dy_dt = (
        params.delta * x * y
        - params.gamma * y
    )

    return [dx_dt, dy_dt]
    