import numpy as np


def calculate_jacobian(model, equilibrium, params, **model_kwargs):
    """
    Numerically approximate the Jacobian matrix
    using finite differences.
    """

    equilibrium = np.array(equilibrium, dtype=float)
    n = len(equilibrium)

    jacobian = np.zeros((n, n))
    h = 1e-5

    for i in range(n):
        state_plus = equilibrium.copy()
        state_minus = equilibrium.copy()

        state_plus[i] += h
        state_minus[i] -= h

        f_plus = np.array(
            model(0, state_plus, params, **model_kwargs)
        )

        f_minus = np.array(
            model(0, state_minus, params, **model_kwargs)
        )

        jacobian[:, i] = (f_plus - f_minus) / (2 * h)

    return jacobian


def analytical_jacobian(params, equilibrium, K):
    x, y = equilibrium

    J = np.array([
        [
            params.alpha * (1 - 2 * x / K) - params.beta * y,
            -params.beta * x
        ],
        [
            params.delta * y,
            params.delta * x - params.gamma
        ]
    ])

    return J


def analyze_stability(jacobian):
    """Calculate eigenvalues and classify local stability."""

    eigenvalues = np.linalg.eigvals(jacobian)

    print("\nJacobian Matrix:")
    print(jacobian)

    print("\nEigenvalues:")
    for value in eigenvalues:
        print(value)

    real_parts = np.real(eigenvalues)

    if np.all(real_parts < 0):
        print("\nClassification: Asymptotically stable")

    elif np.all(real_parts <= 0) and np.any(real_parts == 0):
        print("\nClassification: Potentially marginally stable")
        print("Further analysis is required.")

    else:
        print("\nClassification: Unstable")

    return eigenvalues

def logistic_equilibrium(params, K):
    x_star = params.gamma / params.delta

    y_star = (
        params.alpha / params.beta
    ) * (1 - x_star / K)

    return [x_star, y_star]
