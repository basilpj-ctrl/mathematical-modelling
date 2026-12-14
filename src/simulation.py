import numpy as np
from scipy.integrate import solve_ivp


def run_simulation(
    model,
    params,
    initial_conditions,
    duration=30,
    steps=1000,
    **model_kwargs
):

    time_points = np.linspace(0, duration, steps)

    solution = solve_ivp(
        fun=lambda t, state: model(
            t, state, params, **model_kwargs
        ),
        t_span=(0, duration),
        y0=initial_conditions,
        t_eval=time_points,
        method="RK45",
        rtol=1e-7,
        atol=1e-9
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    return solution