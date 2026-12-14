import numpy as np
from dataclasses import replace
import matplotlib.pyplot as plt

from src.model import (
    ModelParameters,
    lotka_volterra,
    logistic_lotka_volterra
)

from src.simulation import run_simulation

from src.visualization import (
    plot_results,
    compare_phase_space,
    compare_population_dynamics
)

from src.analysis import (
    logistic_equilibrium,
    calculate_jacobian,
    analytical_jacobian,
    analyze_stability
)


# --------------------------------------------------
# Sensitivity Analysis Function
# --------------------------------------------------

def calculate_sensitivity(params, K, parameter, increase=0.01):

    # Original equilibrium
    original_equilibrium = logistic_equilibrium(params, K)

    # Calculate new parameter value
    if parameter == "K":

        new_K = K * (1 + increase)
        new_params = params

    else:

        new_value = getattr(params, parameter) * (1 + increase)

        new_params = replace(
            params,
            **{parameter: new_value}
        )

        new_K = K

    # New equilibrium
    new_equilibrium = logistic_equilibrium(new_params, new_K)

    # Percentage change in parameter
    parameter_change = increase * 100

    # Percentage change in prey equilibrium
    prey_change = (
        (new_equilibrium[0] - original_equilibrium[0])
        / original_equilibrium[0]
    ) * 100

    # Percentage change in predator equilibrium
    predator_change = (
        (new_equilibrium[1] - original_equilibrium[1])
        / original_equilibrium[1]
    ) * 100

    # Sensitivity calculations
    prey_sensitivity = prey_change / parameter_change
    predator_sensitivity = predator_change / parameter_change

    return (
        original_equilibrium,
        new_equilibrium,
        prey_sensitivity,
        predator_sensitivity
    )


def main():

    # 1. Initialize parameters
    params = ModelParameters()
    initial_conditions = [10, 5]

    # 2. Run original Lotka-Volterra model
    original = run_simulation(
        model=lotka_volterra,
        params=params,
        initial_conditions=initial_conditions,
        duration=50
    )

    # 3. Run logistic models
    logistic_20 = run_simulation(
        model=logistic_lotka_volterra,
        params=params,
        initial_conditions=initial_conditions,
        duration=50,
        K=20
    )

    logistic_100 = run_simulation(
        model=logistic_lotka_volterra,
        params=params,
        initial_conditions=initial_conditions,
        duration=50,
        K=100
    )

    logistic_large = run_simulation(
        model=logistic_lotka_volterra,
        params=params,
        initial_conditions=initial_conditions,
        duration=50,
        K=1_000_000
    )

    print("\nAll simulations completed!")

    # 4. Carrying capacity experiment

    print("\nCarrying Capacity Experiment")

    params = ModelParameters()

    for K in [10, 20, 100]:

        equilibrium = logistic_equilibrium(params, K)

        jacobian = calculate_jacobian(
            logistic_lotka_volterra,
            equilibrium,
            params,
            K=K
        )

        eigenvalues = np.linalg.eigvals(jacobian)

        print(f"\nK = {K}")
        print("Equilibrium:", equilibrium)
        print("Eigenvalues:", eigenvalues)

    # 5. Predation Rate Sensitivity Experiment

    print("\nPredation Rate Sensitivity Experiment")

    simulations = {}

    for beta in [0.2, 0.4, 0.6]:

        params = ModelParameters(beta=beta)

        simulations[f"Beta={beta}"] = run_simulation(
            model=logistic_lotka_volterra,
            params=params,
            initial_conditions=initial_conditions,
            duration=100,
            K=20
        )

    compare_population_dynamics(simulations)

    # 6. Predation Rate Stability Experiment

    print("\nPredation Rate Stability Experiment")

    for beta in [0.2, 0.4, 0.6]:

        params = ModelParameters(beta=beta)

        equilibrium = logistic_equilibrium(params, K=20)

        jacobian = analytical_jacobian(
            params,
            equilibrium,
            K=20
        )

        eigenvalues = np.linalg.eigvals(jacobian)

        print(f"\nBeta = {beta}")
        print("Equilibrium:", equilibrium)
        print("Eigenvalues:", eigenvalues)

    # 7. Predator Growth Efficiency Experiment

    print("\nPredator Growth Efficiency Experiment")

    for delta in [0.05, 0.1, 0.2]:

        params = ModelParameters(delta=delta)

        equilibrium = logistic_equilibrium(params, K=20)

        print(f"\nDelta = {delta}")
        print("Equilibrium:", equilibrium)

    # 8. Predator Mortality Rate Experiment

    print("\nPredator Mortality Rate Sensitivity Experiment")

    for gamma in [0.2, 0.4, 0.6]:

        params = ModelParameters(gamma=gamma)

        equilibrium = logistic_equilibrium(params, K=20)

        print(f"\nGamma = {gamma}")
        print("Equilibrium:", equilibrium)

    # 9. Sensitivity Analysis

    print("\n\nSENSITIVITY ANALYSIS")
    print("Percentage increase in each parameter: 1%")

    # Reset baseline parameters
    params = ModelParameters()
    K = 20

    parameters = [
        ("Delta", "delta"),
        ("Beta", "beta"),
        ("Gamma", "gamma"),
        ("Carrying Capacity", "K")
    ]

    for label, parameter in parameters:

        results = calculate_sensitivity(
            params,
            K,
            parameter
        )

        original_equilibrium = results[0]
        new_equilibrium = results[1]
        prey_sensitivity = results[2]
        predator_sensitivity = results[3]

        print(f"\n{label}")

        print("Original equilibrium:", original_equilibrium)
        print("New equilibrium:", new_equilibrium)

        print("Prey sensitivity:", prey_sensitivity)
        print("Predator sensitivity:", predator_sensitivity)

    # 10. Calculate baseline equilibrium

    equilibrium = logistic_equilibrium(params, K)

    print("\nLogistic Model (K=20)")
    print("Equilibrium:", equilibrium)

    # 11. Calculate numerical Jacobian

    jacobian = calculate_jacobian(
        logistic_lotka_volterra,
        equilibrium,
        params,
        K=K
    )

    # 12. Calculate analytical Jacobian

    J_analytical = analytical_jacobian(
        params,
        equilibrium,
        K
    )

    print("\nAnalytical Jacobian:")
    print(J_analytical)

    print("\nDifference between Jacobians:")
    print(jacobian - J_analytical)

    # 13. Analyze stability

    eigenvalues = analyze_stability(jacobian)

    # 14. Compare phase-space trajectories

    compare_phase_space({
        "Original LV": original,
        "Logistic K=20": logistic_20,
        "Logistic K=100": logistic_100,
        "Logistic K=1,000,000": logistic_large
    })

    # CARRYING CAPACITY RECOVERY COMPARISON

    print("\nCarrying Capacity Recovery Comparison")

    params = ModelParameters()

    carrying_capacities = [10, 20, 100]

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(10, 12))

    for index, K in enumerate(carrying_capacities):

        # Calculate equilibrium
        equilibrium = logistic_equilibrium(params, K)

        # Reduce prey population by 50%
        disturbed_initial_conditions = [
            equilibrium[0] * 0.5,
            equilibrium[1]
        ]

        # Run simulation
        simulation = run_simulation(
            logistic_lotka_volterra,
            params,
            disturbed_initial_conditions,
            duration=300,
            K=K
        )

        # Extract results
        prey = simulation.y[0]
        predators = simulation.y[1]
        time = simulation.t

        # Define 5% recovery tolerance
        tolerance = 0.05

        prey_recovered = (
            np.abs(prey - equilibrium[0])
            <= tolerance * equilibrium[0]
        )

        predators_recovered = (
            np.abs(predators - equilibrium[1])
            <= tolerance * equilibrium[1]
        )

        both_recovered = prey_recovered & predators_recovered

        # Calculate recovery time
        recovery_time = None

        for i in range(len(time)):

            if np.all(both_recovered[i:]):

                recovery_time = time[i]
                break

        # Print results
        print(f"\nK = {K}")
        print("Equilibrium:", equilibrium)
        print("Initial disturbed population:", disturbed_initial_conditions)

        if recovery_time is not None:
            print("Recovery time:", recovery_time)
        else:
            print("System did not recover within simulation duration.")

        # Plot populations
        axes[index].plot(time, prey, label="Prey")
        axes[index].plot(time, predators, label="Predators")

        # Plot equilibrium levels
        axes[index].axhline(
            equilibrium[0],
            linestyle="--",
            label="Prey equilibrium"
        )

        axes[index].axhline(
            equilibrium[1],
            linestyle=":",
            label="Predator equilibrium"
        )

        axes[index].set_title(
            f"K = {K} | Recovery time = {recovery_time}"
        )

        axes[index].set_xlabel("Time")
        axes[index].set_ylabel("Population")
        axes[index].legend()
        axes[index].grid(True)

    fig.suptitle(
        "Population Recovery at Different Carrying Capacities",
        fontsize=14,
        y=0.98
    )

    fig.subplots_adjust(top=0.91, hspace=0.4)
    plt.show()

    # DISTURBANCE MAGNITUDE EXPERIMENT

    print("\nDisturbance Magnitude Experiment")

    params = ModelParameters()
    K = 20

    equilibrium = logistic_equilibrium(params, K)

    disturbance_levels = [0.10, 0.25, 0.50, 0.75]

    for disturbance in disturbance_levels:

        # Calculate disturbed initial prey population
        disturbed_initial_conditions = [
            equilibrium[0] * (1 - disturbance),
            equilibrium[1]
        ]

        # Run simulation
        simulation = run_simulation(
            logistic_lotka_volterra,
            params,
            disturbed_initial_conditions,
            duration=300,
            K=K
        )

        # Extract results
        prey = simulation.y[0]
        predators = simulation.y[1]
        time = simulation.t

        # Define recovery tolerance
        tolerance = 0.05

        prey_recovered = (
            np.abs(prey - equilibrium[0])
            <= tolerance * equilibrium[0]
        )

        predators_recovered = (
            np.abs(predators - equilibrium[1])
            <= tolerance * equilibrium[1]
        )

        both_recovered = prey_recovered & predators_recovered

        # Calculate recovery time
        recovery_time = None

        for i in range(len(time)):

            if np.all(both_recovered[i:]):
                recovery_time = time[i]
                break

        # Display results
        print(f"\nDisturbance: {disturbance * 100:.0f}%")
        print("Initial populations:", disturbed_initial_conditions)

        if recovery_time is not None:
            print("Recovery time:", recovery_time)
        else:
            print("System did not recover within simulation duration.")

    # SIMULTANEOUS POPULATION DISTURBANCE EXPERIMENT

    print("\nSimultaneous Population Disturbance Experiment")

    params = ModelParameters()
    K = 20

    equilibrium = logistic_equilibrium(params, K)

    scenarios = {
        "A: Both decrease": [
            equilibrium[0] * 0.5,
            equilibrium[1] * 0.5
        ],
        "B: Prey decreases, predators increase": [
            equilibrium[0] * 0.5,
            equilibrium[1] * 1.5
        ],
        "C: Prey increases, predators decrease": [
            equilibrium[0] * 1.5,
            equilibrium[1] * 0.5
        ]
    }

    for name, initial_state in scenarios.items():

        simulation = run_simulation(
            logistic_lotka_volterra,
            params,
            initial_state,
            duration=300,
            K=K
        )

        prey = simulation.y[0]
        predators = simulation.y[1]
        time = simulation.t

        tolerance = 0.05

        prey_recovered = (
            np.abs(prey - equilibrium[0])
            <= tolerance * equilibrium[0]
        )

        predators_recovered = (
            np.abs(predators - equilibrium[1])
            <= tolerance * equilibrium[1]
        )

        both_recovered = prey_recovered & predators_recovered

        recovery_time = None

        for i in range(len(time)):
            if np.all(both_recovered[i:]):
                recovery_time = time[i]
                break

        print(f"\n{name}")
        print("Initial populations:", initial_state)

        if recovery_time is not None:
            print("Recovery time:", recovery_time)
        else:
            print("System did not recover within simulation duration.") 

    # INITIAL CONDITION AND OSCILLATION EXPERIMENT

    print("\nInitial Condition and Oscillation Experiment")

    params = ModelParameters()
    K = 20

    scenarios = {
        "A": [2, 2.2],
        "B": [4, 1.1],
        "C": [8, 4.4]
    }

    simulations = {}

    for name, initial_state in scenarios.items():

        simulation = run_simulation(
            logistic_lotka_volterra,
            params,
            initial_state,
            duration=100,
            K=K
        )

        simulations[name] = simulation

        prey = simulation.y[0]
        predators = simulation.y[1]

        print(f"\nScenario {name}")
        print("Initial populations:", initial_state)

        print(
            "Prey range:",
            np.min(prey),
            "to",
            np.max(prey)
        )

        print(
            "Predator range:",
            np.min(predators),
            "to",
            np.max(predators)
        )               

    # VECTOR FIELD AND NULLCLINE ANALYSIS

    print("\nGenerating Vector Field and Nullclines...")

    import matplotlib.pyplot as plt

    params = ModelParameters()
    K = 20

    # Create population grid
    prey_values = np.linspace(0, 12, 20)
    predator_values = np.linspace(0, 6, 20)

    X, Y = np.meshgrid(prey_values, predator_values)

    # Calculate population change
    U = (
        params.alpha * X * (1 - X / K)
        - params.beta * X * Y
    )

    V = (
        params.delta * X * Y
        - params.gamma * Y
    )

    # Normalize arrows
    magnitude = np.sqrt(U**2 + V**2)

    U_normalized = U / (magnitude + 1e-10)
    V_normalized = V / (magnitude + 1e-10)

    # Calculate nullclines
    prey_nullcline = (
        params.alpha / params.beta
    ) * (1 - prey_values / K)

    predator_nullcline_x = (
        params.gamma / params.delta
    )

    # Calculate equilibrium
    equilibrium = logistic_equilibrium(params, K)

    # Simulate population dynamics
    initial_conditions = [10, 5]

    simulation = run_simulation(
        logistic_lotka_volterra,
        params,
        initial_conditions,
        duration=50,
        K=K
    )

    prey_trajectory = simulation.y[0]
    predator_trajectory = simulation.y[1]

    # Plot
    plt.figure(figsize=(10, 7))

    plt.quiver(
        X, Y,
        U_normalized,
        V_normalized,
        magnitude,
        cmap="viridis"
    )

    # Plot actual phase-plane trajectory
    plt.plot(
        prey_trajectory,
        predator_trajectory,
        color="orange",
        linewidth=2,
        label="Population trajectory"
    )

    # Mark starting point
    plt.scatter(
        initial_conditions[0],
        initial_conditions[1],
        color="green",
        s=70,
        label="Starting point",
        zorder=5
    )

    # Prey nullcline
    plt.plot(
        prey_values,
        prey_nullcline,
        color="red",
        linewidth=2,
        label="Prey nullcline"
    )

    # Predator nullcline
    plt.axvline(
        predator_nullcline_x,
        color="blue",
        linewidth=2,
        label="Predator nullcline"
    )

    # Equilibrium
    plt.scatter(
        equilibrium[0],
        equilibrium[1],
        color="black",
        s=90,
        zorder=5,
        label="Equilibrium"
    )

    plt.xlabel("Prey Population")
    plt.ylabel("Predator Population")

    plt.title("Vector Field with Nullclines (K=20)")

    plt.xlim(0, 12)
    plt.ylim(0, 6)

    plt.legend()
    plt.grid(True)
    plt.colorbar(label="Magnitude of Population Change")

    plt.show()

    # 15. Compare population dynamics

    print("\nRunning population comparison...")

    simulations = {}

    for K in [10, 20, 100]:

        simulations[f"K={K}"] = run_simulation(
            model=logistic_lotka_volterra,
            params=params,
            initial_conditions=initial_conditions,
            duration=100,
            K=K
        )

    compare_population_dynamics(simulations)

    # CARRYING CAPACITY THRESHOLD EXPERIMENT

    print("\nCarrying Capacity Threshold Experiment")

    import matplotlib.pyplot as plt

    params = ModelParameters()

    carrying_capacities = [2, 4, 6, 10]
    initial_conditions = [10, 5]

    fig, axes = plt.subplots(2, 1, figsize=(10, 9))

    for K in carrying_capacities:

        simulation = run_simulation(
            logistic_lotka_volterra,
            params,
            initial_conditions,
            duration=100,
            K=K
        )

        time = simulation.t
        prey = simulation.y[0]
        predators = simulation.y[1]

        print(f"\nK = {K}")
        print(f"Final prey population: {prey[-1]:.4f}")
        print(f"Final predator population: {predators[-1]:.4f}")

        # Plot prey population
        axes[0].plot(time, prey, label=f"K = {K}")

        # Plot predator population
        axes[1].plot(time, predators, label=f"K = {K}")

    axes[0].set_title("Prey Population Across Carrying Capacities")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Prey Population")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].set_title("Predator Population Across Carrying Capacities")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Predator Population")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()