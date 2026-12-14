
import matplotlib.pyplot as plt


def plot_results(solution):
    """Plot population dynamics and phase-space trajectory."""

    time = solution.t
    prey = solution.y[0]
    predators = solution.y[1]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))

    # Population dynamics
    axes[0].plot(time, prey, label="Prey")
    axes[0].plot(time, predators, label="Predators")

    axes[0].set_title("Predator-Prey Population Dynamics")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Population")
    axes[0].legend()
    axes[0].grid(True)

    # Phase-space trajectory
    axes[1].plot(prey, predators)

    axes[1].set_title("Phase-Space Trajectory")
    axes[1].set_xlabel("Prey Population")
    axes[1].set_ylabel("Predator Population")
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


def compare_phase_space(simulations):
    """Compare multiple models in a single phase-space plot."""

    plt.figure(figsize=(9, 7))

    for label, solution in simulations.items():
        prey = solution.y[0]
        predators = solution.y[1]

        plt.plot(prey, predators, label=label)

    plt.xlabel("Prey Population")
    plt.ylabel("Predator Population")
    plt.title("Phase-Space Comparison")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

def compare_population_dynamics(simulations):

    fig, axes = plt.subplots(2, 1, figsize=(11, 9))

    for label, solution in simulations.items():

        prey = solution.y[0]
        predators = solution.y[1]

        axes[0].plot(solution.t, prey, label=f"Prey {label}")
        axes[1].plot(solution.t, predators, label=f"Predators {label}")

    axes[0].set_title("Prey Population Comparison")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Prey Population")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].set_title("Predator Population Comparison")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Predator Population")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()