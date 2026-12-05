import subprocess
import re
import csv
import math
from pathlib import Path
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

directory = Path(__file__).resolve().parent
executable = directory.parent / "stencil_mpi"

processes_strong = [1, 2, 4, 8, 16]
processes_weak = [1, 4, 9, 16]

size_strong = 512
size_weak = 256


def benchmark(filename, cases):

    times = []
    performances = []
    steps = []

    with open(directory / filename, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "Processus",
            "Taille",
            "Cellules utiles",
            "Cellules par processus",
            "GFLOPS",
            "Temps (s)",
            "Iterations"
        ])

        f.flush()

        for p, n in cases:

            result = subprocess.run(
                [
                    "mpirun",
                    "-np", str(p),
                    "--map-by", "core",
                    "--bind-to", "core",
                    str(executable), str(n)
                ],
                capture_output=True,
                text=True,
                check=True
            )

            gflops = float(re.search(
                r"# gflops = (\S+)", result.stdout
            ).group(1))

            time = float(re.search(
                r"# time = (\S+)", result.stdout
            ).group(1)) / 1e6

            step = int(re.search(
                r"# steps = (\d+)", result.stdout
            ).group(1))

            cells = (n - 2) ** 2

            times.append(time)
            performances.append(gflops)
            steps.append(step)

            writer.writerow([
                p, n, cells, cells / p, gflops, time, step
            ])

            f.flush()

            print(
                f"Processus : {p} | "
                f"Taille : {n} x {n} | "
                f"GFLOPS : {gflops:.4f} | "
                f"Temps : {time:.4f} s | "
                f"Iterations : {step}",
                flush=True
            )

    return times, performances, steps


print("\nSTRONG SCALING\n", flush=True)

strong_cases = [
    (p, size_strong) for p in processes_strong
]

times_strong, gflops_strong, steps_strong = benchmark(
    "strong_scaling.csv", strong_cases
)

speedup = [
    times_strong[0] / t for t in times_strong
]

plt.figure(figsize=(10, 6))

plt.plot(
    processes_strong, speedup,
    marker="o", label="Speedup mesure"
)

plt.plot(
    processes_strong, processes_strong,
    linestyle="--", label="Speedup ideal"
)

plt.xlabel("Nombre de processus")
plt.ylabel("Speedup")
plt.title("Strong scaling - Speedup")
plt.xticks(processes_strong)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(directory / "strong_scaling.png", dpi=300)
plt.close()


plt.figure(figsize=(10, 6))

plt.plot(
    processes_strong, gflops_strong,
    marker="o", label="Performance mesuree"
)

plt.plot(
    processes_strong,
    [gflops_strong[0] * p for p in processes_strong],
    linestyle="--", label="Performance ideale"
)

plt.xlabel("Nombre de processus")
plt.ylabel("Performance (GFLOP/s)")
plt.title("Strong scaling - Performance")
plt.xticks(processes_strong)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(directory / "strong_scaling_gflops.png", dpi=300)
plt.close()


print("\nWEAK SCALING\n", flush=True)

weak_cases = [
    (p, size_weak * math.isqrt(p) + 2)
    for p in processes_weak
]

times_weak, gflops_weak, steps_weak = benchmark(
    "weak_scaling.csv", weak_cases
)

efficiency = [
    100 * times_weak[0] / t for t in times_weak
]

plt.figure(figsize=(10, 6))

plt.plot(
    processes_weak, efficiency,
    marker="o", label="Efficacite mesuree"
)

plt.axhline(
    y=100, linestyle="--", label="Efficacite ideale"
)

plt.xlabel("Nombre de processus")
plt.ylabel("Efficacite (%)")
plt.title("Weak scaling - Efficacite")
plt.xticks(processes_weak)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(directory / "weak_scaling.png", dpi=300)
plt.close()


plt.figure(figsize=(10, 6))

plt.plot(
    processes_weak, gflops_weak,
    marker="o", label="Performance mesuree"
)

plt.plot(
    processes_weak,
    [gflops_weak[0] * p for p in processes_weak],
    linestyle="--", label="Performance ideale"
)

plt.xlabel("Nombre de processus")
plt.ylabel("Performance (GFLOP/s)")
plt.title("Weak scaling - Performance")
plt.xticks(processes_weak)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(directory / "weak_scaling_gflops.png", dpi=300)
plt.close()