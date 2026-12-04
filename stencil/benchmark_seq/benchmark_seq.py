import subprocess
import re
import csv
from pathlib import Path
import matplotlib.pyplot as plt

directory = Path(__file__).resolve().parent
executable = directory.parent / "stencil"

sizes = [30, 64, 128, 256, 512, 1024, 2048]
performances = []
times = []
steps = []

with open(directory / "results_seq.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Taille", "Cellules", "GFLOPS", "Temps (s)", "Iterations"])
    f.flush()

    for n in sizes:
        result = subprocess.run(
            [str(executable), str(n)],
            capture_output=True,
            text=True,
            check=True
        )

        gflops = float(re.search(r"# gflops = (\S+)", result.stdout).group(1))
        time = float(re.search(r"# time = (\S+)", result.stdout).group(1))
        step = int(re.search(r"# steps = (\d+)", result.stdout).group(1))

        performances.append(gflops)
        times.append(time / 1e6)
        steps.append(step)

        writer.writerow([n, n * n, gflops, time / 1e6, step])
        f.flush()

        print(
            f"Taille : {n} x {n} | "
            f"GFLOPS : {gflops:.4f} | "
            f"Temps : {time / 1e6:.4f} s | "
            f"Iterations : {step}",
            flush=True
        )

plt.figure(figsize=(10, 6))
plt.plot(sizes, performances, marker="o")
plt.xlabel("Taille de la grille (N)")
plt.ylabel("Performance (GFLOP/s)")
plt.title("Performance du stencil séquentiel")
plt.xscale("log", base=2)
plt.xticks(sizes, sizes)
plt.grid(True)
plt.tight_layout()
plt.savefig(directory / "performance_seq.png", dpi=300)
plt.show()