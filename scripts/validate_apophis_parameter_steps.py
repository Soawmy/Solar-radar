import json
import runpy
from pathlib import Path

import numpy as np

namespace = runpy.run_path("scripts/validate_apophis_variations.py")

integrate_shadow = namespace["integrate_shadow"]
integrate_with_variations = namespace["integrate_with_variations"]
elements = namespace["elements"]
A1 = namespace["A1"]
A2 = namespace["A2"]

BASE = Path.home() / ".cache" / "solar-radar-assist"

print("Generating ASSIST variational reference...")
nominal, analytic = integrate_with_variations()

parameter_columns = {"A1": 6, "A2": 7}

steps = {
    "A1": [1e-12, 3e-13, 1e-13, 3e-14, 1e-14],
    "A2": [1e-13, 3e-14, 1e-14, 3e-15, 1e-15, 3e-16, 1e-16],
}

reports = []

for name, column in parameter_columns.items():
    print("\n" + "=" * 65)
    print(f"PARAMETER: {name}")
    print("=" * 65)

    rows = []

    for step in steps[name]:
        plus_elements = dict(elements)
        minus_elements = dict(elements)

        plus_a1 = minus_a1 = A1
        plus_a2 = minus_a2 = A2

        if name == "A1":
            plus_a1 += step
            minus_a1 -= step
        else:
            plus_a2 += step
            minus_a2 -= step

        plus = integrate_shadow(plus_elements, plus_a1, plus_a2)
        minus = integrate_shadow(minus_elements, minus_a1, minus_a2)

        numerical = (plus - minus) / (2.0 * step)
        exact = analytic[:, column]

        position_error = (
            np.linalg.norm(exact[:3] - numerical[:3])
            / max(np.linalg.norm(numerical[:3]), 1e-30)
        )
        velocity_error = (
            np.linalg.norm(exact[3:] - numerical[3:])
            / max(np.linalg.norm(numerical[3:]), 1e-30)
        )

        row = {
            "step": step,
            "relative_to_nominal": step / abs(A1 if name == "A1" else A2),
            "position_relative_error": float(position_error),
            "velocity_relative_error": float(velocity_error),
            "finite_difference_derivative": numerical.tolist(),
        }

        rows.append(row)

        print(
            f"h={step:.2e} | "
            f"h/|parameter|={row['relative_to_nominal']:.4g} | "
            f"position={position_error:.6e} | "
            f"velocity={velocity_error:.6e}"
        )

    best = min(
        rows,
        key=lambda r: max(
            r["position_relative_error"],
            r["velocity_relative_error"],
        ),
    )

    print("\nBest step:", best["step"])
    print("Best position error:", best["position_relative_error"])
    print("Best velocity error:", best["velocity_relative_error"])

    reports.append({
        "parameter": name,
        "steps": rows,
        "best_step": best["step"],
        "best_position_error": best["position_relative_error"],
        "best_velocity_error": best["velocity_relative_error"],
    })

output = BASE / "apophis_parameter_step_convergence.json"
output.write_text(json.dumps(reports, indent=2))

print("\n" + "=" * 65)
print("CONVERGENCE SUMMARY")
print("=" * 65)

for report in reports:
    print(
        f"{report['parameter']}: best h={report['best_step']:.2e}, "
        f"position={report['best_position_error']:.6e}, "
        f"velocity={report['best_velocity_error']:.6e}"
    )

print("\nSaved:", output)
print("PARAMETER STEP SWEEP COMPLETE.")
