"""Record the hardware and software environment used for the experiments.

Writes ``artifacts/metrics/environment.json`` and the LaTeX table
``artifacts/tables/environment.tex``.
"""

import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from ceng463 import config
from ceng463.reporting import write_latex_table

PACKAGES = ("scikit-learn", "scipy", "numpy", "pandas", "matplotlib")


def _cpu_model() -> str:
    """Return the CPU model name from ``/proc/cpuinfo`` when available."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _memory_gib() -> float:
    """Return the installed memory in GiB from ``/proc/meminfo`` when available."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 1024**2, 1)
    return float("nan")


def collect() -> dict[str, str]:
    """Gather the environment description as ``item -> value`` strings."""
    info = {
        "Operating system": platform.platform(),
        "Processor": _cpu_model(),
        "Logical cores": str(os.cpu_count()),
        "Memory (GiB)": f"{_memory_gib():.1f}",
        "Python": sys.version.split()[0],
    }
    info.update({package: version(package) for package in PACKAGES})
    return info


def main() -> None:
    """Write the environment record and its table."""
    info = collect()
    config.METRICS.mkdir(parents=True, exist_ok=True)
    (config.METRICS / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    table = pd.DataFrame({"Component": list(info), "Value": list(info.values())})
    write_latex_table(
        table,
        config.TABLES / "environment.tex",
        caption="Hardware and software environment used for all experiments.",
        label="tab:environment",
        column_format="ll",
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
