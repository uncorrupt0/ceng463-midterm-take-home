"""Execute the study notebooks in order from a fresh kernel.

Usage
-----
python scripts/run_all.py                 # development notebooks only
python scripts/run_all.py --final-test    # only the frozen test evaluation
"""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from ceng463 import data

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
DEVELOPMENT = [
    "01_q1_data_and_protocol.ipynb",
    "02_q2_classification.ipynb",
    "03_q3_regression.ipynb",
    "04_q4_trees_and_ensembles.ipynb",
    "05_q5_robustness_and_selection.ipynb",
]
FINAL = "06_q5e_final_test.ipynb"


def execute(path: Path) -> None:
    """Run one notebook in place so that its saved outputs match the code."""
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=None,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    nbformat.write(notebook, path)


def main() -> None:
    """Run the development notebooks, or only the final test notebook on request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final-test",
        action="store_true",
        help=(
            "run only the evaluation of the frozen candidates on the test set; the "
            "development notebooks are not rerun, because they would re-time the "
            "models and rewrite the selection record that the freeze hashed"
        ),
    )
    args = parser.parse_args()
    # Single-threaded numerical libraries make the timing results comparable.
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    if args.final_test:
        # The freeze record lists the raw data files, so they must be present and checked.
        data.load_support2()
        data.load_ames()
    for name in [FINAL] if args.final_test else DEVELOPMENT:
        print(f"Executing {name}")
        execute(NOTEBOOKS / name)


if __name__ == "__main__":
    main()
