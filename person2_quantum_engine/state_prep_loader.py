"""Load and independently validate Person 1's saved state-preparation circuits.

The QPY file contains one circuit for each configuration n=3,...,8.
The circuit prepares amplitudes sqrt(p_i), so measuring its index register
produces the probability distribution p_i supplied by Person 1.

This module is read-only with respect to Person 1's artifacts: it never
rebuilds or overwrites the QPY file or its CSV/audit files.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from qiskit import qpy
from qiskit.quantum_info import Statevector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PERSON1_DIR = PROJECT_ROOT / "data" / "final" / "person1"

QPY_PATH = PERSON1_DIR / "person1_state_preparation_20261106.qpy"
DISTRIBUTION_PATH = PERSON1_DIR / "person1_gbm_distribution_20261106.csv"
LOADER_PROBABILITIES_PATH = (
    PERSON1_DIR / "person1_state_loader_probabilities_20261106.csv"
)
LOADER_AUDIT_PATH = PERSON1_DIR / "person1_state_loader_audit_20261106.json"

DEFAULT_TOLERANCE = 1e-9


class StatePreparationValidationError(RuntimeError):
    """Raised when a saved state-preparation artifact fails validation."""


@dataclass(frozen=True)
class LoadedStatePreparation:
    """Validated state-preparation circuit and its associated grid data."""

    n: int
    circuit: Any
    grid_prices: np.ndarray
    target_probabilities: np.ndarray
    loader_recorded_probabilities: np.ndarray
    simulated_probabilities: np.ndarray
    strike: float
    strike_index: int
    max_probability_error: float
    qpy_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path, required_columns: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required Person 1 artifact not found: {path}")

    frame = pd.read_csv(path)
    missing = required_columns - set(frame.columns)
    if missing:
        raise StatePreparationValidationError(
            f"{path.name} is missing required columns: {sorted(missing)}"
        )
    return frame


def _configuration_rows(
    frame: pd.DataFrame, n: int, source_name: str
) -> pd.DataFrame:
    rows = frame.loc[frame["n"] == n].copy()
    if rows.empty:
        raise StatePreparationValidationError(
            f"No n={n} configuration found in {source_name}."
        )

    rows = rows.sort_values("index").reset_index(drop=True)
    expected_indices = np.arange(2**n)
    actual_indices = rows["index"].to_numpy(dtype=int)
    if not np.array_equal(actual_indices, expected_indices):
        raise StatePreparationValidationError(
            f"{source_name}: n={n} must contain indices 0 through {2**n - 1} exactly once."
        )
    return rows


def load_state_preparation(
    n: int,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    project_root: Path | str | None = None,
) -> LoadedStatePreparation:
    """Load and validate Person 1's QPY circuit for ``n`` index qubits.

    Parameters
    ----------
    n:
        Number of index-register qubits. Person 1 supplied n=3,...,8.
    tolerance:
        Absolute tolerance used for probability comparisons.
    project_root:
        Optional repository root override. Useful for tests or a relocated repo.

    Returns
    -------
    LoadedStatePreparation
        Circuit, grid values, target/recorded/simulated probabilities, and audit data.
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool):
        raise TypeError("n must be an integer.")
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1.")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive.")

    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    person1_dir = root / "data" / "final" / "person1"
    qpy_path = person1_dir / "person1_state_preparation_20261106.qpy"
    distribution_path = person1_dir / "person1_gbm_distribution_20261106.csv"
    loader_csv_path = person1_dir / "person1_state_loader_probabilities_20261106.csv"
    audit_path = person1_dir / "person1_state_loader_audit_20261106.json"

    if not qpy_path.is_file():
        raise FileNotFoundError(f"Person 1 QPY file not found: {qpy_path}")

    distribution = _read_csv(
        distribution_path,
        {"n", "index", "S", "p", "K_grid", "is_strike_node"},
    )
    loader_probabilities = _read_csv(
        loader_csv_path,
        {"n", "index", "p_target", "p_actual"},
    )

    dist_rows = _configuration_rows(distribution, n, distribution_path.name)
    loader_rows = _configuration_rows(
        loader_probabilities, n, loader_csv_path.name
    )

    if len(dist_rows) != 2**n or len(loader_rows) != 2**n:
        raise StatePreparationValidationError(
            f"n={n}: expected {2**n} rows in both probability CSVs."
        )

    # Confirm that Person 1's distribution and loader CSV refer to the same grid.
    np.testing.assert_allclose(
        loader_rows["p_target"].to_numpy(dtype=float),
        dist_rows["p"].to_numpy(dtype=float),
        rtol=0.0,
        atol=tolerance,
        err_msg="Loader target probabilities do not match Person 1's GBM distribution.",
    )
    np.testing.assert_allclose(
        loader_rows["S"].to_numpy(dtype=float),
        dist_rows["S"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-8,
        err_msg="Loader and distribution price grids do not match.",
    )

    target_probabilities = dist_rows["p"].to_numpy(dtype=float)
    recorded_probabilities = loader_rows["p_actual"].to_numpy(dtype=float)
    grid_prices = dist_rows["S"].to_numpy(dtype=float)

    if not np.all(np.isfinite(target_probabilities)):
        raise StatePreparationValidationError("Target probabilities contain non-finite values.")
    if np.any(target_probabilities < 0):
        raise StatePreparationValidationError("Target probabilities contain negative values.")
    if not np.isclose(target_probabilities.sum(), 1.0, rtol=0.0, atol=tolerance):
        raise StatePreparationValidationError(
            f"Target probabilities sum to {target_probabilities.sum():.16g}, not 1."
        )

    with qpy_path.open("rb") as file:
        circuits = qpy.load(file)

    if not isinstance(circuits, list) or not circuits:
        raise StatePreparationValidationError("QPY file did not contain a circuit list.")

    matching_circuits = []
    for circuit in circuits:
        metadata = circuit.metadata or {}
        circuit_n = metadata.get("n")
        if circuit_n is not None and int(circuit_n) == n:
            matching_circuits.append(circuit)

    if len(matching_circuits) != 1:
        raise StatePreparationValidationError(
            f"Expected exactly one QPY circuit with metadata n={n}; "
            f"found {len(matching_circuits)}."
        )

    circuit = matching_circuits[0]
    if circuit.num_qubits != n:
        raise StatePreparationValidationError(
            f"Circuit metadata says n={n}, but circuit has {circuit.num_qubits} qubits."
        )
    if circuit.num_clbits != 0:
        raise StatePreparationValidationError(
            "Person 1 state-preparation circuit unexpectedly contains classical bits."
        )

    state = Statevector.from_instruction(circuit)
    simulated_probabilities = np.abs(state.data) ** 2
    if len(simulated_probabilities) != 2**n:
        raise StatePreparationValidationError(
            f"Statevector dimension {len(simulated_probabilities)} does not equal 2**{n}."
        )

    errors = np.abs(simulated_probabilities - target_probabilities)
    max_error = float(errors.max())
    if max_error > tolerance:
        raise StatePreparationValidationError(
            f"QPY circuit failed probability validation for n={n}: "
            f"max absolute error {max_error:.3e} exceeds {tolerance:.3e}."
        )

    # Also check the saved loader audit, when present, against the uploaded QPY.
    qpy_hash = _sha256(qpy_path)
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        expected_hash = audit.get("output_sha256", {}).get("qpy")
        if expected_hash and expected_hash != qpy_hash:
            raise StatePreparationValidationError(
                "QPY SHA-256 does not match Person 1's state-loader audit."
            )

    strike_mask = dist_rows["is_strike_node"].astype(bool).to_numpy()
    if np.count_nonzero(strike_mask) != 1:
        raise StatePreparationValidationError(
            f"Expected exactly one strike grid node for n={n}."
        )
    strike_index = int(np.flatnonzero(strike_mask)[0])
    strike = float(dist_rows.loc[strike_index, "K_grid"])

    return LoadedStatePreparation(
        n=n,
        circuit=circuit,
        grid_prices=grid_prices,
        target_probabilities=target_probabilities,
        loader_recorded_probabilities=recorded_probabilities,
        simulated_probabilities=simulated_probabilities,
        strike=strike,
        strike_index=strike_index,
        max_probability_error=max_error,
        qpy_sha256=qpy_hash,
    )


def main() -> None:
    """Run a simple validation report for all six Person 1 configurations."""
    print("PERSON 1 STATE-PREPARATION INTEGRATION CHECK")
    print("=" * 58)
    for n in range(3, 9):
        loaded = load_state_preparation(n)
        print(
            f"n={loaded.n}: qubits={loaded.circuit.num_qubits}, "
            f"states={len(loaded.target_probabilities)}, "
            f"strike={loaded.strike:.6f}, "
            f"strike_index={loaded.strike_index}, "
            f"max_probability_error={loaded.max_probability_error:.3e}, PASS"
        )
    print("\nAll six saved state-preparation circuits passed validation.")


if __name__ == "__main__":
    main()
