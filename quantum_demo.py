"""
Quantum demo, in two parts. No quantum hardware needed — everything runs
on Qiskit's local statevector simulator.

Part 1 — Qubits 101 (1 and 2 qubits):
  * A single qubit in superposition: H gate on |0> gives (|0> + |1>)/sqrt(2),
    so measuring gives 0 or 1 with 50/50 probability.
  * A Bell state: H on qubit 0, then CNOT(0 -> 1) entangles the two qubits
    into (|00> + |11>)/sqrt(2) — measuring one instantly tells you the other.

Part 2 — Quantum classifier (quantum kernel method):
  * Each 2-D data point x is encoded into a quantum state |phi(x)> with a
    ZZFeatureMap (a small parameterised circuit).
  * The "quantum kernel" between two points is the overlap
    K(x, x') = |<phi(x)|phi(x')>|^2 — how similar the two quantum states are.
  * An ordinary SVM (sklearn, kernel='precomputed') is trained on that
    kernel matrix. Same dataset and same train/test split as
    classical_baseline.py, so the accuracies are directly comparable.

Run:
    python quantum_demo.py
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


# ---------------------------------------------------------------- Part 1
def superposition_demo() -> None:
    """One qubit in superposition, and a two-qubit Bell (entangled) state."""
    qc = QuantumCircuit(1)
    qc.h(0)  # Hadamard: |0> -> (|0> + |1>) / sqrt(2)
    state = Statevector(qc)
    print("1 qubit after H gate:")
    print(f"  statevector: {np.round(state.data, 4)}")
    print(f"  P(measure 0) = {abs(state.data[0]) ** 2:.2f}, "
          f"P(measure 1) = {abs(state.data[1]) ** 2:.2f}")

    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)  # CNOT entangles the qubits
    state = Statevector(bell)
    print("\n2 qubits after H + CNOT (Bell state |00> + |11>)/sqrt(2):")
    print(f"  statevector: {np.round(state.data, 4)}")
    print("  P(00) = 0.50, P(11) = 0.50, P(01) = P(10) = 0  -> entangled!")


# ---------------------------------------------------------------- Part 2
def _feature_map(x: np.ndarray) -> QuantumCircuit:
    """Encode a 2-D point into a 2-qubit quantum state."""
    return zz_feature_map(feature_dimension=2, reps=2).assign_parameters(x)


def quantum_kernel(X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
    """K[i, j] = |<phi(X1[i]) | phi(X2[j])>|^2, via statevector overlap."""
    states1 = [Statevector(_feature_map(x)) for x in X1]
    states2 = [Statevector(_feature_map(x)) for x in X2]
    K = np.zeros((len(X1), len(X2)))
    for i, s1 in enumerate(states1):
        for j, s2 in enumerate(states2):
            K[i, j] = abs(np.vdot(s1.data, s2.data)) ** 2
    return K


def quantum_classifier() -> float:
    X, y = make_moons(n_samples=60, noise=0.15, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=20, random_state=42
    )
    print("\nBuilding quantum kernel (ZZFeatureMap, 2 qubits, reps=2) ...")
    K_train = quantum_kernel(X_train, X_train)
    K_test = quantum_kernel(X_test, X_train)
    clf = SVC(kernel="precomputed")
    clf.fit(K_train, y_train)
    acc = accuracy_score(y_test, clf.predict(K_test))
    print(f"Quantum-kernel SVM test accuracy: {acc:.4f}")
    return float(acc)


if __name__ == "__main__":
    print("== Part 1: qubits 101 ==")
    superposition_demo()
    print("\n== Part 2: quantum classifier (same data as classical baseline) ==")
    quantum_classifier()
