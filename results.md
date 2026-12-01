# Results

Recorded from a real run of `python compare.py` (Qiskit 2.6.2, scikit-learn 1.9.1).

Dataset: `make_moons`, 60 points, noise 0.15 — 40 train / 20 test
(`random_state=42` everywhere, so the run is reproducible).

## Qubits 101

- 1 qubit after H gate: statevector `[0.7071, 0.7071]` —
  P(measure 0) = 0.50, P(measure 1) = 0.50 (superposition).
- 2 qubits after H + CNOT (Bell state): statevector
  `[0.7071, 0, 0, 0.7071]` — P(00) = 0.50, P(11) = 0.50,
  P(01) = P(10) = 0 (entanglement).

## Test accuracy (20 test points)

| Model | Test accuracy |
|---|---|
| Classical — Logistic Regression | 0.7500 |
| Classical — Random Forest | 0.8000 |
| Quantum — Quantum-kernel SVM (ZZ feature map, 2 qubits, reps=2) | 0.7500 |

## Conclusion

On this tiny toy dataset the quantum-kernel classifier matches Logistic
Regression (0.75) and sits just below Random Forest (0.80). Quantum ML is
competitive here, not superior — the value of the project is understanding
*how* the quantum approach works, not claiming it wins yet.
