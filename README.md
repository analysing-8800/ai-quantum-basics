# AI & Quantum Basics — Classical ML vs Quantum Classifier

A beginner-friendly, hands-on introduction to **AI and Quantum Computing** —
built by a 2nd-year B.Tech CSE (Cyber Security) student.

The project answers one simple question:

> *Can a quantum computer classify data better than an ordinary machine
> learning model — and if not yet, why is everyone excited about it?*

It does this by solving the **same** tiny classification problem twice —
once with classical ML and once with a quantum circuit — so the two
approaches can be compared fairly.

## The problem

Two interleaving half-moons (`sklearn.datasets.make_moons`): 60 points,
2 features (x, y), label 0 or 1. 40 points for training, 20 for testing.
Same split everywhere, so every accuracy below is directly comparable.

## What is AI here?

**Classical ML** (`classical_baseline.py`) learns a decision boundary from
the training points:

- **Logistic Regression** — draws a straight line between the two classes.
- **Random Forest** — an ensemble of 100 decision trees voting together.

## What is Quantum here?

**Quantum computing** (`quantum_demo.py`) uses *qubits* instead of bits:

- A **qubit** can be in a *superposition* — 0 and 1 at the same time — until
  measured. A Hadamard (H) gate puts one qubit into a 50/50 superposition.
- Qubits can be **entangled** — linked so measuring one instantly tells you
  about the other. H + CNOT creates the Bell state (|00⟩ + |11⟩)/√2.
- A **quantum feature map** encodes each 2-D data point into a quantum
  state |φ(x)⟩ using a small parameterised circuit (ZZ feature map).
- The **quantum kernel** measures how similar two quantum states are:
  K(x, x′) = |⟨φ(x)|φ(x′)⟩|². An ordinary SVM is then trained on that
  kernel — this is the "quantum classifier".

Everything runs on Qiskit's local **statevector simulator** — no real
quantum hardware (and no account) needed.

## Results

Test accuracy (20 test points) — see [results.md](results.md):

| Model | Test accuracy |
|---|---|
| Classical — Logistic Regression | 0.75 |
| Classical — Random Forest | 0.80 |
| Quantum — Quantum-kernel SVM | 0.75 |

**Takeaway:** on this tiny toy dataset, the quantum model is in the same
ballpark as the classical models — not better. Quantum ML is not magic; it
is a *different way of representing data* (as quantum states) that may help
on some problems as hardware improves. That honest comparison is the point
of this project.

## How to run

```bash
# 1. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Classical ML only
python classical_baseline.py

# 3. Quantum demo only (superposition, Bell state, quantum classifier)
python quantum_demo.py

# 4. Everything, side by side
python compare.py
```

## Files

| File | What it is |
|---|---|
| `classical_baseline.py` | Logistic Regression + Random Forest on make_moons |
| `quantum_demo.py` | Qubit superposition, Bell state, quantum-kernel SVM |
| `compare.py` | Runs both and prints the comparison table |
| `data/moons.csv` | The dataset (60 points) used by the demos |
| `results.md` | Recorded results from a real run |
| `requirements.txt` | scikit-learn, numpy, qiskit |

## Tech used

Python 3.12 · scikit-learn · NumPy · Qiskit (statevector simulator)

## What I learned

- How classical classifiers learn a decision boundary from data.
- What superposition and entanglement actually look like as numbers
  (statevectors), not just as words.
- How a quantum feature map turns data into quantum states, and how a
  quantum kernel turns those states into a classifier.
- That quantum ML today is a research direction, not a shortcut — and that
  knowing *when* it helps is as important as knowing how it works.

## Next ideas

- Try the quantum kernel on a dataset where classical models struggle.
- Add a variational quantum classifier (VQC) with a trainable circuit.
- Compare kernel matrices visually (classical RBF vs quantum kernel).
