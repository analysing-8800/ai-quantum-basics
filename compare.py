"""
Run both sides and print a side-by-side comparison.

Run:
    python compare.py
"""

from classical_baseline import run as classical_run
from quantum_demo import quantum_classifier, superposition_demo


def main() -> None:
    print("=" * 60)
    print("AI & Quantum Basics — Classical ML vs Quantum Classifier")
    print("=" * 60)

    print("\n[1/3] Classical ML baseline")
    print("-" * 60)
    classical = classical_run()

    print("\n[2/3] Quantum demo")
    print("-" * 60)
    superposition_demo()
    quantum_acc = quantum_classifier()

    print("\n[3/3] Comparison (test accuracy, 20 test points)")
    print("-" * 60)
    for name, acc in classical.items():
        print(f"  Classical — {name:22s} {acc:.4f}")
    print(f"  Quantum   — {'Quantum-kernel SVM':22s} {quantum_acc:.4f}")
    print("\nTakeaway: on this tiny toy dataset the classical models and the")
    print("quantum-kernel model are in the same ballpark. Quantum ML is not")
    print("magic — it is a different way of representing data (as quantum")
    print("states) that may help on some problems as hardware improves.")


if __name__ == "__main__":
    main()
