import pennylane as qml
from qiskit import QuantumCircuit
from qiskit.visualization import plot_circuit_layout
from qiskit.circuit import ParameterVector
import matplotlib.pyplot as plt
import numpy as np


device=qml.device("lightning.qubit", wires=5)
n_qubits=5
q_depth=6

@qml.qnode(device, diff_method="parameter-shift")
def quantum_circuit(noise, weights):
    weights = weights.reshape(q_depth, n_qubits)
    for i in range(n_qubits):
        qml.RY(noise[i], wires=i)
    # For each layer
    for i in range(q_depth):
        # RY Gates
        for y in range(n_qubits):
            qml.RY(weights[i][y], wires=y)
        # Control Z gates
        for y in range(n_qubits - 1):
            qml.CZ(wires=[y, y + 1])
    return qml.probs(wires=list(range(n_qubits)))

fig, ax = qml.draw_mpl(quantum_circuit)(np.random.rand(5), np.random.rand(6, 5))
plt.show()
