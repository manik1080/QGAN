# QGAN

A hybrid Quantum Generative Adversarial Network (QGAN) implemented using [PennyLane](https://pennylane.ai/) and PyTorch, based on PennyLane's patch-based QGAN example.

The generator uses parameterized quantum circuits to produce data representations, while a classical neural network discriminator learns to distinguish generated samples from real data. MNIST and Fashion-MNIST are supported.

## Architecture

The generator consists of multiple independent quantum sub-generators. Rather than generating an entire sample with one circuit, each circuit produces a smaller **patch** of features. These patches are concatenated to form the final generated representation.

For the current configuration:
- 5 qubits per circuit
- 1 ancillary qubit
- 6 parameterized circuit layers
- 4 quantum sub-generators
- 16 values per patch, producing a 64-dimensional output

![Quantum Circuit](Assets/qgan_circuit.png)

PCA is used to reduce the flattened input images (784 dimensions) to 64 components. The generated representation can subsequently be mapped back to image space using inverse PCA.

## Quantum Generator

Each circuit starts with a zero-state register:

```math
\[
|\psi_0\rangle = |0\rangle^{\otimes 5}
\]
```

Random input noise \(z\) is encoded using single-qubit \(R_Y\) rotations:

```math
\[
R_Y(z_i)=
\begin{pmatrix}
\cos(z_i/2)&-\sin(z_i/2)\\
\sin(z_i/2)&\cos(z_i/2)
\end{pmatrix}
\]
```

The parameterized circuit then applies trainable \(R_Y(\theta)\) rotations on every qubit, followed by nearest-neighbour controlled-Z gates.

Each layer introduces trainable rotations and entanglement between adjacent qubits:

```math
\[
U_\theta =
\prod_{l=1}^{6}
\left[
\prod_{i=1}^{4} CZ_{i,i+1}
\prod_{j=1}^{5} R_Y(\theta_{l,j})
\right]
\]
```

The resulting state is:

```math
\[
|\psi_\theta(z)\rangle =
U_\theta \left(\bigotimes_i R_Y(z_i)\right)|0\rangle^{\otimes 5}
\]
```

## Measurement and Patch Generation

The circuit is measured in the computational basis, returning the probability distribution over all \(2^5=32\) possible outcomes:
$$
\[
p_k = |\langle k|\psi_\theta(z)\rangle|^2
\]
$$
A partial measurement is performed by selecting the 16 outcomes corresponding to the ancillary qubit being in the zero state. The selected probabilities are scaled by their maximum value to form a 16-dimensional patch.

Each sub-generator has its own trainable circuit parameters. The four resulting patches are concatenated:

```math
\[
G(z) = P_1(z)\oplus P_2(z)\oplus P_3(z)\oplus P_4(z)
\]
```

This gives the generator a 64-dimensional output.

## Discriminator and Training

The discriminator is a classical feed-forward neural network:

```math
\[
64 \rightarrow 64 \rightarrow 16 \rightarrow 1
\]
```

It uses ReLU activations and a final sigmoid to classify samples as real or generated.

The generator and discriminator are optimized alternately using binary cross-entropy loss and SGD. Gradients are propagated through the quantum circuit using PennyLane's **parameter-shift differentiation** method.

---


![image](https://github.com/user-attachments/assets/f06d39a3-a24b-4956-ab34-0cc79412d773)

result after 100 iterations
