# Searching for Fast Matrix Multiplication Algorithms

> [!TIP]
> **Fair play:** Cloning or using this repo? Be a good sport and leave a **⭐ Star** on your way out — it keeps open-source karma balanced!

**Master's Thesis** on the automated discovery of fast bilinear matrix multiplication algorithms using neural network representations, backpropagation, and projection methods.

📄 **Full Thesis:** [searchingForFastMatrixMultiplicationAlgorithms.pdf](./searchingForFastMatrixMultiplicationAlgorithms.pdf)

---

## Overview & Methodology

Bilinear algorithms for multiplying \(n \times n\) matrices with fewer than \(n^3\) multiplications can be represented as neural networks. This project searches for exact, discrete matrix multiplication schemes by combining gradient-based optimization with projection algorithms:

* **Hybrid Optimization:** Combines **Backpropagation** (for continuous search) with projection algorithms—specifically the **Difference-Map Algorithm** and an alternative heuristic search (`heurSearch.py`)—to enforce discrete integer weights in \(\{-1, 0, 1\}\).
* **Smart Initialization:** Includes a custom initialization scheme to accelerate convergence and improve solution discovery rates.
* **Operation Reduction (`reduceOps.py`):** Post-processes discovered schemes by exploiting common subexpressions to minimize the number of required additions and subtractions.
* **Benchmarked Matrix Sizes:** Evaluated on \(n = 2\), \(n = 3\), and \(n = 5\) (yielding thousands of valid schemes for \(n = 3\), including optimal low-addition variants, as well as rank-117 solutions for \(n = 5\)).

## Performance & Architecture

Profiling revealed that the backpropagation step accounts for the vast majority of runtime. To maximize throughput, the codebase uses a multi-layered performance architecture:

* **C++ Extension (`backprop.cpp`):** Core backpropagation routines are implemented in C++ and exposed to Python via **pybind11** (built with CMake).
* **JIT Compilation:** Performance-critical Python routines are accelerated using **Numba**.
* **Multi-Core Execution:** Parallelized across CPU cores using Python's `multiprocessing` module.

## Repository Structure

```text
├── backprop.cpp                                    # C++ backpropagation core (pybind11)
├── CMakeLists.txt                                  # Build configuration for the C++ extension
├── differenceMap.py                                # Difference-Map projection algorithm
├── heurSearch.py                                   # Alternative heuristic search implementation
├── reduceOps.py                                    # Common subexpression elimination (additions/subtractions)
├── packSolutions.py                                # Utilities to pack and store discovered solutions
├── smallStuff.py                                   # Helper functions & initialization routines
├── solutions_n3_p23.npy                            # Discovered solutions for 3x3 matrices (23 multiplications)
├── solution_n5_p117.npy                            # Discovered solution for 5x5 matrices (117 multiplications)
└── searchingForFastMatrixMultiplicationAlgorithms.pdf # Complete Master's Thesis document
```

## Related Publications & Links

* 📄 **Paper 1:** [A Network That Learns Strassen Multiplication](https://researchgate.net) (ResearchGate)
* 📄 **Paper 2:** [Searching for Fast Matrix Multiplication Algorithms](https://researchgate.net) (ResearchGate)
* ⚡ **Looking for floating-point solutions on GPU?** Check out the companion repository: [findingFloatMatrixMultiplicationAlgorithmsCUDA](https://github.com)

