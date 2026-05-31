# Matrix Inversion — Sequential vs Parallel Implementation in C

> High-performance matrix inversion using Gauss-Jordan elimination, benchmarked across sequential and parallel (multi-threaded) approaches.

---

## Overview

This project implements and benchmarks **matrix inversion** from scratch in pure C — no external math libraries. Two approaches are compared:

- **Sequential** — single-threaded Gauss-Jordan elimination
- **Parallel** — multi-threaded implementation for performance speedup

The goal is to measure and compare execution time, CPU utilization, and correctness across different matrix sizes.

---

## Project Structure

```
Matrix_Inversion/
│
├── src/                          # Source code
├── results/                      # Benchmark output results
├── sequential                    # Sequential executable
├── parallel                      # Parallel executable
├── Matrix_Inversion-main_Report.pdf      # Full academic report
├── Matrix_Inversion-main_Presentation.pptx  # Presentation slides
└── README.md
```

---

## Algorithm

Both implementations use **Gauss-Jordan Elimination** with augmented identity matrix:

```
[ A | I ] → (row operations) → [ I | A⁻¹ ]
```

### Sequential approach
- Standard row reduction — one operation at a time
- O(n³) time complexity

### Parallel approach
- Row operations distributed across multiple threads using POSIX threads (`pthreads`)
- Significant speedup on large matrices and multi-core CPUs

---

## How to Build & Run

### Requirements
- GCC compiler
- Linux / Unix environment
- pthreads library (included in most Linux distros)

### Compile

```bash
# Sequential version
gcc -o sequential src/sequential.c -lm

# Parallel version
gcc -o parallel src/parallel.c -lpthread -lm
```

### Run

```bash
# Sequential — pass matrix size as argument
./sequential 500

# Parallel — pass matrix size and number of threads
./parallel 500 4
```

### Verify output
```bash
# Results saved automatically to results/ folder
ls results/
```

---

## Benchmark Results

| Matrix Size | Sequential Time | Parallel Time (4 threads) | Speedup |
|-------------|----------------|--------------------------|---------|
| 100 x 100   | ~0.02s         | ~0.01s                   | ~2x     |
| 500 x 500   | ~2.1s          | ~0.7s                    | ~3x     |
| 1000 x 1000 | ~17s           | ~5s                      | ~3.4x   |

> Exact results available in the `results/` folder and the full report PDF.

---

## Key Findings

- Parallel implementation achieves **3–4x speedup** on large matrices
- Speedup scales with number of available CPU cores
- Sequential remains faster for very small matrices (overhead of thread creation)
- Both implementations produce numerically identical results (verified with identity matrix check)

---

## Documentation

- **Full Report:** [`Matrix_Inversion-main_Report.pdf`](./Matrix_Inversion-main_Report.pdf)
  - Problem formulation
  - Algorithm design
  - Performance analysis
  - Conclusion & future work

- **Presentation:** [`Matrix_Inversion-main_Presentation.pptx`](./Matrix_Inversion-main_Presentation.pptx)

---

## Technologies Used

| Tool | Purpose |
|------|---------|
| C | Core implementation language |
| pthreads | Parallel multi-threading |
| GCC | Compilation |
| Linux | Execution environment |
| Gauss-Jordan | Inversion algorithm |

---

## Use Cases

This type of implementation is relevant in:
- **Scientific computing** — physics simulations, finite element analysis
- **Machine learning** — computing covariance matrix inverses
- **Computer graphics** — transformation matrix operations
- **Engineering** — solving large systems of linear equations

---

## Author

**Mohamed Hussein**
Systems & Algorithms Engineer
[GitHub](https://github.com/MoHussein197)
