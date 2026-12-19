# Large Matrix Inversion with MPI and OpenMP

Dense matrix inversion in C using LU decomposition with partial pivoting. The repo has a sequential baseline and a hybrid MPI + OpenMP version, with timings for both. No BLAS or LAPACK is used: the factorisation and the triangular solves are written from scratch.

**Best result on a 5000 × 5000 matrix: 157.5 s sequential, 42.0 s parallel (3.75× faster)** with 4 MPI ranks and 2 OpenMP threads per rank.

Built for the AID323 Parallel and Distributed Computing course.

## How it works

Factorise once, `PA = LU`, then solve for each column of the inverse:

1. Forward substitution: `L·y = P·eⱼ`
2. Back substitution: `U·xⱼ = y`, where `xⱼ` is column `j` of `A⁻¹`

Each column needs only `LU` and the pivot array, so the columns can be solved independently. The parallel version takes advantage of that:

```mermaid
flowchart LR
    A["Rank 0<br/>fill A, LU decomposition"] --> B["MPI_Bcast<br/>LU and pivots"]
    B --> C["Every rank<br/>solves its own columns<br/>with OpenMP threads"]
    C --> D["MPI_Gatherv<br/>column slices"]
    D --> E["Rank 0<br/>assemble and verify"]
```

- **MPI** splits the `n` columns across ranks in contiguous blocks that differ by at most one column.
- **OpenMP** shares each rank's columns between threads with `schedule(dynamic, 4)`.
- **No communication happens during the solve.** Ranks exchange data only in the broadcast and the gather.
- **Slices are stored column-first**, so each rank sends one contiguous block. Rank 0 then reorders the result to row-major.

## Results

All figures come from the CSV files in [`results/`](results). Speedup is sequential time divided by parallel time for the same `n`.

### By matrix size (4 ranks × 2 threads)

| n | Sequential (s) | Parallel (s) | Total speedup | Solve-phase speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1000 | 1.14 | 0.25 | 4.60× | 9.16× |
| 2000 | 9.13 | 2.20 | 4.15× | 7.98× |
| 3000 | 31.41 | 10.08 | 3.12× | 5.93× |
| 5000 | 157.46 | 41.98 | 3.75× | 9.16× |

### By number of ranks (n = 5000, 2 threads per rank)

| Ranks | LU (s) | Broadcast (s) | Solve (s) | Gather (s) | Total (s) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27.94 | 0.00 | 48.77 | 0.06 | 76.76 | 2.05× |
| 2 | 28.59 | 0.07 | 25.53 | 0.08 | 54.28 | 2.90× |
| **4** | 28.29 | 0.18 | 13.45 | 0.07 | **41.98** | **3.75×** |
| 8 | 33.99 | 1.83 | 25.66 | 0.09 | 61.57 | 2.56× |

### What the numbers show

- **The LU step limits the speedup.** It runs only on rank 0 and takes about 22% of the sequential time at n = 5000. By Amdahl's law, parallelising only the solve can give at most about 4.6×.
- **Communication is cheap up to 4 ranks**, at under 1% of the total for n = 5000.
- **8 ranks are slower than 4.** The solve phase nearly doubles in time, which suggests the machine ran out of free cores or memory bandwidth.

Treat these as indicative. The parallel n = 1000 row is the median of four runs and every other figure is a single run. The test machine was not recorded, and some solve speedups slightly exceed the 8 threads used.

## Build and run

You need Linux (or WSL on Windows), GCC, Make and an MPI implementation. On Ubuntu or Debian:

```bash
sudo apt install build-essential openmpi-bin libopenmpi-dev
```

Clone and compile:

```bash
git clone https://github.com/ziadmohamdd/Matrix_Inversion.git
cd Matrix_Inversion
make -C src
```

This writes both programs to `build/`. Without MPI installed, `make -C src sequential` builds the baseline alone, and `make -C src clean` removes the build.

Run from the repo root, passing the matrix size:

```bash
./build/sequential 1000
OMP_NUM_THREADS=2 mpirun -np 4 ./build/parallel 1000
```

Each run appends a row to the matching CSV in `results/`. If you ask for more ranks than you have cores, Open MPI needs the `--oversubscribe` flag.

Both programs use the same fixed random seed, so they invert the same matrix. For `n ≤ 2000` they also check the answer by computing `max |A·A⁻¹ − I|`, which must be below `1e-6`. At n = 1000 the error is about `9e-15`.

## Project structure

```
├── src/
│   ├── makefile         # Builds both programs into build/
│   ├── sequential.c     # Single-threaded baseline
│   └── parallel.c       # Hybrid MPI + OpenMP version
├── results/
│   ├── sequential_timing.csv
│   └── parallel_timing.csv
├── sequential, parallel # Prebuilt Linux x86-64 binaries
├── Matrix_Inversion-main_Report.pdf
└── Matrix_Inversion-main_Presentation.pptx
```

The [report](Matrix_Inversion-main_Report.pdf) and [slides](Matrix_Inversion-main_Presentation.pptx) cover the theory and design in more depth. Their benchmarks use a different setup (n = 512 to 8192, up to 32 ranks), so their figures differ from the tables above. The raw timings for those runs are not in this repo.

## Limitations and next steps

- **LU is sequential.** Distributing it, for example with a block-cyclic layout as in ScaLAPACK's `pdgetrf`, would raise the speedup limit the most.
- **Every rank stores the full LU matrix**, which is `8n²` bytes (about 200 MB at n = 5000).
- **The loops are not cache-blocked**, so a tuned BLAS/LAPACK library will be much faster.
- **Only well-conditioned matrices are tested.** The generator makes them diagonally dominant, so accuracy on ill-conditioned input is not measured.

## Skills demonstrated

- **Parallel programming:** MPI collectives (`Bcast`, `Gatherv`, `Barrier`), OpenMP dynamic scheduling, hybrid process and thread design
- **Numerical linear algebra:** LU decomposition, partial pivoting, triangular solves, residual checks
- **Performance analysis:** per-phase timing, strong scaling, Amdahl's law, communication overhead
- **C programming:** manual memory management, data layout for contiguous communication

## Authors

- Ziad Elsayed Fouad ([@ziadmohamdd](https://github.com/ziadmohamdd))
- Mohamed Hussien Kamal ([@MoHussein197](https://github.com/MoHussein197))

Forked from [MoHussein197/Matrix_Inversion](https://github.com/MoHussein197/Matrix_Inversion).
