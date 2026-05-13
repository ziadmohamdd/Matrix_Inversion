/*
 * parallel.c — Large-Scale Matrix Inversion via LU Decomposition
 * AID323 Parallel & Distributed Computing — Phase 2: Hybrid MPI + OpenMP
 *
 * Strategy:
 *   Rank 0  : fills matrix, runs LU decomposition (sequential, O(n^3))
 *   All ranks: receive full LU + piv via MPI_Bcast
 *   Each rank: solves its assigned column slice of A^-1 in parallel with OpenMP
 *   Rank 0  : collects all column slices via MPI_Gather, assembles full A^-1
 *
 * Why this works:
 *   Each column of A^-1 is solved independently (only needs LU and piv).
 *   Zero inter-process communication during the solve phase.
 *   MPI splits columns across nodes; OpenMP splits within each node.
 *
 * Compile:
 *   mpicc -O2 -fopenmp -Wall -o parallel parallel.c -lm
 *
 * Run (4 MPI processes, let OpenMP use all cores):
 *   mpirun -np 4 ./parallel <matrix_size>
 *
 * Run (4 MPI processes, 2 OpenMP threads each):
 *   OMP_NUM_THREADS=2 mpirun -np 4 ./parallel <matrix_size>
 *
 * Example:
 *   mpirun -np 4 ./parallel 1000
 */

#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ── helpers ──────────────────────────────────────────────────────────────── */

double *alloc_matrix(int n) {
    double *m = (double *)malloc((size_t)n * n * sizeof(double));
    if (!m) { fprintf(stderr, "malloc failed for %d×%d matrix\n", n, n); exit(1); }
    return m;
}

/* Same fill as sequential.c — fixed seed guarantees identical matrices. */
void fill_random(double *A, int n) {
    srand(42);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            A[i*n + j] = (double)rand() / RAND_MAX;
        A[i*n + i] += n;   /* diagonal dominance -> guaranteed invertible */
    }
}

/* ── LU decomposition with partial pivoting (identical to sequential) ─────── */
/*
 * Run only on rank 0. Result (in-place LU + piv) is then broadcast.
 * Returns 0 on success, -1 if singular.
 */
int lu_decompose(double *A, int *piv, int n) {
    for (int i = 0; i < n; i++) piv[i] = i;

    for (int k = 0; k < n; k++) {

        /* find pivot row */
        int    pivot_row = k;
        double pivot_val = fabs(A[k*n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(A[i*n + k]);
            if (v > pivot_val) { pivot_val = v; pivot_row = i; }
        }

        if (pivot_val < 1e-14) {
            fprintf(stderr, "Singular matrix at column %d\n", k);
            return -1;
        }

        /* swap rows */
        if (pivot_row != k) {
            for (int j = 0; j < n; j++) {
                double tmp         = A[k*n + j];
                A[k*n + j]         = A[pivot_row*n + j];
                A[pivot_row*n + j] = tmp;
            }
            int tmp_p      = piv[k];
            piv[k]         = piv[pivot_row];
            piv[pivot_row] = tmp_p;
        }

        /* eliminate below diagonal */
        double diag = A[k*n + k];
        for (int i = k + 1; i < n; i++) {
            double factor  = A[i*n + k] / diag;
            A[i*n + k]     = factor;
            for (int j = k + 1; j < n; j++)
                A[i*n + j] -= factor * A[k*n + j];
        }
    }
    return 0;
}

/* ── substitution solvers (same as sequential) ────────────────────────────── */

void forward_sub(const double *LU, double *b, int n) {
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++)
            b[i] -= LU[i*n + j] * b[j];
}

void back_sub(const double *LU, double *b, int n) {
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++)
            b[i] -= LU[i*n + j] * b[j];
        b[i] /= LU[i*n + i];
    }
}

/* ── solve a slice of columns — this is the parallel hot path ─────────────── */
/*
 * Each MPI rank calls this for its own column range [col_start, col_end).
 * OpenMP parallelises across columns inside that range.
 *
 * local_inv layout: COLUMN-FIRST
 *   local_inv[local_col * n + row]
 *
 * Why column-first?
 *   Each solved column is a contiguous n-element vector. Storing it at
 *   local_col * n + 0..n-1 keeps it contiguous in memory, which makes
 *   MPI_Gatherv simple: rank r sends n * local_cols contiguous doubles,
 *   and rank 0 receives them at offset col_start * n in a flat buffer.
 *   After gathering we do one explicit reorder into row-major full_inv.
 */
void solve_column_slice(const double *LU, const int *piv,
                        double *local_inv,
                        int n, int col_start, int col_end) {

    #pragma omp parallel for schedule(dynamic, 4)
    for (int col = col_start; col < col_end; col++) {
        double *tmp = (double *)malloc(n * sizeof(double));
        if (!tmp) { fprintf(stderr, "malloc failed in OMP thread\n"); exit(1); }

        /* build the permuted identity column for column 'col' */
        memset(tmp, 0, n * sizeof(double));
        for (int k = 0; k < n; k++) {
            if (piv[k] == col) { tmp[k] = 1.0; break; }
        }

        /* solve L*y = P*e_col  (forward) */
        forward_sub(LU, tmp, n);

        /* solve U*x = y  (back) */
        back_sub(LU, tmp, n);

        /* store column-first: all rows of this column are contiguous */
        int local_idx = col - col_start;
        for (int row = 0; row < n; row++)
            local_inv[local_idx * n + row] = tmp[row];

        free(tmp);
    }
}

/* ── verification (rank 0 only, small n) ─────────────────────────────────── */

double verify(const double *A_orig, const double *inv, int n) {
    double max_err = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++) sum += A_orig[i*n + k] * inv[k*n + j];
            double err = fabs(sum - (i == j ? 1.0 : 0.0));
            if (err > max_err) max_err = err;
        }
    }
    return max_err;
}

/* ── column slice layout helpers ─────────────────────────────────────────── */
/*
 * Divides n columns across p ranks as evenly as possible.
 * Remainder columns (n % p of them) go one-each to the first ranks.
 *
 *   col_start(rank) = rank * base + min(rank, remainder)
 *   col_count(rank) = base + (rank < remainder ? 1 : 0)
 */
int col_start_for(int rank, int n, int p) {
    int base = n / p, rem = n % p;
    return rank * base + (rank < rem ? rank : rem);
}

int col_count_for(int rank, int n, int p) {
    int base = n / p, rem = n % p;
    return base + (rank < rem ? 1 : 0);
}

/* ── main ─────────────────────────────────────────────────────────────────── */

int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);

    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (argc < 2) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s <matrix_size>\n", argv[0]);
        MPI_Finalize();
        return 1;
    }

    int n = atoi(argv[1]);
    if (n <= 0) {
        if (rank == 0) fprintf(stderr, "Matrix size must be positive\n");
        MPI_Finalize();
        return 1;
    }

    /* ── work out this rank's column assignment ── */
    int my_col_start = col_start_for(rank, n, nprocs);
    int my_col_count = col_count_for(rank, n, nprocs);
    int my_col_end   = my_col_start + my_col_count;

    /* ── rank 0: print header ── */
    if (rank == 0) {
        printf("=== Hybrid MPI + OpenMP Matrix Inversion ===\n");
        printf("Matrix size  : %d x %d\n", n, n);
        printf("MPI ranks    : %d\n", nprocs);
        printf("OMP threads  : %d (per rank)\n", omp_get_max_threads());
        printf("Memory/rank  : %.2f MB (LU) + %.2f MB (slice)\n",
               (double)n*n*sizeof(double)/(1024*1024),
               (double)n*my_col_count*sizeof(double)/(1024*1024));
    }

    /* ── allocate LU matrix on every rank ── */
    double *LU  = alloc_matrix(n);
    int    *piv = (int *)malloc(n * sizeof(int));
    if (!piv) { fprintf(stderr, "[rank %d] malloc piv failed\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }

    /* ── rank 0: fill matrix and run LU decomposition ── */
    double *A_orig = NULL;   /* kept on rank 0 for verification */

    double t_lu_start = MPI_Wtime();

    if (rank == 0) {
        A_orig = alloc_matrix(n);
        fill_random(LU, n);
        memcpy(A_orig, LU, (size_t)n * n * sizeof(double));

        if (lu_decompose(LU, piv, n) != 0) {
            fprintf(stderr, "LU decomposition failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    double t_lu_end = MPI_Wtime();

    /* ── broadcast LU and piv to all ranks ── */
    /*
     * Every rank needs the full LU factorisation to solve its columns.
     * MPI_Bcast sends from rank 0 to all others in one call.
     */
    double t_bcast_start = MPI_Wtime();
    MPI_Bcast(LU,  (size_t)n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(piv, n,             MPI_INT,    0, MPI_COMM_WORLD);
    double t_bcast_end = MPI_Wtime();

    /* ── each rank solves its column slice in parallel (OpenMP) ── */
    /*
     * local_inv[row * my_col_count + local_col] = A^-1[row][my_col_start + local_col]
     */
    double *local_inv = (double *)malloc((size_t)n * my_col_count * sizeof(double));
    if (!local_inv) {
        fprintf(stderr, "[rank %d] malloc local_inv failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Barrier(MPI_COMM_WORLD);   /* sync before timing the solve */
    double t_solve_start = MPI_Wtime();

    solve_column_slice(LU, piv, local_inv, n, my_col_start, my_col_end);

    MPI_Barrier(MPI_COMM_WORLD);   /* sync after solve — measure wall time */
    double t_solve_end = MPI_Wtime();

    /* ── gather all slices back to rank 0 ── */
    /*
     * local_inv is column-first: local_inv[local_col * n + row]
     * Gather into flat column-first buffer on rank 0, then reorder.
     *
     * recvcounts[r] = col_count_for(r) * n
     * displs[r]     = col_start_for(r) * n
     */
    double *gather_buf = NULL;
    double *full_inv   = NULL;
    int    *recvcounts = NULL;
    int    *displs     = NULL;

    if (rank == 0) {
        gather_buf = (double *)malloc((size_t)n * n * sizeof(double));
        full_inv   = alloc_matrix(n);
        recvcounts = (int *)malloc(nprocs * sizeof(int));
        displs     = (int *)malloc(nprocs * sizeof(int));
        for (int r = 0; r < nprocs; r++) {
            recvcounts[r] = col_count_for(r, n, nprocs) * n;
            displs[r]     = col_start_for(r, n, nprocs) * n;
        }
    }

    double t_gather_start = MPI_Wtime();

    MPI_Gatherv(
        local_inv,  my_col_count * n, MPI_DOUBLE,
        gather_buf, recvcounts, displs, MPI_DOUBLE,
        0, MPI_COMM_WORLD
    );

    double t_gather_end = MPI_Wtime();

    /* reorder: col-first gather_buf -> row-major full_inv */
    if (rank == 0) {
        for (int col = 0; col < n; col++)
            for (int row = 0; row < n; row++)
                full_inv[row * n + col] = gather_buf[col * n + row];
        free(gather_buf);
    }

    /* ── rank 0: report timings ── */
    if (rank == 0) {
        double time_lu     = t_lu_end     - t_lu_start;
        double time_bcast  = t_bcast_end  - t_bcast_start;
        double time_solve  = t_solve_end  - t_solve_start;
        double time_gather = t_gather_end - t_gather_start;
        double time_total  = t_gather_end - t_lu_start;

        printf("\n--- Timing ---\n");
        printf("LU decomposition  : %.4f s  (rank 0, sequential)\n", time_lu);
        printf("MPI_Bcast         : %.4f s  (communication overhead)\n", time_bcast);
        printf("Parallel solve    : %.4f s  (all ranks + OpenMP)\n", time_solve);
        printf("MPI_Gather        : %.4f s  (communication overhead)\n", time_gather);
        printf("Total             : %.4f s\n", time_total);
        printf("Comm overhead     : %.4f s  (%.1f%% of total)\n",
               time_bcast + time_gather,
               100.0 * (time_bcast + time_gather) / time_total);

        /* ── verify ── */
        if (n <= 2000) {
            printf("\n--- Verification ---\n");
            double err = verify(A_orig, full_inv, n);
            printf("Max |A*A_inv - I| : %.2e  %s\n", err,
                   err < 1e-6 ? "(PASS)" : "(FAIL)");
        } else {
            printf("\n(Verification skipped for n > 2000)\n");
        }

        /* ── save timing CSV ── */
        FILE *fp = fopen("results/parallel_timing.csv", "a");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            if (ftell(fp) == 0)
                fprintf(fp, "n,nprocs,omp_threads,time_lu,time_bcast,"
                            "time_solve,time_gather,time_total\n");
            fprintf(fp, "%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    n, nprocs, omp_get_max_threads(),
                    time_lu, time_bcast, time_solve, time_gather, time_total);
            fclose(fp);
            printf("Timing saved -> results/parallel_timing.csv\n");
        }

        free(A_orig);
        free(full_inv);
        free(recvcounts);
        free(displs);
        /* gather_buf already freed after reorder above */
    }

    free(LU);
    free(piv);
    free(local_inv);

    MPI_Finalize();
    return 0;
}