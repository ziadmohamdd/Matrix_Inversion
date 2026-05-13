/*
 * sequential.c — Large-Scale Matrix Inversion via LU Decomposition
 * AID323 Parallel & Distributed Computing — Phase 1: Sequential Baseline
 *
 * Algorithm:
 *   1. Decompose A into L and U with partial pivoting  (O(n^3))
 *   2. For each column of the identity matrix:
 *      a. Forward substitution  -> solve L*y = e_i    (O(n^2))
 *      b. Back substitution     -> solve U*x = y      (O(n^2))
 *   The resulting x columns form A^-1.
 *
 * Compile:  gcc -O2 -Wall -o sequential sequential.c -lm
 * Run:      ./sequential <matrix_size>
 * Example:  ./sequential 1000
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ── helpers ──────────────────────────────────────────────────────────────── */

/* Allocate an n×n matrix as a flat row-major array.
 * Access element (i,j) as  mat[i*n + j]  throughout. */
double *alloc_matrix(int n) {
    double *m = (double *)malloc((size_t)n * n * sizeof(double));
    if (!m) { fprintf(stderr, "malloc failed for %d×%d matrix\n", n, n); exit(1); }
    return m;
}

/* Fill matrix with random values in (0, 1].
 * We add n to the diagonal to make the matrix diagonally dominant
 * (guaranteed invertible — safe for testing). */
void fill_random(double *A, int n) {
    srand(42);                          /* fixed seed -> reproducible results */
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A[i*n + j] = (double)rand() / RAND_MAX;
        }
        A[i*n + i] += n;               /* diagonal dominance */
    }
}

/* Elapsed wall-clock time in seconds using CLOCK_MONOTONIC. */
double elapsed(struct timespec start, struct timespec end) {
    return (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) * 1e-9;
}

/* ── LU decomposition with partial pivoting ───────────────────────────────── */
/*
 * Decomposes A (in-place) into L and U stored in the same array:
 *   - U occupies the upper triangle (including diagonal)
 *   - L occupies the strict lower triangle (diagonal of L is implicitly 1)
 *
 * piv[i] records which row was swapped to position i (the pivot record).
 * Partial pivoting: at each step, swap the current row with the row
 * that has the largest absolute value in the current column.
 * This keeps numbers stable and avoids division by near-zero values.
 *
 * Returns 0 on success, -1 if the matrix is singular.
 */
int lu_decompose(double *A, int *piv, int n) {
    for (int i = 0; i < n; i++) piv[i] = i;

    for (int k = 0; k < n; k++) {

        /* find pivot: max |A[i][k]| for i >= k */
        int    pivot_row = k;
        double pivot_val = fabs(A[k*n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(A[i*n + k]);
            if (v > pivot_val) { pivot_val = v; pivot_row = i; }
        }

        if (pivot_val < 1e-14) {
            fprintf(stderr, "Matrix is singular at column %d\n", k);
            return -1;
        }

        /* swap rows k and pivot_row */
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

        /* eliminate column k below diagonal */
        double diag = A[k*n + k];
        for (int i = k + 1; i < n; i++) {
            double factor  = A[i*n + k] / diag;
            A[i*n + k]     = factor;               /* store L multiplier */
            for (int j = k + 1; j < n; j++) {
                A[i*n + j] -= factor * A[k*n + j]; /* update trailing submatrix */
            }
        }
    }
    return 0;
}

/* ── forward substitution: solve L*y = b ─────────────────────────────────── */
/* L is unit lower-triangular (diagonal = 1, implicit).
 * b is overwritten with the solution y. */
void forward_sub(const double *LU, double *b, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < i; j++) {
            b[i] -= LU[i*n + j] * b[j];
        }
    }
}

/* ── back substitution: solve U*x = y ────────────────────────────────────── */
/* U is upper-triangular.
 * y (in b) is overwritten with the solution x. */
void back_sub(const double *LU, double *b, int n) {
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++) {
            b[i] -= LU[i*n + j] * b[j];
        }
        b[i] /= LU[i*n + i];
    }
}

/* ── compute inverse ──────────────────────────────────────────────────────── */
/*
 * For each column e_i of the identity matrix:
 *   1. Apply pivot permutation -> P*e_i
 *   2. Forward sub  -> solve L*y = P*e_i
 *   3. Back sub     -> solve U*x = y
 *   4. Column x becomes column i of A^-1
 */
void compute_inverse(const double *LU, const int *piv, double *inv, int n) {
    double *col = (double *)malloc(n * sizeof(double));
    if (!col) { fprintf(stderr, "malloc failed for column buffer\n"); exit(1); }

    for (int i = 0; i < n; i++) {
        /* build permuted identity column */
        memset(col, 0, n * sizeof(double));
        for (int k = 0; k < n; k++) {
            if (piv[k] == i) { col[k] = 1.0; break; }
        }

        forward_sub(LU, col, n);
        back_sub(LU, col, n);

        /* store as column i of the inverse */
        for (int k = 0; k < n; k++) {
            inv[k*n + i] = col[k];
        }
    }
    free(col);
}

/* ── validation: max error in A * A_inv - I ──────────────────────────────── */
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

/* ── main ─────────────────────────────────────────────────────────────────── */

int main(int argc, char *argv[]) {

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <matrix_size>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    if (n <= 0) { fprintf(stderr, "Matrix size must be positive\n"); return 1; }

    printf("=== Sequential LU Matrix Inversion ===\n");
    printf("Matrix size : %d x %d\n", n, n);
    printf("Memory      : %.2f MB\n", 2.0 * n * n * sizeof(double) / (1024.0*1024.0));

    /* allocate */
    double *A      = alloc_matrix(n);
    double *A_orig = alloc_matrix(n);
    double *inv    = alloc_matrix(n);
    int    *piv    = (int *)malloc(n * sizeof(int));
    if (!piv) { fprintf(stderr, "malloc failed\n"); return 1; }

    /* fill and keep a copy for verification */
    fill_random(A, n);
    memcpy(A_orig, A, (size_t)n * n * sizeof(double));

    /* ── time LU decomposition ── */
    struct timespec t0, t1, t2;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    if (lu_decompose(A, piv, n) != 0) return 1;

    clock_gettime(CLOCK_MONOTONIC, &t1);

    /* ── time inverse solve ── */
    compute_inverse(A, piv, inv, n);

    clock_gettime(CLOCK_MONOTONIC, &t2);

    double time_lu    = elapsed(t0, t1);
    double time_inv   = elapsed(t1, t2);
    double time_total = elapsed(t0, t2);

    printf("\n--- Timing ---\n");
    printf("LU decomposition  : %.4f s\n", time_lu);
    printf("Inverse solve     : %.4f s\n", time_inv);
    printf("Total             : %.4f s\n", time_total);

    /* verify only for manageable sizes */
    if (n <= 2000) {
        double err = verify(A_orig, inv, n);
        printf("\n--- Verification ---\n");
        printf("Max |A*A_inv - I| : %.2e  %s\n", err,
               err < 1e-6 ? "(PASS)" : "(FAIL)");
    } else {
        printf("\n(Verification skipped for n > 2000)\n");
    }

    /* append timing row to CSV */
    FILE *f = fopen("results/sequential_timing.csv", "a");
    if (f) {
        fseek(f, 0, SEEK_END);
        if (ftell(f) == 0)
            fprintf(f, "n,time_lu,time_inv,time_total\n");
        fprintf(f, "%d,%.6f,%.6f,%.6f\n", n, time_lu, time_inv, time_total);
        fclose(f);
        printf("Timing saved -> results/sequential_timing.csv\n");
    }

    free(A); free(A_orig); free(inv); free(piv);
    return 0;
}