/* Sequential simulation on a regular grid with conditioning data, after GSLIB (Deutsch and Journel, 1998).

   Random path on multiple grids (every 8th, 4th, 2nd and 1st node), spiral search for the nmax nearest nodes with a
   value (data or simulated), simple kriging, exponential correlogram (practical range) with nugget.

   mode 0   Gaussian simulation of normal scores (SGS)
   mode 1   indicator simulation (SIS) of an indicator minus its mean p
   mode 2   Gaussian cosimulation with a collocated secondary normal score, Markov model 1, correlation rho

   mask     1: node is simulated
   done     1: node has a value (conditioning data) at the start; 1 for all simulated nodes at the end
   value    values of the data at the start; the realization at the end
   Returns 0, or 1 if the memory is not sufficient. */
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#define MAX_NEIGHBOURS 63
#define LEVELS 4

typedef struct { int x, y, z; float h; } Offset;
typedef struct { double dx, dz, range_h, range_v, nugget; } Model;

/* random numbers: xorshift generator */
static double uniform(unsigned long long *state)
{
    unsigned long long s = *state;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    *state = s;
    return (s >> 11) * (1.0 / 9007199254740992.0);
}

static double normal(unsigned long long *state)
{
    double a = uniform(state), b = uniform(state);
    return sqrt(-2 * log(a + 1e-300)) * cos(6.283185307179586 * b);
}

/* distance between two nodes, x, y and z cells apart, scaled by the ranges, and the correlation at this distance */
static double scaled_distance(const Model *g, int x, int y, int z)
{
    return sqrt(pow(z * g->dz / g->range_v, 2) + pow(y * g->dx / g->range_h, 2) + pow(x * g->dx / g->range_h, 2));
}

static double correlation(const Model *g, int x, int y, int z)
{
    return (1 - g->nugget) * exp(-3 * scaled_distance(g, x, y, z));
}

static int by_distance(const void *a, const void *b)
{
    float d = ((const Offset *)a)->h - ((const Offset *)b)->h;
    return d < 0 ? -1 : d > 0;
}

int simulate(int nx, int ny, int nz, double dx, double dz, double range_h, double range_v, double nugget, int nmax,
             int mode, double p, double rho, long long seed, const unsigned char *mask, const float *secondary,
             unsigned char *done, float *value)
{
    const Model g = {dx, dz, range_h, range_v, nugget};
    unsigned long long state = 88172645463325252ULL + (unsigned long long)seed * 7919;
    ptrdiff_t n = (ptrdiff_t)nx * ny * nz, n_offsets = 0;
    if (nmax > MAX_NEIGHBOURS) nmax = MAX_NEIGHBOURS;

    /* offsets within the range, sorted by scaled distance */
    int rx = fmin(range_h / dx, nx - 1), ry = fmin(range_h / dx, ny - 1), rz = fmin(range_v / dz, nz - 1);
    Offset *offset = malloc(sizeof(Offset) * (2 * (size_t)rx + 1) * (2 * (size_t)ry + 1) * (2 * (size_t)rz + 1));
    ptrdiff_t *path = malloc(sizeof(ptrdiff_t) * (size_t)n);
    if (!offset || !path) {
        free(offset);
        free(path);
        return 1;
    }
    for (int z = -rz; z <= rz; z++)
        for (int y = -ry; y <= ry; y++)
            for (int x = -rx; x <= rx; x++) {
                double h = scaled_distance(&g, x, y, z);
                if (h > 0 && h <= 1) offset[n_offsets++] = (Offset){x, y, z, (float)h};
            }
    qsort(offset, n_offsets, sizeof(Offset), by_distance);

    for (int level = LEVELS - 1; level >= 0; level--) {
        /* nodes of this grid in random order */
        int step = 1 << level;
        ptrdiff_t n_path = 0;
        for (int z = 0; z < nz; z += step)
            for (int y = 0; y < ny; y += step)
                for (int x = 0; x < nx; x += step) {
                    ptrdiff_t i = ((ptrdiff_t)z * ny + y) * nx + x;
                    if (mask[i] && !done[i]) path[n_path++] = i;
                }
        for (ptrdiff_t i = n_path - 1; i > 0; i--) {
            ptrdiff_t j = uniform(&state) * (i + 1), swap = path[i];
            path[i] = path[j];
            path[j] = swap;
        }

        for (ptrdiff_t q = 0; q < n_path; q++) {
            ptrdiff_t i = path[q];
            int x = i % nx, y = (i / nx) % ny, z = i / ((ptrdiff_t)nx * ny);
            int X[MAX_NEIGHBOURS][3], m = 0;
            double v[MAX_NEIGHBOURS + 1];
            for (ptrdiff_t j = 0; j < n_offsets && m < nmax; j++) {
                int a = x + offset[j].x, b = y + offset[j].y, c = z + offset[j].z;
                if (a < 0 || b < 0 || c < 0 || a >= nx || b >= ny || c >= nz) continue;
                ptrdiff_t k = ((ptrdiff_t)c * ny + b) * nx + a;
                if (!done[k]) continue;
                X[m][0] = a;
                X[m][1] = b;
                X[m][2] = c;
                v[m++] = value[k];
            }

            /* simple kriging system; in mode 2 with the collocated secondary value as last datum */
            int M = mode == 2 ? m + 1 : m;
            double A[MAX_NEIGHBOURS + 1][MAX_NEIGHBOURS + 2], right[MAX_NEIGHBOURS + 1], weight[MAX_NEIGHBOURS + 1];
            for (int a = 0; a < m; a++) {
                for (int b = 0; b < m; b++)
                    A[a][b] = a == b ? 1 : correlation(&g, X[a][0] - X[b][0], X[a][1] - X[b][1], X[a][2] - X[b][2]);
                double c = correlation(&g, X[a][0] - x, X[a][1] - y, X[a][2] - z);
                if (mode == 2) A[a][m] = A[m][a] = rho * c;
                A[a][M] = c;
            }
            if (mode == 2) {
                A[m][m] = 1;
                A[m][M] = rho;
                v[m] = secondary[i];
            }
            for (int a = 0; a < M; a++) right[a] = A[a][M];
            for (int a = 0; a < M; a++)
                for (int b = a + 1; b < M; b++) {
                    double t = A[b][a] / A[a][a];
                    for (int c = a; c <= M; c++) A[b][c] -= t * A[a][c];
                }
            double mean = 0, variance = 1;
            for (int a = M - 1; a >= 0; a--) {
                double t = A[a][M];
                for (int b = a + 1; b < M; b++) t -= A[a][b] * weight[b];
                weight[a] = t / A[a][a];
                mean += weight[a] * v[a];
                variance -= weight[a] * right[a];
            }

            if (mode == 1) {
                double P = fmin(fmax(p + mean, 0), 1);
                value[i] = (uniform(&state) < P ? 1 : 0) - p;
            } else {
                value[i] = mean + sqrt(fmax(variance, 0)) * normal(&state);
            }
            done[i] = 1;
        }
    }
    free(offset);
    free(path);
    return 0;
}
