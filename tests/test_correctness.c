#define _POSIX_C_SOURCE 200809L

#include "common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int load_dtdt(const char *path, double **values, size_t *count)
{
    FILE *file = fopen(path, "r");
    char line[512];
    size_t cap = 0;
    size_t n = 0;
    double *data = NULL;

    if (file == NULL) {
        fprintf(stderr, "Error: cannot open '%s'\n", path);
        return -1;
    }

    while (fgets(line, sizeof(line), file) != NULL) {
        size_t index;
        double temperature;
        char dtdt_text[128];
        double dtdt;

        if (line[0] == '#' || line[0] == '\n') {
            continue;
        }
        if (sscanf(line, "%zu %lf %127s", &index, &temperature, dtdt_text) != 3) {
            fprintf(stderr, "Error: malformed result line in '%s': %s", path, line);
            fclose(file);
            free(data);
            return -1;
        }
        if (index != n) {
            fprintf(stderr, "Error: out-of-order index in '%s'\n", path);
            fclose(file);
            free(data);
            return -1;
        }

        if (n == cap) {
            size_t new_cap = cap == 0 ? 1024 : cap * 2;
            double *grown = (double *)realloc(data, new_cap * sizeof(double));
            if (grown == NULL) {
                fclose(file);
                free(data);
                return -1;
            }
            data = grown;
            cap = new_cap;
        }

        if (strcmp(dtdt_text, "nan") == 0 || strcmp(dtdt_text, "NAN") == 0 ||
            strcmp(dtdt_text, "NaN") == 0) {
            dtdt = NAN;
        } else {
            dtdt = strtod(dtdt_text, NULL);
        }
        data[n++] = dtdt;
    }

    fclose(file);
    *values = data;
    *count = n;
    return 0;
}

int main(int argc, char **argv)
{
    double *ref = NULL;
    double *got = NULL;
    size_t nref = 0;
    size_t ngot = 0;
    size_t i;
    size_t mismatches = 0;
    const double abs_tol = 1e-12;
    const double rel_tol = 1e-12;

    if (argc != 3) {
        fprintf(stderr, "Usage: %s reference.txt candidate.txt\n", argv[0]);
        return EXIT_FAILURE;
    }

    if (load_dtdt(argv[1], &ref, &nref) != 0 || load_dtdt(argv[2], &got, &ngot) != 0) {
        free(ref);
        free(got);
        return EXIT_FAILURE;
    }

    if (nref != ngot) {
        fprintf(stderr, "FAIL: length mismatch (%zu vs %zu)\n", nref, ngot);
        free(ref);
        free(got);
        return EXIT_FAILURE;
    }

    if (nref < 3) {
        fprintf(stderr, "FAIL: result length %zu is too small\n", nref);
        free(ref);
        free(got);
        return EXIT_FAILURE;
    }

    if (!isnan(ref[0]) || !isnan(ref[nref - 1]) || !isnan(got[0]) || !isnan(got[ngot - 1])) {
        fprintf(stderr, "FAIL: first/last results must be NAN\n");
        free(ref);
        free(got);
        return EXIT_FAILURE;
    }

    for (i = 0; i < nref; ++i) {
        if (!almost_equal(ref[i], got[i], abs_tol, rel_tol)) {
            if (mismatches < 8) {
                fprintf(stderr, "Mismatch at %zu: ref=%.17g cand=%.17g\n", i, ref[i], got[i]);
            }
            mismatches++;
        }
    }

    free(ref);
    free(got);

    if (mismatches != 0) {
        fprintf(stderr, "FAIL: %zu mismatched values\n", mismatches);
        return EXIT_FAILURE;
    }

    printf("PASS: %s matches %s (%zu values)\n", argv[2], argv[1], nref);
    return EXIT_SUCCESS;
}
