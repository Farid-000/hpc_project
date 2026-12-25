#define _POSIX_C_SOURCE 200809L

#include "common.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static unsigned long long default_random_seed(void)
{
    const char *env = getenv(RANDOM_SEED_ENV);
    unsigned long long seed = DEFAULT_RANDOM_SEED;

    if (env != NULL && env[0] != '\0') {
        if (parse_seed(env, &seed) != 0) {
            die("Environment variable %s must be an unsigned integer, got '%s'.",
                RANDOM_SEED_ENV, env);
        }
    }
    return seed;
}

void app_config_init(AppConfig *cfg)
{
    cfg->max_elements = 0;
    cfg->dataset_path = DEFAULT_DATASET;
    cfg->output_path = NULL;
    cfg->cuda_block_size = DEFAULT_CUDA_BLOCK_SIZE;
    cfg->gpu_fraction = DEFAULT_GPU_FRACTION;
    cfg->random_seed = default_random_seed();
    cfg->help = 0;
}

void app_config_print_usage(const char *program, const char *extra_help)
{
    fprintf(stderr,
            "Usage: %s [N] [dataset.csv] [options]\n"
            "  N            Number of valid temperature observations (optional).\n"
            "               If omitted, the entire cleaned dataset is processed.\n"
            "               If N is %lu or less, temperatures are read from the CSV.\n"
            "               If N exceeds %lu, N synthetic temperatures in [%.0f, %.0f] C\n"
            "               are generated and the CSV files are not read.\n"
            "  dataset.csv  Input CSV path (optional). Default: %s\n"
            "               Ignored when N exceeds %lu.\n"
            "Options:\n"
            "  --output PATH         Write the full result table for validation.\n"
            "  --block-size B        CUDA threads per block (CUDA / hybrid).\n"
            "  --gpu-fraction F      Fraction of each MPI chunk assigned to the GPU.\n"
            "  --seed S              Unsigned seed for synthetic generation (default %llu).\n"
            "                        Also configurable with %s.\n"
            "  -h, --help            Show this help message.\n",
            program,
            (unsigned long)MAX_CSV_ELEMENTS,
            (unsigned long)MAX_CSV_ELEMENTS,
            SYNTHETIC_TEMP_MIN_C, SYNTHETIC_TEMP_MAX_C,
            DEFAULT_DATASET,
            (unsigned long)MAX_CSV_ELEMENTS,
            DEFAULT_RANDOM_SEED,
            RANDOM_SEED_ENV);
    if (extra_help != NULL && extra_help[0] != '\0') {
        fprintf(stderr, "%s\n", extra_help);
    }
}

int parse_positive_size(const char *text, size_t *out)
{
    char *end = NULL;
    unsigned long long value;

    if (text == NULL || text[0] == '\0' || text[0] == '-') {
        return -1;
    }

    errno = 0;
    value = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value == 0ULL) {
        return -1;
    }

    *out = (size_t)value;
    return 0;
}

int parse_seed(const char *text, unsigned long long *out)
{
    char *end = NULL;
    unsigned long long value;

    if (text == NULL || text[0] == '\0' || text[0] == '-') {
        return -1;
    }

    errno = 0;
    value = strtoull(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0') {
        return -1;
    }

    *out = value;
    return 0;
}

int parse_positive_int(const char *text, int *out)
{
    size_t value = 0;
    if (parse_positive_size(text, &value) != 0 || value > 2147483647ULL) {
        return -1;
    }
    *out = (int)value;
    return 0;
}

int parse_fraction(const char *text, double *out)
{
    char *end = NULL;
    double value;

    if (text == NULL || text[0] == '\0') {
        return -1;
    }

    errno = 0;
    value = strtod(text, &end);
    if (errno != 0 || end == text || *end != '\0' || !isfinite(value)) {
        return -1;
    }
    if (value < 0.0 || value > 1.0) {
        return -1;
    }

    *out = value;
    return 0;
}

static int looks_like_option(const char *text)
{
    return text != NULL && text[0] == '-';
}

static int looks_like_dataset_path(const char *text)
{
    if (text == NULL || text[0] == '\0') {
        return 0;
    }
    return strchr(text, '/') != NULL || strstr(text, ".csv") != NULL;
}

int app_config_parse(int argc, char **argv, AppConfig *cfg,
                     const char *program, const char *extra_help)
{
    int positional = 0;
    int i;

    app_config_init(cfg);

    for (i = 1; i < argc; ++i) {
        const char *arg = argv[i];

        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            cfg->help = 1;
            app_config_print_usage(program, extra_help);
            return 0;
        }

        if (strcmp(arg, "--output") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --output requires a file path.\n");
                return -1;
            }
            cfg->output_path = argv[++i];
            continue;
        }

        if (strcmp(arg, "--block-size") == 0) {
            if (i + 1 >= argc || parse_positive_int(argv[i + 1], &cfg->cuda_block_size) != 0) {
                fprintf(stderr, "Error: --block-size requires a positive integer.\n");
                return -1;
            }
            ++i;
            continue;
        }

        if (strcmp(arg, "--gpu-fraction") == 0) {
            if (i + 1 >= argc || parse_fraction(argv[i + 1], &cfg->gpu_fraction) != 0) {
                fprintf(stderr, "Error: --gpu-fraction requires a value in [0, 1].\n");
                return -1;
            }
            ++i;
            continue;
        }

        if (strcmp(arg, "--seed") == 0) {
            if (i + 1 >= argc || parse_seed(argv[i + 1], &cfg->random_seed) != 0) {
                fprintf(stderr, "Error: --seed requires an unsigned integer.\n");
                return -1;
            }
            ++i;
            continue;
        }

        if (looks_like_option(arg)) {
            fprintf(stderr, "Error: unknown option '%s'.\n", arg);
            app_config_print_usage(program, extra_help);
            return -1;
        }

        if (positional == 0) {
            if (parse_positive_size(arg, &cfg->max_elements) == 0) {
                positional = 1;
                continue;
            }
            /* Allow "prog dataset.csv" so N can be omitted while still selecting a file. */
            if (looks_like_dataset_path(arg)) {
                cfg->dataset_path = arg;
                positional = 2;
                continue;
            }
            fprintf(stderr,
                    "Error: N must be a positive integer, got '%s'.\n", arg);
            return -1;
        }

        if (positional == 1) {
            cfg->dataset_path = arg;
            positional = 2;
            continue;
        }

        /* Extra positional integers configure implementation-specific knobs. */
        if (positional == 2) {
            int block = 0;
            double fraction = 0.0;
            if (parse_positive_int(arg, &block) == 0) {
                cfg->cuda_block_size = block;
                positional = 3;
                continue;
            }
            if (parse_fraction(arg, &fraction) == 0) {
                cfg->gpu_fraction = fraction;
                positional = 3;
                continue;
            }
        }

        fprintf(stderr, "Error: unexpected argument '%s'.\n", arg);
        app_config_print_usage(program, extra_help);
        return -1;
    }

    if (cfg->cuda_block_size < 32 || cfg->cuda_block_size > 1024) {
        fprintf(stderr, "Error: CUDA block size must be between 32 and 1024.\n");
        return -1;
    }

    return 0;
}

void *xmalloc(size_t nbytes)
{
    void *ptr;

    if (nbytes == 0) {
        nbytes = 1;
    }

    ptr = malloc(nbytes);
    if (ptr == NULL) {
        die("Memory allocation failed for %zu bytes.", nbytes);
    }
    return ptr;
}

void *xcalloc(size_t count, size_t nbytes)
{
    void *ptr;

    if (count == 0 || nbytes == 0) {
        count = 1;
        nbytes = 1;
    }

    ptr = calloc(count, nbytes);
    if (ptr == NULL) {
        die("Memory allocation failed for %zu elements of %zu bytes.", count, nbytes);
    }
    return ptr;
}

void xfree(void *ptr)
{
    free(ptr);
}

void die(const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "Error: ");
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
    exit(EXIT_FAILURE);
}

double monotonic_seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        die("clock_gettime(CLOCK_MONOTONIC) failed.");
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

double seconds_to_ms(double seconds)
{
    return seconds * 1000.0;
}

int is_nan_value(double value)
{
    return isnan(value) ? 1 : 0;
}

int almost_equal(double a, double b, double abs_tol, double rel_tol)
{
    double diff;
    double scale;

    if (isnan(a) || isnan(b)) {
        return isnan(a) && isnan(b);
    }
    if (isinf(a) || isinf(b)) {
        return a == b;
    }

    diff = fabs(a - b);
    if (diff <= abs_tol) {
        return 1;
    }

    scale = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    return diff <= rel_tol * scale;
}
