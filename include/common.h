#ifndef COMMON_H
#define COMMON_H

#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TIME_STEP_HOURS 1.0
#define DEFAULT_DATASET "datasets/cairo_weather.csv"
#define MIN_OBSERVATIONS 3
#define PREVIEW_COUNT 8
#define DEFAULT_CUDA_BLOCK_SIZE 256
#define DEFAULT_GPU_FRACTION 0.50
#define MAX_PATH_LEN 512
#define MAX_CSV_ELEMENTS 2000000UL
#define SYNTHETIC_TEMP_MIN_C 15.0
#define SYNTHETIC_TEMP_MAX_C 35.0
#define DEFAULT_RANDOM_SEED 42ULL
#define RANDOM_SEED_ENV "HPC_RANDOM_SEED"

typedef struct {
    size_t max_elements;      /* 0 => process the entire cleaned dataset */
    const char *dataset_path;
    const char *output_path;  /* optional full-result dump for validation */
    int cuda_block_size;
    double gpu_fraction;
    unsigned long long random_seed;
    int help;
} AppConfig;

void app_config_init(AppConfig *cfg);
void app_config_print_usage(const char *program, const char *extra_help);
int app_config_parse(int argc, char **argv, AppConfig *cfg,
                     const char *program, const char *extra_help);

void *xmalloc(size_t nbytes);
void *xcalloc(size_t count, size_t nbytes);
void xfree(void *ptr);

void die(const char *fmt, ...);
int parse_positive_size(const char *text, size_t *out);
int parse_positive_int(const char *text, int *out);
int parse_fraction(const char *text, double *out);
int parse_seed(const char *text, unsigned long long *out);

double monotonic_seconds(void);
double seconds_to_ms(double seconds);

int almost_equal(double a, double b, double abs_tol, double rel_tol);
int is_nan_value(double value);

#ifdef __cplusplus
}
#endif

#endif /* COMMON_H */
