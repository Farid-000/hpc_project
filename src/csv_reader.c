#define _POSIX_C_SOURCE 200809L

#include "csv_reader.h"
#include "common.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CSV_LINE_MAX 4096
#define CSV_MAX_FIELDS 32
#define CSV_GROWTH 4096

static void trim_inplace(char *text)
{
    char *start = text;
    char *end;

    while (*start != '\0' && isspace((unsigned char)*start)) {
        ++start;
    }
    if (start != text) {
        memmove(text, start, strlen(start) + 1);
    }

    end = text + strlen(text);
    while (end > text && isspace((unsigned char)end[-1])) {
        --end;
    }
    *end = '\0';
}

static int split_csv_line(char *line, char **fields, int max_fields)
{
    int count = 0;
    char *cursor = line;

    while (count < max_fields) {
        fields[count++] = cursor;
        while (*cursor != '\0' && *cursor != ',') {
            ++cursor;
        }
        if (*cursor == '\0') {
            break;
        }
        *cursor = '\0';
        ++cursor;
        if (*cursor == '\0') {
            /* Trailing comma produces one extra empty field. */
            if (count < max_fields) {
                fields[count++] = cursor;
            }
            break;
        }
    }

    for (int i = 0; i < count; ++i) {
        trim_inplace(fields[i]);
        if (fields[i][0] == '"' ) {
            size_t len = strlen(fields[i]);
            if (len >= 2 && fields[i][len - 1] == '"') {
                fields[i][len - 1] = '\0';
                memmove(fields[i], fields[i] + 1, len - 1);
            }
        }
    }
    return count;
}

static int ascii_contains_ci(const char *haystack, const char *needle)
{
    size_t nlen;
    size_t hlen;
    size_t i;

    if (haystack == NULL || needle == NULL) {
        return 0;
    }

    nlen = strlen(needle);
    hlen = strlen(haystack);
    if (nlen == 0 || hlen < nlen) {
        return 0;
    }

    for (i = 0; i + nlen <= hlen; ++i) {
        size_t j = 0;
        while (j < nlen &&
               tolower((unsigned char)haystack[i + j]) ==
               tolower((unsigned char)needle[j])) {
            ++j;
        }
        if (j == nlen) {
            return 1;
        }
    }
    return 0;
}

static int field_is_numeric(const char *text, double *value)
{
    char *end = NULL;
    double parsed;

    if (text == NULL || text[0] == '\0') {
        return 0;
    }

    errno = 0;
    parsed = strtod(text, &end);
    if (end == text || errno == ERANGE) {
        return 0;
    }
    while (*end != '\0' && isspace((unsigned char)*end)) {
        ++end;
    }
    if (*end != '\0' || !isfinite(parsed)) {
        return 0;
    }
    if (value != NULL) {
        *value = parsed;
    }
    return 1;
}

static int field_is_timestamp(const char *text)
{
    /* Accept ISO-like stamps such as 1940-01-01T00:00 or 1940-01-01 00:00. */
    if (text == NULL || strlen(text) < 10) {
        return 0;
    }
    return isdigit((unsigned char)text[0]) &&
           isdigit((unsigned char)text[1]) &&
           isdigit((unsigned char)text[2]) &&
           isdigit((unsigned char)text[3]) &&
           text[4] == '-' &&
           isdigit((unsigned char)text[5]) &&
           isdigit((unsigned char)text[6]) &&
           text[7] == '-' &&
           isdigit((unsigned char)text[8]) &&
           isdigit((unsigned char)text[9]);
}

static int row_is_empty(char **fields, int nfields)
{
    int i;
    if (nfields <= 0) {
        return 1;
    }
    for (i = 0; i < nfields; ++i) {
        if (fields[i][0] != '\0') {
            return 0;
        }
    }
    return 1;
}

static int row_looks_like_header_or_meta(char **fields, int nfields)
{
    int i;
    int has_timestamp = 0;
    int has_numeric_temp_candidate = 0;

    for (i = 0; i < nfields; ++i) {
        if (ascii_contains_ci(fields[i], "temperature") ||
            ascii_contains_ci(fields[i], "temp") ||
            ascii_contains_ci(fields[i], "latitude") ||
            ascii_contains_ci(fields[i], "longitude") ||
            ascii_contains_ci(fields[i], "elevation") ||
            ascii_contains_ci(fields[i], "timezone") ||
            ascii_contains_ci(fields[i], "utc_offset")) {
            return 1;
        }
        if (field_is_timestamp(fields[i])) {
            has_timestamp = 1;
        }
    }

    if (has_timestamp) {
        return 0;
    }

    /* A metadata value row such as "30.05,31.29,28,0,GMT,GMT" has numbers
     * but no timestamp and no city/time pairing used by the weather tables. */
    for (i = 0; i < nfields; ++i) {
        if (field_is_numeric(fields[i], NULL)) {
            has_numeric_temp_candidate = 1;
            break;
        }
    }

    if (!has_timestamp && has_numeric_temp_candidate && nfields >= 3) {
        return 1;
    }

    /* Header rows whose fields are purely descriptive text. */
    if (!has_timestamp) {
        int alpha_fields = 0;
        for (i = 0; i < nfields; ++i) {
            if (fields[i][0] != '\0' && !field_is_numeric(fields[i], NULL)) {
                ++alpha_fields;
            }
        }
        if (alpha_fields == nfields && nfields > 0) {
            return 1;
        }
    }

    return 0;
}

static void identify_columns_from_header(char **fields, int nfields,
                                         int *temp_col, int *time_col)
{
    int i;
    for (i = 0; i < nfields; ++i) {
        if (*temp_col < 0 &&
            (ascii_contains_ci(fields[i], "temperature") ||
             ascii_contains_ci(fields[i], "temp"))) {
            *temp_col = i;
        }
        if (*time_col < 0 &&
            (ascii_contains_ci(fields[i], "time") ||
             ascii_contains_ci(fields[i], "date"))) {
            *time_col = i;
        }
    }
}

static int infer_columns_from_data_row(char **fields, int nfields,
                                       int *temp_col, int *time_col)
{
    int i;
    int timestamp = -1;

    for (i = 0; i < nfields; ++i) {
        if (field_is_timestamp(fields[i])) {
            timestamp = i;
            break;
        }
    }

    if (timestamp >= 0) {
        *time_col = timestamp;
        if (*temp_col < 0) {
            for (i = timestamp + 1; i < nfields; ++i) {
                /* First numeric field after the timestamp is the temperature.
                 * Later numeric flags (for example a trailing 0) are ignored. */
                if (fields[i][0] == '\0' || field_is_numeric(fields[i], NULL)) {
                    *temp_col = i;
                    break;
                }
            }
        }
        return (*temp_col >= 0) ? 0 : -1;
    }

    /* Fallback for a two-column table without a recognizable timestamp. */
    if (nfields >= 2 && field_is_numeric(fields[1], NULL)) {
        *time_col = 0;
        *temp_col = 1;
        return 0;
    }
    if (nfields >= 1 && field_is_numeric(fields[0], NULL)) {
        *time_col = -1;
        *temp_col = 0;
        return 0;
    }
    return -1;
}

/* Capacity is tracked beside the public series through a growable loader. */
typedef struct {
    TemperatureSeries *series;
    size_t capacity;
} SeriesBuilder;

static void builder_reserve(SeriesBuilder *builder, size_t needed)
{
    TemperatureSeries *series = builder->series;
    size_t new_cap;
    double *temps;
    char **stamps;

    if (needed <= builder->capacity) {
        return;
    }

    new_cap = builder->capacity == 0 ? CSV_GROWTH : builder->capacity;
    while (new_cap < needed) {
        if (new_cap > ((size_t)-1) / 2) {
            die("Dataset is too large to allocate.");
        }
        new_cap *= 2;
    }

    temps = (double *)realloc(series->temperatures, new_cap * sizeof(double));
    stamps = (char **)realloc(series->timestamps, new_cap * sizeof(char *));
    if (temps == NULL || stamps == NULL) {
        free(temps);
        free(stamps);
        die("Failed to grow temperature arrays.");
    }

    series->temperatures = temps;
    series->timestamps = stamps;
    builder->capacity = new_cap;
}

static void builder_append(SeriesBuilder *builder, double temperature, const char *timestamp)
{
    TemperatureSeries *series = builder->series;
    char *copy = NULL;

    builder_reserve(builder, series->count + 1);
    series->temperatures[series->count] = temperature;

    if (timestamp != NULL && timestamp[0] != '\0') {
        copy = (char *)xmalloc(strlen(timestamp) + 1);
        memcpy(copy, timestamp, strlen(timestamp) + 1);
    }
    series->timestamps[series->count] = copy;
    series->count += 1;
}

int csv_load_series(const char *path, size_t max_elements, TemperatureSeries *series)
{
    FILE *file;
    char line[CSV_LINE_MAX];
    char *fields[CSV_MAX_FIELDS];
    SeriesBuilder builder;
    int temp_col = -1;
    int time_col = -1;
    int columns_ready = 0;

    if (path == NULL || series == NULL) {
        return -1;
    }

    memset(series, 0, sizeof(*series));
    series->temperature_column = -1;
    series->timestamp_column = -1;
    strncpy(series->source_path, path, sizeof(series->source_path) - 1);

    file = fopen(path, "r");
    if (file == NULL) {
        fprintf(stderr, "Error: cannot open dataset '%s': %s\n", path, strerror(errno));
        return -1;
    }

    builder.series = series;
    builder.capacity = 0;

    while (fgets(line, sizeof(line), file) != NULL) {
        int nfields;
        size_t len = strlen(line);
        double temperature = 0.0;
        const char *timestamp = NULL;

        if (len > 0 && line[len - 1] != '\n' && !feof(file)) {
            fprintf(stderr, "Error: CSV line exceeds %d characters in '%s'.\n",
                    CSV_LINE_MAX - 1, path);
            fclose(file);
            csv_free_series(series);
            return -1;
        }

        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }

        nfields = split_csv_line(line, fields, CSV_MAX_FIELDS);
        if (row_is_empty(fields, nfields)) {
            series->skipped_meta += 1;
            continue;
        }

        if (!columns_ready && row_looks_like_header_or_meta(fields, nfields)) {
            identify_columns_from_header(fields, nfields, &temp_col, &time_col);
            series->skipped_meta += 1;
            continue;
        }

        if (!columns_ready) {
            if (temp_col >= 0 && time_col >= 0) {
                columns_ready = 1;
            } else if (infer_columns_from_data_row(fields, nfields, &temp_col, &time_col) == 0) {
                columns_ready = 1;
            } else {
                series->skipped_invalid += 1;
                continue;
            }
        }

        if (temp_col < 0 || temp_col >= nfields) {
            series->skipped_invalid += 1;
            continue;
        }

        if (fields[temp_col][0] == '\0') {
            series->skipped_missing += 1;
            continue;
        }

        if (!field_is_numeric(fields[temp_col], &temperature)) {
            series->skipped_invalid += 1;
            continue;
        }

        if (time_col >= 0 && time_col < nfields) {
            timestamp = fields[time_col];
        }

        builder_append(&builder, temperature, timestamp);

        if (max_elements > 0 && series->count >= max_elements) {
            break;
        }
    }

    fclose(file);

    series->temperature_column = temp_col;
    series->timestamp_column = time_col;

    if (series->count < MIN_OBSERVATIONS) {
        fprintf(stderr,
                "Error: dataset '%s' produced only %zu valid temperatures; at least %d are required.\n",
                path, series->count, MIN_OBSERVATIONS);
        csv_free_series(series);
        return -1;
    }

    if (max_elements > 0 && series->count < max_elements) {
        fprintf(stderr,
                "Error: requested N=%zu but only %zu valid temperatures are available in '%s'.\n",
                max_elements, series->count, path);
        csv_free_series(series);
        return -1;
    }

    /* Shrink to the exact observation count. */
    if (builder.capacity > series->count && series->count > 0) {
        double *temps = (double *)realloc(series->temperatures, series->count * sizeof(double));
        char **stamps = (char **)realloc(series->timestamps, series->count * sizeof(char *));
        if (temps != NULL) {
            series->temperatures = temps;
        }
        if (stamps != NULL) {
            series->timestamps = stamps;
        }
    }

    return 0;
}

void csv_free_series(TemperatureSeries *series)
{
    size_t i;

    if (series == NULL) {
        return;
    }

    if (series->timestamps != NULL) {
        for (i = 0; i < series->count; ++i) {
            free(series->timestamps[i]);
        }
        free(series->timestamps);
    }
    free(series->temperatures);

    series->temperatures = NULL;
    series->timestamps = NULL;
    series->count = 0;
}

void csv_print_load_summary(const TemperatureSeries *series)
{
    if (series == NULL) {
        return;
    }
    printf("Valid observations: %zu\n", series->count);
    printf("Skipped missing temperatures: %zu\n", series->skipped_missing);
    printf("Skipped invalid records: %zu\n", series->skipped_invalid);
    printf("Skipped metadata/header rows: %zu\n", series->skipped_meta);
    if (series->temperature_column >= 0) {
        printf("Temperature column index: %d\n", series->temperature_column);
    }
}
