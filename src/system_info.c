#define _POSIX_C_SOURCE 200809L

#include "system_info.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysinfo.h>
#include <unistd.h>

static void print_bytes_as_gb(const char *label, unsigned long long bytes)
{
    printf("%-22s %.2f GB\n", label, (double)bytes / (1024.0 * 1024.0 * 1024.0));
}

static int read_meminfo_kb(const char *key, unsigned long long *value_kb)
{
    FILE *fp = fopen("/proc/meminfo", "r");
    char line[256];
    size_t key_len = strlen(key);

    if (fp == NULL) {
        return -1;
    }

    while (fgets(line, sizeof(line), fp) != NULL) {
        if (strncmp(line, key, key_len) == 0 && line[key_len] == ':') {
            unsigned long long parsed = 0;
            if (sscanf(line + key_len + 1, "%llu", &parsed) == 1) {
                *value_kb = parsed;
                fclose(fp);
                return 0;
            }
        }
    }

    fclose(fp);
    return -1;
}

void print_cpu_info(void)
{
    FILE *fp;
    char line[256];
    long logical = sysconf(_SC_NPROCESSORS_ONLN);
    long configured = sysconf(_SC_NPROCESSORS_CONF);
    int printed_model = 0;
    int printed_cache = 0;
    int printed_cores = 0;
    int printed_siblings = 0;

    printf("\n========== CPU INFORMATION ==========\n");
    printf("Logical processors    : %ld\n", logical);
    printf("Configured processors : %ld\n", configured);

    fp = fopen("/proc/cpuinfo", "r");
    if (fp == NULL) {
        printf("CPU model             : unavailable\n");
        return;
    }

    while (fgets(line, sizeof(line), fp) != NULL) {
        if (!printed_model && strncmp(line, "model name", 10) == 0) {
            char *colon = strchr(line, ':');
            if (colon != NULL) {
                printf("CPU model             : %s", colon + 2);
                printed_model = 1;
            }
        } else if (!printed_cores && strncmp(line, "cpu cores", 9) == 0) {
            char *colon = strchr(line, ':');
            if (colon != NULL) {
                printf("Cores per socket      : %s", colon + 2);
                printed_cores = 1;
            }
        } else if (!printed_siblings && strncmp(line, "siblings", 8) == 0) {
            char *colon = strchr(line, ':');
            if (colon != NULL) {
                printf("Threads per socket    : %s", colon + 2);
                printed_siblings = 1;
            }
        } else if (!printed_cache && strncmp(line, "cache size", 10) == 0) {
            char *colon = strchr(line, ':');
            if (colon != NULL) {
                printf("Cache size            : %s", colon + 2);
                printed_cache = 1;
            }
        }

        if (printed_model && printed_cores && printed_siblings && printed_cache) {
            break;
        }
    }

    fclose(fp);
}

void print_ram_info(void)
{
    unsigned long long total_kb = 0;
    unsigned long long free_kb = 0;
    unsigned long long available_kb = 0;
    struct sysinfo info;

    printf("\n========== RAM INFORMATION ==========\n");

    if (read_meminfo_kb("MemTotal", &total_kb) == 0 &&
        read_meminfo_kb("MemFree", &free_kb) == 0 &&
        read_meminfo_kb("MemAvailable", &available_kb) == 0) {
        print_bytes_as_gb("Total RAM             :", total_kb * 1024ULL);
        print_bytes_as_gb("Available RAM         :", available_kb * 1024ULL);
        print_bytes_as_gb("Free RAM              :", free_kb * 1024ULL);
        return;
    }

    if (sysinfo(&info) == 0) {
        unsigned long long total = (unsigned long long)info.totalram * info.mem_unit;
        unsigned long long free_ram = (unsigned long long)info.freeram * info.mem_unit;
        print_bytes_as_gb("Total RAM             :", total);
        print_bytes_as_gb("Free RAM              :", free_ram);
        print_bytes_as_gb("Available RAM         :", free_ram);
    } else {
        printf("RAM information is unavailable.\n");
    }
}

void print_c_data_types(void)
{
    printf("\n========== C DATA TYPES ==========\n");
    printf("char                  : %zu bytes\n", sizeof(char));
    printf("short                 : %zu bytes\n", sizeof(short));
    printf("int                   : %zu bytes\n", sizeof(int));
    printf("long                  : %zu bytes\n", sizeof(long));
    printf("long long             : %zu bytes\n", sizeof(long long));
    printf("float                 : %zu bytes\n", sizeof(float));
    printf("double                : %zu bytes\n", sizeof(double));
    printf("long double           : %zu bytes\n", sizeof(long double));
    printf("size_t                : %zu bytes\n", sizeof(size_t));
    printf("void *                : %zu bytes\n", sizeof(void *));
}

void print_host_system_info(void)
{
    printf("====================================\n");
    printf("       SYSTEM SPECIFICATIONS         \n");
    printf("====================================\n");
    print_cpu_info();
    print_ram_info();
    print_c_data_types();
}
