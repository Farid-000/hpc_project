#include "system_info.h"

#include <stdio.h>

int main(void)
{
    print_host_system_info();
    printf("\nGPU details are provided by the separate 'sysinfo_gpu' utility.\n");
    printf("====================================\n");
    printf("         END OF REPORT              \n");
    printf("====================================\n");
    return 0;
}
