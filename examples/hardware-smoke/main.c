/*
 * dc-sdk Dreamcast hardware smoke test.
 * Built for the SH-4 target with KallistiOS.
 */
#include <kos.h>
#include <stdio.h>

int main(int argc, char *argv[]) {
    volatile unsigned int probe = 0x13579BDFu;

    (void)argc;
    (void)argv;

    /* Select KOS debug I/O backed by the booted dcload server. */
    if (dbgio_dev_select("fs_dcload") != 0) {
        dbgio_printf("TEST_FAIL: dcload debug console unavailable\n");
        dbgio_flush();
        return 1;
    }

    dbgio_printf("DC-SDK-HARDWARE-SMOKE: startup\n");
    thd_sleep(1);

    if (probe != 0x13579BDFu) {
        dbgio_printf("TEST_FAIL: volatile memory probe mismatch\n");
        dbgio_flush();
        return 1;
    }

    dbgio_printf("TEST_PASS: KOS startup, dcload debug I/O, scheduler sleep, and memory probe\n");
    dbgio_flush();
    return 0;
}
