// Run the Alpine Penning trap with Catalyst. Select Live, PNG or VTK through
// IPPL_CATALYST_LIVE, IPPL_CATALYST_PNG or IPPL_CATALYST_VTK.
// Example: IPPL_CATALYST_PNG=ON mpiexec -n 2 ./PenningTrapInSitu 8 8 8 4096 3 FFT 1.0 LeapFrog

#include <cstdlib>

#include "../alpine/PenningTrapDriver.h"
#include "PenningTrapInSituManager.h"

const char* TestName = "PenningTrapInSitu";

int main(int argc, char* argv[]) {
    // Default to visualization only in this demo. Respect an explicit OFF.
    setenv("IPPL_CATALYST_VIS", "ON", 0);
    return runPenningTrap<alpine_stream::PenningTrapInSituManager>(argc, argv);
}
