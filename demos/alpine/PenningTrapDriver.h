#ifndef IPPL_PENNING_TRAP_DRIVER_H
#define IPPL_PENNING_TRAP_DRIVER_H

#include "Ippl.h"

#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "Manager/datatypes.h"

#include "Utility/IpplTimings.h"

// Both Penning trap demos use the same arguments, integrator and timing report.
template <class Manager>
int runPenningTrap(int argc, char* argv[]) {
    ippl::initialize(argc, argv);
    int exitCode = 0;
    try {
        Inform msg(TestName);
        const auto mainTimer = IpplTimings::getTimer("total");
        IpplTimings::startTimer(mainTimer);

        if (argc < 9) {
            throw IpplException(
                TestName,
                "Expected nx ny nz totalParticles steps solver lbThreshold LeapFrog "
                "[preconditioner arguments] [IPPL options]");
        }
        int arg = 1;
        Vector_t<int, 3> grid;
        for (unsigned d = 0; d < 3; ++d)
            grid[d] = std::atoi(argv[arg++]);
        const size_type particles = std::atoll(argv[arg++]);
        const int steps           = std::atoi(argv[arg++]);
        std::string solver        = argv[arg++];
        const double threshold    = std::atof(argv[arg++]);
        std::string method        = argv[arg++];

        std::vector<std::string> preconditioner;
        if (solver == "PCG" || solver == "FEM_PRECON") {
            while (arg < argc) {
                const std::string token = argv[arg];
                if (token.starts_with("--") || token == "-b" || token == "-i")
                    break;
                preconditioner.push_back(token);
                ++arg;
            }
        }

        {
            Manager manager(particles, steps, grid, threshold, solver, method, preconditioner);
            manager.pre_run();
            manager.setTime(0.0);
            msg << "Starting iterations ..." << endl;
            manager.run(manager.getNt());
        }
        msg << "End." << endl;
        IpplTimings::stopTimer(mainTimer);
        IpplTimings::print();
        IpplTimings::print(std::string("timing.dat"));
    } catch (const IpplException& ex) {
        Inform err(TestName);
        err << "IPPL exception: " << ex.what() << endl;
        exitCode = 1;
    } catch (const std::exception& ex) {
        Inform err(TestName);
        err << "Unhandled std::exception: " << ex.what() << endl;
        exitCode = 1;
    } catch (...) {
        Inform err(TestName);
        err << "Unhandled unknown exception" << endl;
        exitCode = 1;
    }
    ippl::finalize();
    return exitCode;
}

#endif
