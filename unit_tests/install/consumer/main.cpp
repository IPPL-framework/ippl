//
// consumer/main.cpp
//
// Smoke app for the install test: links IPPL::ippl only, does a trivial
// Kokkos computation, and verifies basic IPPL/Kokkos operation at runtime.
//
#include <Kokkos_Core.hpp>
#include "Ippl.h"

#include <cstdlib>
#include <iostream>

int main(int argc, char* argv[]) {
    ippl::initialize(argc, argv);
    {
        const int rank = ippl::Comm->rank();
        const int size = ippl::Comm->size();

        Kokkos::View<double*> view("smoke", 16);
        Kokkos::parallel_for("fill", 16, KOKKOS_LAMBDA(const int i) { view(i) = 2.0 * i; });

        double sum = 0.0;
        Kokkos::parallel_reduce(
            "sum", 16, KOKKOS_LAMBDA(const int i, double& local) { local += view(i); }, sum);

        if (rank == 0) {
            std::cout << "install-smoke consumer: ranks=" << size << " sum=" << sum
                      << " kokkos=" << KOKKOS_VERSION << std::endl;
        }

        if (sum != 240.0) {
            std::cerr << "install-smoke consumer: unexpected sum " << sum << " (expected 240)"
                      << std::endl;
            ippl::finalize();
            return 1;
        }
    }
    ippl::finalize();
    return 0;
}
