// Check local vector reductions in each MPI rank and exercise vector expressions.
#include "Ippl.h"

#include <iostream>
#include <type_traits>

namespace {
    // Signed values, a single component and a zero factor give exact binary results.
    bool checkHostReductions() {
        const ippl::Vector<int, 3> v(2, -3, 4);
        const ippl::Vector<double, 1> single(-2.5);
        const ippl::Vector<float, 4> zero(0.5f, 1.0f, -2.0f, 0.0f);
        static_assert(std::is_same_v<decltype(zero.sum()), float>);
        static_assert(std::is_same_v<decltype(zero.prod()), float>);
        static_assert(std::is_same_v<decltype(zero.squaredNorm()), float>);
        if (v.sum() != 3 || single.sum() != -2.5 || zero.sum() != -0.5f) {
            std::cerr << "Vector::sum() failed on the host\n";
            return false;
        }
        if (v.prod() != -24 || single.prod() != -2.5 || zero.prod() != 0.0f) {
            std::cerr << "Vector::prod() failed on the host\n";
            return false;
        }
        if (v.squaredNorm() != 29 || single.squaredNorm() != 6.25 || zero.squaredNorm() != 5.25f) {
            std::cerr << "Vector::squaredNorm() failed on the host\n";
            return false;
        }
        return true;
    }

    // Evaluate (3, -4) in the default execution space and check the results on the host.
    bool checkKernelReductions() {
        Kokkos::View<double[3]> result("vector reductions");
        Kokkos::parallel_for(
            "VectorReductions", 1, KOKKOS_LAMBDA(int) {
                const ippl::Vector<double, 2> a(1.5, -2.0);
                const ippl::Vector<double, 2> v = a + a;
                result(0)                       = v.sum();
                result(1)                       = v.prod();
                result(2)                       = v.squaredNorm();
            });
        const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, result);
        return host(0) == -1.0 && host(1) == -12.0 && host(2) == 25.0;
    }
}  // namespace

int main(int argc, char* argv[]) {
    ippl::initialize(argc, argv);
    const bool hostPassed   = checkHostReductions();
    const bool kernelPassed = checkKernelReductions();
    if (!kernelPassed) {
        std::cerr << "Vector reductions failed in the default execution space\n";
    }
    {
        typedef ippl::Vector<double, 10> vector_t;

        vector_t x = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        vector_t y = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13};
        double a   = 2.0;

        vector_t z = a * x * y * a;

        z = a * x * y * a;

        std::cout << z << std::endl;

        std::cout << x.dot(y) << std::endl;

        vector_t w(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0);

        std::cout << w << std::endl;

        w += 1;

        std::cout << w << std::endl;

        w = w + 1;

        std::cout << w << std::endl;

        w = w - 1;

        std::cout << w << std::endl;

        w -= 1;

        std::cout << w << std::endl;

        x = y + a;

        std::cout << x << std::endl;

        x = y - a;

        std::cout << x << std::endl;

        y *= a;

        std::cout << y << std::endl;

        y /= a;

        std::cout << y << std::endl;

        y /= (1.0 / a);

        std::cout << y << std::endl;
    }
    ippl::finalize();

    return hostPassed && kernelPassed ? 0 : 1;
}
