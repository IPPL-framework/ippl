// Unit test: PenningTrapInSitu preserves deposited density and its global L2 norm.
// Runs three real FFT/LeapFrog steps with two MPI ranks by default. An observer
// saves owned source cells immediately after deposition in the default Kokkos
// space, then compares them with the exact capture-backend payload after solve.

const char* TestName = "CatalystPenningDensity";

#include "Ippl.h"

#include <algorithm>
#include <cmath>

#include "Manager/datatypes.h"

#include "PenningTrapInSituManager.h"
#include "SnapshotTestUtils.h"

namespace {
    class ObservedPenning : public alpine_stream::PenningTrapInSituManager {
    public:
        using Manager = alpine_stream::PenningTrapInSituManager;
        using Manager::Manager;
        std::vector<double> density_m;
        double expectedNorm_m = 0.0;

        void par2grid() override {
            Manager::par2grid();
            const auto& rho = this->getFieldContainer()->getRho();
            density_m       = snapshot_test::interior(rho);
            expectedNorm_m  = std::sqrt(ippl::innerProduct(rho, rho));
        }

        void dump() override {
            Manager::dump();
            EXPECT_NEAR(this->rhoNorm_m, expectedNorm_m, 1e-12 * expectedNorm_m);
        }
    };
}  // namespace

// The initial and subsequent dumps must retain the global norm of the deposited field.
// Initialization exports no frame. From cycle zero, exported density must match the same
// field even though FFT GRAD output replaces rho with E_z and diagnostics later reuse it.
TEST(CatalystPenningDensity, DepositedValuesSurviveFFTAndDiagnostics) {
    Vector_t<int, 3> cells(8);
    std::string solver = "FFT";
    std::string step   = "LeapFrog";
    ObservedPenning manager(256, 3, cells, 1., solver, step);
    manager.pre_run();
    EXPECT_FALSE(snapshot_test::captured().has_path("catalyst/channels"));
    for (int it = 0; it < 3; ++it) {
        manager.advance();
        const auto root = snapshot_test::captured();
        EXPECT_EQ(root["catalyst/state/cycle"].as_int32(), it);
        EXPECT_DOUBLE_EQ(root["catalyst/state/time"].as_float64(), manager.getTime());
        EXPECT_TRUE(root.has_path("catalyst/channels/ions/data/particles"));
        EXPECT_TRUE(root.has_path("catalyst/channels/penning_mesh/data/fields/electrostatic"));
        snapshot_test::expectValues(
            root["catalyst/channels/penning_mesh/data/fields/density/values"], manager.density_m);
        EXPECT_TRUE(
            std::all_of(manager.density_m.begin(), manager.density_m.end(), [](double value) {
                return std::isfinite(value);
            }));
        const auto scalarAfterSolve =
            snapshot_test::interior(manager.getFieldContainer()->getRho());
        EXPECT_NE(manager.density_m, scalarAfterSolve);
        manager.post_step();
    }
}

int main(int argc, char* argv[]) {
    ippl::initialize(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    ippl::finalize();
    return result;
}
