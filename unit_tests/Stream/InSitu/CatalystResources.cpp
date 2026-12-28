// Verify how a relocated application finds IPPL's Python steering module.
// Each MPI rank inspects its own initialization arguments without launching ParaView.

#include "SnapshotTestUtils.h"
#include "Stream/InSitu/CatalystAdaptor.h"

// CMake places the executable and ippl_steering.py in a simulated installation.
// With the build copy still available and CTest running from another directory,
// CatalystAdaptor::catalystResourceDirectory() must find the installed module.
// Check that Initialize() passes its directory as --ippl-steering-dir and that
// ippl_steering.py exists there.
TEST(CatalystResources, SteeringUsesInstalledScripts) {
    ippl::CatalystAdaptor::Pipeline pipeline;
    // The capture backend records the arguments without opening this placeholder script.
    pipeline.script          = "dummy_application.py";
    pipeline.outputDirectory = std::filesystem::current_path();
    pipeline.live            = true;
    pipeline.steer           = true;
    double strength          = 1.0;
    auto registry            = ippl::MakeVisRegistryRuntimePtr("strength", strength);
    ippl::CatalystAdaptor adaptor(pipeline);
    adaptor.Initialize(registry);
    auto root = snapshot_test::captured();
    adaptor.Finalize();

    auto args = root["catalyst/scripts/script/args"];
    for (conduit_index_t i = 0; i + 1 < args.number_of_children(); ++i) {
        if (args.child(i).as_string() == "--ippl-steering-dir") {
            const std::filesystem::path directory(args.child(i + 1).as_string());
            EXPECT_TRUE(std::filesystem::equivalent(directory, EXPECTED_SCRIPTS_DIR));
            EXPECT_TRUE(std::filesystem::is_regular_file(directory / "ippl_steering.py"));
            return;
        }
    }
    FAIL() << "Missing --ippl-steering-dir in Catalyst initialization";
}

int main(int argc, char* argv[]) {
    ippl::initialize(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    ippl::finalize();
    return result;
}
