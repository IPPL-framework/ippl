// Check the scripts passed to the Catalyst capture backend by a relocated executable.
// Each MPI rank inspects its own initialization arguments without launching ParaView.

#include "SnapshotTestUtils.h"
#include "Stream/InSitu/CatalystAdaptor.h"

// Application steering must prefer the installed Python module over the one in the
// build tree. The working directory is deliberately outside the simulated prefix.
TEST(CatalystResources, SteeringUsesInstalledScripts) {
    ippl::CatalystAdaptor::Pipeline pipeline;
    pipeline.script          = "application.py";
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
