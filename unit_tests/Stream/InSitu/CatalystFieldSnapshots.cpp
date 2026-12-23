// CatalystAdaptor::refresh() copies a field's owned cells immediately. These tests
// overwrite the field before Execute() and check which values reach Catalyst.
// CTest runs two MPI ranks with the ippl_snapshot_capture backend by default.
// Fields use the default Kokkos memory space except for one HostSpace scalar.

#include "SnapshotTestUtils.h"
#include "Stream/InSitu/CatalystAdaptor.h"

namespace {
    using Vector      = ippl::Vector<double, 3>;
    using Mesh        = ippl::UniformCartesian<double, 3>;
    using ScalarField = ippl::Field<double, 3, Mesh, Mesh::DefaultCentering>;
    using VectorField = ippl::Field<Vector, 3, Mesh, Mesh::DefaultCentering>;
    using HostField   = ippl::Field<double, 3, Mesh, Mesh::DefaultCentering, Kokkos::HostSpace>;

    struct Domain {
        ippl::NDIndex<3> owned{ippl::Index(8), ippl::Index(8), ippl::Index(8)};
        ippl::FieldLayout<3> layout{*ippl::Comm, owned, {true, true, true}, true};
        Mesh mesh{owned, Vector(1.), Vector(0.)};

        void resize(unsigned n) {
            owned = ippl::NDIndex<3>{ippl::Index(n), ippl::Index(n), ippl::Index(n)};
            layout.initialize(owned, {true, true, true}, true);
            mesh.initialize(owned, Vector(1.), Vector(0.));
        }
    };

    void expectConstant(conduit_cpp::Node root, const std::string& path, const Domain& domain,
                        double expected) {
        const auto local = domain.layout.getLocalNDIndex();
        const auto count = local[0].length() * local[1].length() * local[2].length();
        snapshot_test::expectValues(root[path], std::vector<double>(count, expected));
    }

    const std::string VALUES = "catalyst/channels/grid/data/fields/density/values";
}  // namespace

// rememberNow("density") forwards to refresh(). The first Execute() must send
// the saved value. The next Execute() reads the current field under UpdatePolicy::Always.
// Two refresh() calls before one Execute() must send the last saved value.
TEST(CatalystFieldSnapshots, FirstCaptureAndAutomaticUpdates) {
    Domain domain;
    ScalarField field(domain.mesh, domain.layout);
    ippl::CatalystAdaptor adaptor;
    adaptor.addMeshChannel("grid", domain.mesh, domain.layout).addArray("density", field);
    adaptor.Initialize();
    const double rank = ippl::Comm->rank();
    field             = rank + 2.;
    adaptor.rememberNow("density");
    field = rank + 9.;
    adaptor.Execute(1, 0.1);
    expectConstant(snapshot_test::captured(), VALUES, domain, rank + 2.);

    field = rank + 3.;
    adaptor.Execute(2, 0.2);
    expectConstant(snapshot_test::captured(), VALUES, domain, rank + 3.);

    field = rank + 4.;
    adaptor.refresh("density");
    field = rank + 5.;
    adaptor.refresh("density");
    field = rank + 10.;
    adaptor.Execute(3, 0.3);
    expectConstant(snapshot_test::captured(), VALUES, domain, rank + 5.);
    adaptor.Finalize();
}

// addArray() sets a separate policy for each field. Across Execute() calls,
// Manual density keeps the last refresh("density") value, Always reads the
// current electric field and Static keeps the first HostSpace values.
TEST(CatalystFieldSnapshots, IndependentUpdatePolicies) {
    Domain domain;
    ScalarField density(domain.mesh, domain.layout);
    VectorField electric(domain.mesh, domain.layout);
    HostField fixed(domain.mesh, domain.layout);
    ippl::CatalystAdaptor adaptor;
    adaptor.addMeshChannel("grid", domain.mesh, domain.layout)
        .addArray("density", density, ippl::UpdatePolicy::Manual)
        .addArray("electric", electric)
        .addArray("fixed", fixed, ippl::UpdatePolicy::Static);
    adaptor.Initialize();
    density = 2.;
    adaptor.refresh("density");
    density  = 9.;
    electric = Vector(1., 2., 3.);
    fixed    = 4.;
    adaptor.Execute(1, 0.1);
    expectConstant(snapshot_test::captured(), VALUES, domain, 2.);

    density  = 10.;
    electric = Vector(5., 6., 7.);
    fixed    = 8.;
    adaptor.Execute(2, 0.2);
    auto root = snapshot_test::captured();
    expectConstant(root, VALUES, domain, 2.);
    expectConstant(root, "catalyst/channels/grid/data/fields/fixed/values", domain, 4.);
    for (unsigned d = 0; d < 3; ++d) {
        const char* axes[] = {"x", "y", "z"};
        expectConstant(root,
                       std::string("catalyst/channels/grid/data/fields/electric/values/") + axes[d],
                       domain, 5. + d);
    }

    density = 11.;
    adaptor.refresh("density");
    density = 12.;
    adaptor.Execute(3, 0.3);
    expectConstant(snapshot_test::captured(), VALUES, domain, 11.);
    adaptor.Finalize();
}

// Call refresh("electric") before the first Execute() builds the channel.
// MeshChannelT::init() must preserve all three saved components even though
// the application has overwritten the vector field.
TEST(CatalystFieldSnapshots, VectorCaptureBeforeFirstExecute) {
    Domain domain;
    VectorField field(domain.mesh, domain.layout);
    ippl::CatalystAdaptor adaptor;
    adaptor.addMeshChannel("grid", domain.mesh, domain.layout).addArray("electric", field);
    adaptor.Initialize();
    field = Vector(1., 2., 3.);
    adaptor.refresh("electric");
    field = Vector(7., 8., 9.);
    adaptor.Execute(1, 0.1);
    const auto root    = snapshot_test::captured();
    const char* axes[] = {"x", "y", "z"};
    for (unsigned d = 0; d < 3; ++d) {
        expectConstant(root,
                       std::string("catalyst/channels/grid/data/fields/electric/values/") + axes[d],
                       domain, 1. + d);
    }
    adaptor.Finalize();
}

// Grow and shrink the mesh. After Field::updateLayout(), refresh("density")
// must copy the new number of owned cells. MeshChannelT::execute() must bind
// those values to Conduit even after the source field changes.
TEST(CatalystFieldSnapshots, ChangedLocalExtents) {
    Domain domain;
    ScalarField field(domain.mesh, domain.layout);
    ippl::CatalystAdaptor adaptor;
    adaptor.addMeshChannel("grid", domain.mesh, domain.layout)
        .addArray("density", field, ippl::UpdatePolicy::Manual);
    adaptor.Initialize();
    field = -1.;
    adaptor.Execute(1, 0.1);
    for (unsigned n : {16u, 4u}) {
        domain.resize(n);
        field.updateLayout(domain.layout);
        field = double(n);
        adaptor.refresh("density");
        field = -double(n);
        adaptor.Execute(n, 0.2);
        expectConstant(snapshot_test::captured(), VALUES, domain, double(n));
    }
    adaptor.Finalize();
}

// FieldLayout::updateLayout() moves the boundary between exactly two MPI ranks.
// After each split, refresh("density") and Execute() must export each rank's
// new local cell count and values even though the global mesh size is unchanged.
TEST(CatalystFieldSnapshots, RepartitionOfSameGlobalMesh) {
    if (ippl::Comm->size() != 2)
        GTEST_SKIP() << "Requires exactly two MPI ranks.";
    Domain domain;
    ScalarField field(domain.mesh, domain.layout);
    ippl::CatalystAdaptor adaptor;
    adaptor.addMeshChannel("grid", domain.mesh, domain.layout)
        .addArray("density", field, ippl::UpdatePolicy::Manual);
    adaptor.Initialize();
    field = -1.;
    adaptor.Execute(1, 0.1);
    for (int split : {6, 2}) {
        std::vector<ippl::NDIndex<3>> partitions{
            {ippl::Index(0, split - 1), ippl::Index(8), ippl::Index(8)},
            {ippl::Index(split, 7), ippl::Index(8), ippl::Index(8)}};
        domain.layout.updateLayout(partitions);
        field.updateLayout(domain.layout);
        const double expected = split + ippl::Comm->rank();
        field                 = expected;
        adaptor.refresh("density");
        field = -expected;
        adaptor.Execute(split, 0.2);
        expectConstant(snapshot_test::captured(), VALUES, domain, expected);
    }
    adaptor.Finalize();
}

// After Field::updateLayout() changes only the ghost width, refresh("density")
// must use the new offset in MeshFieldArrayImpl::copyInterior(). Execute() must
// send owned cells in x-fastest order and exclude the -999 ghost values.
TEST(CatalystFieldSnapshots, ChangedGhostWidth) {
    Domain domain;
    ScalarField field(domain.mesh, domain.layout);
    ippl::CatalystAdaptor adaptor;
    adaptor.addMeshChannel("grid", domain.mesh, domain.layout)
        .addArray("density", field, ippl::UpdatePolicy::Manual);
    adaptor.Initialize();
    field = -1.;
    adaptor.Execute(1, 0.1);
    for (int g : {2, 1}) {
        field.updateLayout(domain.layout, g);
        auto host = Kokkos::create_mirror_view(field.getView());
        Kokkos::deep_copy(host, -999.);
        const auto local = domain.layout.getLocalNDIndex();
        for (int k = 0; k < local[2].length(); ++k)
            for (int j = 0; j < local[1].length(); ++j)
                for (int i = 0; i < local[0].length(); ++i)
                    host(i + g, j + g, k + g) = i + 10. * j + 100. * k;
        Kokkos::deep_copy(field.getView(), host);
        const auto expected = snapshot_test::interior(field);
        adaptor.refresh("density");
        field = -2.;
        adaptor.Execute(g, 0.2);
        snapshot_test::expectValues(snapshot_test::captured()[VALUES], expected);
    }
    adaptor.Finalize();
}

// Call findArray("density")->refresh() directly and inspect the Conduit node
// without a Catalyst backend. MeshChannelT::init() and execute() must keep the
// saved density both on first use and after the parent node is reset.
TEST(CatalystFieldSnapshots, NestedBlockRebinding) {
    Domain domain;
    ScalarField field(domain.mesh, domain.layout);
    ippl::MeshChannelT<3> channel("mesh", domain.mesh, domain.layout, 1, false,
                                  ippl::GeometryPolicy::Dynamic, "parent");
    channel.addArray("density", field, ippl::UpdatePolicy::Manual);
    Inform info("snapshot test");
    conduit_cpp::Node root;
    field = 2.;
    channel.findArray("density")->refresh(ippl::Comm->rank(), info);
    field = 3.;
    channel.init(root, ippl::Comm->rank());
    channel.execute(root, 1, 0.1, ippl::Comm->rank());
    const std::string path = "catalyst/channels/parent/data/mesh/fields/density/values";
    expectConstant(root, path, domain, 2.);

    root["catalyst/channels/parent"].reset();
    field = 4.;
    channel.findArray("density")->refresh(ippl::Comm->rank(), info);
    field = 5.;
    channel.execute(root, 2, 0.2, ippl::Comm->rank());
    expectConstant(root, path, domain, 4.);
}

int main(int argc, char* argv[]) {
    ippl::initialize(argc, argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    ippl::finalize();
    return result;
}
