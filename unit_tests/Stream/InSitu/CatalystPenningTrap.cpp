// Run three real FFT/LeapFrog steps through PenningTrapInSituManager.
// Each MPI rank compares the data sent by CatalystAdaptor::Execute() with host
// copies of its Kokkos fields and particles. CTest uses two ranks by default.

const char* TestName = "CatalystPenningTrap";

#include "Ippl.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "Manager/datatypes.h"

#include "PenningTrapInSituManager.h"
#include "SnapshotTestUtils.h"

namespace {
    using Manager = alpine_stream::PenningTrapInSituManager;
    using Node    = conduit_cpp::Node;
    using snapshot_test::expectValues;

    void expectVector(Node data, const std::string& path,
                      const std::vector<Vector_t<double, 3>>& expected) {
        std::vector<double> component(expected.size());
        for (unsigned d = 0; d < 3; ++d) {
            const auto axis = path + "/" + "xyz"[d];
            SCOPED_TRACE(axis);
            ASSERT_TRUE(data.has_path(axis));
            for (size_t i = 0; i < expected.size(); ++i)
                component[i] = expected[i][d];
            expectValues(data[axis], component);
        }
    }

    void expectRankIds(Node data, size_t count) {
        ASSERT_TRUE(data.has_path("fields/RankID/values"));
        auto ids = data["fields/RankID/values"];
        ASSERT_TRUE(ids.dtype().is_int());
        ASSERT_EQ(ids.dtype().number_of_elements(), count);
        for (size_t i = 0; i < count; ++i)
            ASSERT_EQ(*static_cast<const int*>(ids.element_ptr(i)), ippl::Comm->rank()) << i;
    }

    void expectMesh(Node mesh, Manager::FieldContainer_t& fields,
                    const std::vector<double>& density) {
        SCOPED_TRACE("penning_mesh");
        const auto local   = fields.getFL().getLocalNDIndex();
        const auto origin  = fields.getMesh().getOrigin();
        const auto spacing = fields.getMesh().getMeshSpacing();
        auto coords        = mesh["coordsets/cart_uniform_coords"];
        for (unsigned d = 0; d < 3; ++d) {
            const std::string axis(1, "xyz"[d]);
            SCOPED_TRACE(axis);
            EXPECT_EQ(coords[std::string("dims/") + "ijk"[d]].to_int64(), local[d].length() + 1);
            ASSERT_TRUE(coords.has_path("origin/" + axis));
            ASSERT_TRUE(coords.has_path("spacing/d" + axis));
            EXPECT_DOUBLE_EQ(coords["origin/" + axis].as_float64(),
                             origin[d] + local[d].first() * spacing[d]);
            EXPECT_DOUBLE_EQ(coords["spacing/d" + axis].as_float64(), spacing[d]);
        }
        expectRankIds(mesh, density.size());
        ASSERT_TRUE(mesh.has_path("fields/density/values"));
        expectValues(mesh["fields/density/values"], density);
        expectVector(mesh, "fields/electrostatic/values", snapshot_test::interior(fields.getE()));
    }

    template <class Attribute>
    auto particleValues(const Attribute& attribute) {
        const auto host =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), attribute.getView());
        std::vector<typename Attribute::value_type> values(host.extent(0));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = host(i);
        return values;
    }

    void expectParticles(Node ions, const Manager::ParticleContainer_t& particles) {
        SCOPED_TRACE("ions");
        snapshot_test::expectParticleDomains(ions, particles.getLayout().getRegionLayout());
        ASSERT_TRUE(ions.has_path("assembly/particles"));
        ASSERT_TRUE(ions.has_path("data/particles"));
        auto data            = ions["data/particles"];
        const auto count     = particles.getLocalNum();
        const auto positions = particleValues(particles.R);
        ASSERT_EQ(positions.size(), count);
        expectVector(data, "coordsets/p_explicit_coords/values", positions);
        expectVector(data, "fields/position/values", positions);
        expectVector(data, "fields/velocity/values", particleValues(particles.P));
        expectVector(data, "fields/electric_field/values", particleValues(particles.E));
        ASSERT_TRUE(data.has_path("fields/charge/values"));
        expectValues(data["fields/charge/values"], particleValues(particles.q));
        expectRankIds(data, count);

        // PenningTrap uses the default Alpine container without persistent particle IDs.
        EXPECT_FALSE(data.has_path("fields/ParticleIDs"));
        auto connectivity = data["topologies/p_unstructured_topo/elements/connectivity"];
        ASSERT_TRUE(connectivity.dtype().is_int64());
        ASSERT_EQ(connectivity.dtype().number_of_elements(), count);
        for (size_t i = 0; i < count; ++i)
            ASSERT_EQ(*static_cast<const conduit_int64*>(connectivity.element_ptr(i)), i);
    }

    class ObservedPenning : public Manager {
    public:
        using Manager::Manager;
        int frames_m = 0;

        void pre_run() override {
            Manager::pre_run();
            EXPECT_FALSE(snapshot_test::captured().has_path("catalyst/channels"));
            initialized_m = true;
        }

        // Save the reference before the FFT solver overwrites rho with E_z.
        void par2grid() override {
            Manager::par2grid();
            const auto& rho = this->getFieldContainer()->getRho();
            density_m       = snapshot_test::interior(rho);
            expectedNorm_m  = std::sqrt(ippl::innerProduct(rho, rho));
        }

        void grid2par() override {
            Manager::grid2par();
            if (!initialized_m)
                return;

            // Execute has just exported the gathered field. The second kick in
            // advance() will change particle velocities before it returns.
            SCOPED_TRACE(frames_m);
            auto root = snapshot_test::captured();
            ASSERT_TRUE(root.has_path("catalyst/state/cycle"));
            ASSERT_TRUE(root.has_path("catalyst/state/time"));
            ASSERT_TRUE(root.has_path("catalyst/state/domain_id"));
            EXPECT_EQ(root["catalyst/state/cycle"].as_int32(), frames_m);
            EXPECT_DOUBLE_EQ(root["catalyst/state/time"].as_float64(), this->getTime());
            EXPECT_EQ(root["catalyst/state/domain_id"].as_int32(), ippl::Comm->rank());
            auto& fields = *this->getFieldContainer();
            expectMesh(root["catalyst/channels/penning_mesh/data"], fields, density_m);
            expectParticles(root["catalyst/channels/ions"], *this->getParticleContainer());
            EXPECT_TRUE(std::all_of(density_m.begin(), density_m.end(), [](double value) {
                return std::isfinite(value);
            }));
            EXPECT_NE(density_m, snapshot_test::interior(fields.getRho()));
            ++frames_m;
        }

        void dump() override {
            Manager::dump();
            EXPECT_NEAR(this->rhoNorm_m, expectedNorm_m, 1e-12 * expectedNorm_m);
        }

    private:
        bool initialized_m = false;
        std::vector<double> density_m;
        double expectedNorm_m = 0.0;
    };
}  // namespace

// pre_run() must initialize Catalyst without exporting a frame. On each step,
// par2grid() calls refresh("density") before the FFT overwrites rho. Verify that
// grid2par() calls Execute() with that density, the solved electric field and
// the particles before the second kick. Check the global density L2 norm at every dump().
TEST(CatalystPenningTrap, ExportMatchesSimulationState) {
    Vector_t<int, 3> cells(8);
    std::string solver = "FFT";
    std::string step   = "LeapFrog";
    ObservedPenning manager(256, 3, cells, 1., solver, step);
    manager.pre_run();
    for (int it = 0; it < 3; ++it) {
        manager.advance();
        EXPECT_EQ(manager.frames_m, it + 1);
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
