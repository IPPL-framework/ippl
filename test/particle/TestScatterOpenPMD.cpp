#include "Ippl.h"

#include <filesystem>
#include <random>

#include "Stream/IO/IOWriter.h"

template <class PLayout>
struct Bunch : public ippl::ParticleBase<PLayout> {
    Bunch(PLayout& playout)
        : ippl::ParticleBase<PLayout>(playout) {
        this->addAttribute(Q);
    }

    ~Bunch() {}

    typedef ippl::ParticleAttrib<double> charge_container_type;
    charge_container_type Q;
};

namespace {
    const char* TestName = "TestScatterOpenPMD";
    // The writer never overwrites: clear any output from a previous run first.
    const std::string OutputDir = "TestScatterOpenPMD_output";
}  // namespace

int main(int argc, char* argv[]) {
    ippl::initialize(argc, argv);
    try {
        using Mesh_t = ippl::UniformCartesian<double, 3>;
        typedef ippl::ParticleSpatialLayout<double, 3, Mesh_t> playout_type;
        typedef Bunch<playout_type> bunch_type;
        using Centering_t = Mesh_t::DefaultCentering;

        int pt = 128;
        ippl::Index I(pt);
        ippl::NDIndex<3> owned(I, I, I);

        std::array<bool, 3> isParallel;
        isParallel.fill(true);

        // all parallel layout, standard domain, normal axis order
        ippl::FieldLayout<3> layout(MPI_COMM_WORLD, owned, isParallel);

        double dx                      = 1.0 / double(pt);
        ippl::Vector<double, 3> hx     = {dx, dx, dx};
        ippl::Vector<double, 3> origin = {0, 0, 0};
        Mesh_t mesh(owned, hx, origin);

        playout_type pl(layout, mesh);

        bunch_type bunch(pl);
        typedef ippl::Field<double, 3, Mesh_t, Centering_t> field_type;

        field_type field;

        field.initialize(mesh, layout);

        bunch.setParticleBC(ippl::BC::PERIODIC);

        int nRanks              = ippl::Comm->size();
        unsigned int nParticles = std::pow(128, 3);

        if (nParticles % nRanks > 0) {
            if (ippl::Comm->rank() == 0) {
                std::cerr << nParticles << " not a multiple of " << nRanks << std::endl;
            }
            ippl::finalize();
            return 0;
        }

        unsigned int nLoc = nParticles / nRanks;

        bunch.create(nLoc);

        std::mt19937_64 eng;
        eng.seed(42);
        eng.discard(nLoc * ippl::Comm->rank());
        std::uniform_real_distribution<double> unif(hx[0] / 2, 1 - (hx[0] / 2));

        typename bunch_type::particle_position_type::host_mirror_type R_host =
            bunch.R.getHostMirror();
        double sum_coord = 0.0;
        for (unsigned int i = 0; i < nLoc; ++i) {
            ippl::Vector<double, 3> r = {unif(eng), unif(eng), unif(eng)};
            R_host(i)                 = r;
            sum_coord += r[0] + r[1] + r[2];
        }
        Kokkos::deep_copy(bunch.R.getView(), R_host);

        double global_sum_coord = 0.0;
        ippl::Comm->reduce(sum_coord, global_sum_coord, 1, std::plus<double>());

        if (ippl::Comm->rank() == 0) {
            std::cout << "Sum coord: " << global_sum_coord << std::endl;
        }

        bunch.Q = 1.0;

        bunch.update();

        field = 0.0;

        scatter(bunch.Q, field, bunch.R);

        // Check charge conservation (both sums are collective reductions)
        double Total_charge_field     = field.sum();
        double Total_charge_particles = bunch.Q.sum();

        if (ippl::Comm->rank() == 0) {
            std::cout << "Total charge in the field:" << Total_charge_field << std::endl;
            std::cout << "Total charge of the particles:" << Total_charge_particles << std::endl;
            std::cout << "Error:" << std::fabs(Total_charge_particles - Total_charge_field)
                      << std::endl;
        }

        // ============================================================
        // openPMD output via the IPPL IO API
        // ============================================================

        if (ippl::Comm->rank() == 0)
            std::filesystem::remove_all(OutputDir);
        ippl::Comm->barrier();

        ippl::IOOptions options{};
        options.directory = OutputDir;

        ippl::IOWriter writer(options, ippl::Comm->getCommunicator());

        // Positions are bound automatically; expose the charge as the
        // openPMD-standard "weighting" record.
        auto& species = writer.addParticles("bunch", bunch, ippl::PositionMetadata{1.0});
        species.bind("weighting", bunch.Q, ippl::RecordMetadata{{1.0, {}}, {}});

        ippl::FieldMetadata rhoMetadata;
        rhoMetadata.record.units   = {1.0, {}};
        rhoMetadata.gridUnitSI     = 1.0;
        rhoMetadata.axisLabels     = {"x", "y", "z"};
        rhoMetadata.samplePosition = {0.5, 0.5, 0.5};
        writer.addField("charge_density", field, rhoMetadata);

        writer.open();
        writer.write({0, 0.0, 0.0});
        writer.close();

        if (ippl::Comm->rank() == 0)
            std::cout << TestName << ": wrote " << OutputDir << " (" << nParticles << " particles, "
                      << pt << "^3 cells)" << std::endl;
    } catch (const IpplException& error) {
        if (ippl::Comm->rank() == 0)
            std::cerr << TestName << ": " << error.where() << ": " << error.what() << '\n';
        ippl::Comm->abort(1);
    } catch (const std::exception& error) {
        if (ippl::Comm->rank() == 0)
            std::cerr << TestName << ": " << error.what() << '\n';
        ippl::Comm->abort(1);
    }
    ippl::finalize();
    return 0;
}
