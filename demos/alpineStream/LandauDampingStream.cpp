#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>

#include "LandauDampingStreamManager.h"

const char* TestName = "LandauDampingStream";

namespace {
    void usage() {
        const ippl::IOOptions defaults;
        const char* backend = defaults.backend == ippl::IOBackend::H5hut ? "h5hut"
                              : defaults.openPMD.backend == ippl::OpenPMDBackend::BP5
                                  ? "openpmd-bp5"
                                  : "openpmd-hdf5";
        std::cout
            << "LandauDampingStream nx ny nz totalParticles steps solver lbThreshold LeapFrog\n"
               "  [preconditioner arguments] [--output-dir PATH] [--io-backend "
               "openpmd-hdf5|openpmd-bp5|h5hut] [--collective all|data|metadata|none]\n"
               "  [--no-output] [--no-overwrite] [--no-solve] [--output-kind particles|fields] "
               "[--staging-mib 64] "
               "[--length-unit-si 1] [--time-unit-si 1] [IPPL options]\n"
               "Writes particles (positions, velocities, IDs) or fields after every timestep.\n"
               "--no-solve skips the field solve and particle push in every step (IO-only\n"
               "  benchmark mode); time still advances, initialization is unchanged.\n"
               "solver 'none' selects a lean IO benchmark initialization: particles only, no\n"
               "  field solver, load balancing or initial solves (implies --no-solve).\n"
               "totalParticles is a global count, not particles per cell.\n"
               "--collective selects which HDF5 operations use collective transfer on the\n"
               "  HDF5-based backends: 'data' = dataset writes, 'metadata' = metadata\n"
               "  reads/writes, 'all' = both, 'none' = neither (all independent).\n"
               "  The same selection can be made at run time with the env var\n"
               "  IPPL_STREAM_COLLECTIVE (default: all); --collective takes precedence.\n"
               "For PCG, supply a preconditioner such as jacobi after LeapFrog.\n"
               "Defaults: particles, 64 MiB staging, length and time scales 1, backend "
            << backend
            << ".\n"
               "Output path: --output-dir > IPPL_IO_OUTPUT_DIR > IPPL_OPENPMD_OUTPUT_DIR.\n"
               "Default directory: "
            << defaults.defaultDirectory().string()
            << ". Existing IPPL series directories are deleted with all their contents.\n"
               "Use --no-overwrite to reject an existing directory.\n";
    }

    template <class Integer>
    Integer integer(std::string_view text, const char* name) {
        Integer value{};
        const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value <= 0)
            throw IpplException(TestName, std::string("Expected a positive integer for ") + name);
        return value;
    }

    double number(const std::string& text, const char* name) {
        std::size_t end;
        const double value = std::stod(text, &end);
        if (end != text.size() || !std::isfinite(value))
            throw IpplException(TestName, std::string("Invalid number for ") + name);
        return value;
    }
}  // namespace

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i)
        if (std::string_view(argv[i]) == "--help" || std::string_view(argv[i]) == "-h") {
            usage();
            return 0;
        }
    ippl::initialize(argc, argv);
    try {
        if (argc < 9) {
            if (ippl::Comm->rank() == 0)
                usage();
            throw IpplException(TestName, "Missing Landau damping arguments");
        }
        Vector_t<int, 3> grid;
        int arg = 1;
        for (unsigned d = 0; d < 3; ++d)
            grid[d] = integer<int>(argv[arg++], "grid extent");
        const auto particles   = integer<size_type>(argv[arg++], "totalParticles");
        const auto steps       = integer<int>(argv[arg++], "steps");
        std::string solver     = argv[arg++];
        const double threshold = number(argv[arg++], "lbThreshold");
        if (threshold < 0 || threshold > 1)
            throw IpplException(TestName, "lbThreshold must be between 0 and 1");
        std::string method = argv[arg++];
        if (method != "LeapFrog")
            throw IpplException(TestName, "Only LeapFrog is supported");
        std::vector<std::string> preconditioner;
        if (solver == "PCG" || solver == "FEM_PRECON")
            while (arg < argc && !std::string_view(argv[arg]).starts_with("--")
                   && std::string_view(argv[arg]) != "-b" && std::string_view(argv[arg]) != "-i")
                preconditioner.emplace_back(argv[arg++]);
        if (solver == "PCG" && preconditioner.empty())
            throw IpplException(TestName, "PCG requires a preconditioner, for example jacobi");

        alpine_stream::OutputOptions options;
        if (const char* outputDir = std::getenv("IPPL_OPENPMD_OUTPUT_DIR"); outputDir && *outputDir)
            options.writer.directory = outputDir;
        if (const char* outputDir = std::getenv("IPPL_IO_OUTPUT_DIR"); outputDir && *outputDir)
            options.writer.directory = outputDir;
        while (arg < argc) {
            const std::string token = argv[arg++];
            auto next               = [&]() -> std::string {
                if (arg == argc)
                    throw IpplException(TestName, "Missing value for " + token);
                return argv[arg++];
            };
            if (token == "--output-dir") {
                options.writer.directory = next();
                if (options.writer.directory.empty())
                    throw IpplException(TestName, "Expected a nonempty output directory");
            } else if (token == "--io-backend") {
                const auto backend = next();
                if (backend == "hdf5" || backend == "openpmd-hdf5") {
                    options.writer.backend         = ippl::IOBackend::OpenPMD;
                    options.writer.openPMD.backend = ippl::OpenPMDBackend::HDF5;
                } else if (backend == "bp5" || backend == "openpmd-bp5") {
                    options.writer.backend         = ippl::IOBackend::OpenPMD;
                    options.writer.openPMD.backend = ippl::OpenPMDBackend::BP5;
                } else if (backend == "h5hut")
                    options.writer.backend = ippl::IOBackend::H5hut;
                else
                    throw IpplException(TestName,
                                        "io-backend must be openpmd-hdf5, openpmd-bp5 or h5hut");
            } else if (token == "--output-kind") {
                const auto kind = next();
                if (kind == "particles")
                    options.kind = alpine_stream::OutputKind::Particles;
                else if (kind == "fields")
                    options.kind = alpine_stream::OutputKind::Fields;
                else
                    throw IpplException(TestName, "output-kind must be particles or fields");
            } else if (token == "--no-output")
                options.enabled = false;
            else if (token == "--no-overwrite")
                options.writer.overwrite = false;
            else if (token == "--no-solve")
                options.solve = false;
            else if (token == "--collective") {
                const auto mode = next();
                if (mode != "all" && mode != "data" && mode != "metadata" && mode != "none")
                    throw IpplException(TestName, "collective must be all, data, metadata or none");
                options.collective = mode;
            } else if (token == "--staging-mib") {
                const auto mib            = integer<std::size_t>(next(), "staging-mib");
                constexpr std::size_t MIB = 1024 * 1024;
                if (mib > std::numeric_limits<std::size_t>::max() / MIB)
                    throw IpplException(TestName, "staging-mib overflows size_t");
                options.writer.stagingBytes = mib * MIB;
            } else if (token == "--length-unit-si")
                options.lengthUnitSI = number(next(), "length-unit-si");
            else if (token == "--time-unit-si")
                options.writer.timeUnitSI = number(next(), "time-unit-si");
            else if (token == "--overallocate" || token == "-b" || token == "--info"
                     || token == "-i" || token == "--timer-fences")
                (void)next();  // already handled by ippl::initialize
            else
                throw IpplException(TestName, "Unknown argument: " + token);
        }

        // solver "none" is the IO-benchmark mode: lean initialization without
        // field solver or physics; the per-step solve must be off as well.
        if (solver == "none") {
            options.solve = false;
            if (ippl::Comm->rank() == 0)
                std::cerr << TestName
                          << ": solver none: lean IO benchmark initialization "
                             "(field solver, load balancing and initial solves skipped)\n";
        }

        // Collective-IO selection. HDF5 has independent switches for dataset
        // data (dxpl transfer mode) and for metadata reads/writes (file access
        // properties). Precedence: --collective > IPPL_STREAM_COLLECTIVE env
        // var > backend defaults (openPMD/HDF5: collective data + collective
        // metadata; H5hut: collective data + collective metadata when the
        // H5hut build supports it). For openPMD/HDF5, the data mode goes into
        // the backend JSON and the metadata mode via
        // OPENPMD_HDF5_COLLECTIVE_METADATA (openPMD 0.17 reads the latter
        // only from the environment, before the Series is created); H5hut
        // exposes both through its file properties.
        std::string collective = options.collective;
        if (collective.empty()) {
            if (const char* env = std::getenv("IPPL_STREAM_COLLECTIVE"); env && *env)
                collective = env;
        }
        if (!collective.empty()) {
            if (collective != "all" && collective != "data" && collective != "metadata"
                && collective != "none")
                throw IpplException(TestName,
                                    "IPPL_STREAM_COLLECTIVE must be all, data, "
                                    "metadata or none");
            const bool collectiveData = collective == "all" || collective == "data";
            const bool collectiveMeta = collective == "all" || collective == "metadata";
            if (options.writer.backend == ippl::IOBackend::OpenPMD
                && options.writer.openPMD.backend == ippl::OpenPMDBackend::HDF5) {
                options.writer.openPMD.backendConfig =
                    std::string(R"({"hdf5":{"independent_stores":)")
                    + (collectiveData ? "false" : "true") + "}}";
                setenv("OPENPMD_HDF5_COLLECTIVE_METADATA", collectiveMeta ? "ON" : "OFF", 1);
            } else if (options.writer.backend == ippl::IOBackend::H5hut) {
                options.writer.h5hut.transferMode       = collectiveData
                                                              ? ippl::H5hutTransferMode::Collective
                                                              : ippl::H5hutTransferMode::Independent;
                options.writer.h5hut.collectiveMetadata = collectiveMeta;
            } else if (ippl::Comm->rank() == 0)
                std::cerr << TestName
                          << ": warning: collective mode ignored for the "
                             "selected backend\n";
        }

        const auto total        = IpplTimings::getTimer("total");
        const auto initialize   = IpplTimings::getTimer("initialize");
        const auto timestepping = IpplTimings::getTimer("timestepping");
        IpplTimings::startTimer(total);
        IpplTimings::startTimer(initialize);
        alpine_stream::LandauDampingStreamManager manager(particles, steps, grid, threshold, solver,
                                                          method, preconditioner, options);
        manager.pre_run();
        Kokkos::fence("Landau initialization end");
        IpplTimings::stopTimer(initialize);
        ippl::Comm->barrier();
        IpplTimings::startTimer(timestepping);
        manager.run(steps);
        IpplTimings::stopTimer(timestepping);
        manager.closeOutput();
        IpplTimings::stopTimer(total);
        manager.writeSummary();
        IpplTimings::print();
        IpplTimings::print("timing.dat");
        IpplTimings::dumpToCSV("timings.csv");
    } catch (const alpine_stream::OutputOpenError& error) {
        if (ippl::Comm->rank() == 0)
            std::cerr << TestName << ": " << error.where() << ": " << error.what() << '\n';
        ippl::finalize();
        return 1;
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
