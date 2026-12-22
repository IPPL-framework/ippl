#ifndef IPPL_LANDAU_DAMPING_IO_MANAGER_H
#define IPPL_LANDAU_DAMPING_IO_MANAGER_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <type_traits>

#include "Manager/datatypes.h"

#include "Utility/IpplTimings.h"

#include "../alpine/LandauDampingManager.h"
#include "Stream/IO/IOWriter.h"

namespace alpine_stream {
    enum class OutputKind {
        Particles,
        Fields
    };
    // A failed collective open is reported on every rank, so the demo can finalize normally.
    struct OutputOpenError : IpplException {
        using IpplException::IpplException;
    };

    struct OutputOptions {
        bool enabled = true;
        // Physics switch: false skips the field solve and particle push in
        // every step (IO-only benchmark mode); time still advances and all
        // output happens unchanged.  Initialization (particles, grid,
        // solver setup) is unaffected.
        bool solve          = true;
        OutputKind kind     = OutputKind::Particles;
        double lengthUnitSI = 1.0;
        // Collective-IO selection for the HDF5-based backends; empty selects
        // each backend's default.  Values: all|data|metadata|none, choosing
        // whether dataset data and/or HDF5 metadata are written collectively.
        std::string collective;
        // Repeated demo runs replace the previous series in the selected directory.
        ippl::IOOptions writer{.overwrite = true};
    };

    // The existing ID allocator and migration paths keep IDs attached to particles.
    using LandauWithIds =
        LandauDampingManager<double, 3, Kokkos::DefaultExecutionSpace::memory_space>;

    class LandauDampingIOManager : public LandauWithIds {
    public:
        static constexpr unsigned DIM = 3;
        static constexpr std::uint64_t BYTES_PER_PARTICLE =
            6 * sizeof(double) + sizeof(std::int64_t);
        static_assert(sizeof(double) == 8);
        static_assert(std::is_same_v<ParticleContainer_t::index_type, std::int64_t>);

        LandauDampingIOManager(size_type particles, int steps, Vector_t<int, DIM>& grid,
                               double loadBalanceThreshold, std::string& solver,
                               std::string& stepMethod, std::vector<std::string> preconditioner,
                               OutputOptions output = {})
            : LandauWithIds(particles, steps, grid, loadBalanceThreshold, solver, stepMethod,
                            std::move(preconditioner))
            , options_m(std::move(output)) {
            if (!std::isfinite(options_m.lengthUnitSI) || options_m.lengthUnitSI <= 0
                || !std::isfinite(options_m.writer.timeUnitSI) || options_m.writer.timeUnitSI <= 0
                || particles > std::numeric_limits<std::uint64_t>::max() / BYTES_PER_PARTICLE)
                throw IpplException("LandauDampingIO", "Invalid units or particle count");
        }

        // Minimal initialization for solver "none" (IO benchmark mode):
        // domain, containers and particles only. No field solver, no FFT
        // planning, no load balancing, no warmup/initial solves and no
        // energy diagnostics -- none of these affect the IO path in
        // --no-solve runs, so they are pure init-time dead weight here.
        void pre_runIOBenchmark() {
            const double pi = Kokkos::numbers::pi_v<double>;
            for (unsigned i = 0; i < DIM; ++i)
                this->domain_m[i] = ippl::Index(this->nr_m[i]);
            this->decomp_m.fill(true);
            this->kw_m     = 0.5;
            this->alpha_m  = 0.05;
            this->rmin_m   = 0.0;
            this->rmax_m   = 2 * pi / this->kw_m;
            this->hr_m     = this->rmax_m / this->nr_m;
            this->Q_m      = std::reduce(this->rmax_m.begin(), this->rmax_m.end(), -1.,
                                         std::multiplies<double>());
            this->origin_m = this->rmin_m;
            this->dt_m =
                std::min(.05, 0.5 * *std::min_element(this->hr_m.begin(), this->hr_m.end()));
            this->it_m            = 0;
            this->time_m          = 0.0;
            this->isAllPeriodic_m = true;

            this->setFieldContainer(std::make_shared<FieldContainer_t>(
                this->hr_m, this->rmin_m, this->rmax_m, this->decomp_m, this->domain_m,
                this->origin_m, this->isAllPeriodic_m));
            this->fcontainer_m->initializeFields("none");
            this->setParticleContainer(std::make_shared<ParticleContainer_t>(
                this->fcontainer_m->getMesh(), this->fcontainer_m->getFL(), false));

            // Uniform random particles with unit-scale random velocities
            // (driftParticles advances R by P*dt every step so each step
            // writes fresh bytes); remainder spread over the first ranks:
            // placement does not matter for the IO payload, only the
            // per-rank counts do.
            static IpplTimings::TimerRef particleCreation =
                IpplTimings::getTimer("particlesCreation");
            IpplTimings::startTimer(particleCreation);
            const int ranks           = ippl::Comm->size();
            const int rank            = ippl::Comm->rank();
            const size_type perRank   = this->totalP_m / static_cast<size_type>(ranks);
            const size_type remainder = this->totalP_m % static_cast<size_type>(ranks);
            const size_type localP = perRank + (static_cast<size_type>(rank) < remainder ? 1 : 0);
            this->pcontainer_m->create(localP);

            auto R            = this->pcontainer_m->R.getView();
            const auto rmin   = this->rmin_m;
            const auto extent = this->rmax_m - this->rmin_m;
            Kokkos::Random_XorShift64_Pool<> randPool(static_cast<size_type>(42 + 100 * rank));
            auto P = this->pcontainer_m->P.getView();
            Kokkos::parallel_for(
                localP, KOKKOS_LAMBDA(const size_type i) {
                    auto gen = randPool.get_state();
                    for (unsigned d = 0; d < DIM; ++d) {
                        R(i)[d] = rmin[d] + extent[d] * gen.drand();
                        P(i)[d] = 2.0 * gen.drand() - 1.0;
                    }
                    randPool.free_state(gen);
                });
            Kokkos::fence();
            ippl::Comm->barrier();
            IpplTimings::stopTimer(particleCreation);
        }

        void pre_run() override {
            if (this->solver_m == "none")
                pre_runIOBenchmark();
            else
                LandauWithIds::pre_run();
            if (!options_m.enabled)
                return;

            Kokkos::fence("Landau output initialization");
            ippl::Comm->barrier();
            IpplTimings::startTimer(openTimer_m);
            if (options_m.writer.backend == ippl::IOBackend::OpenPMD
                && options_m.writer.openPMD.backend == ippl::OpenPMDBackend::HDF5
                && options_m.writer.openPMD.backendConfig == "{}")
                options_m.writer.openPMD.backendConfig = R"({"hdf5":{"independent_stores":false}})";
            writer_m =
                std::make_unique<ippl::IOWriter>(options_m.writer, ippl::Comm->getCommunicator());
            if (options_m.kind == OutputKind::Particles) {
                auto& species = writer_m->addParticles("electrons", *this->pcontainer_m,
                                                       {.lengthUnitSI = options_m.lengthUnitSI});
                // Kick-drift-kick leaves both R and P at the completed step's time.
                // The record name is bound explicitly here so the output files do
                // not depend on the container's Catalyst-facing attribute names.
                species.bind(
                    "velocity", this->pcontainer_m->P,
                    ippl::Units::velocity(options_m.lengthUnitSI / options_m.writer.timeUnitSI));
                writer_m->setParticleAttributeSelection(
                    "electrons", ippl::ParticleAttributeSelection::minimal({"velocity"})
                                     .withParticleIds()
                                     .withRankIds(false));
            } else {
                // Landau's E and rho are normalized quantities, not SI-valued records.
                writer_m->addCellCenteredField("electric_field", this->fcontainer_m->getE(),
                                               ippl::Units::dimensionless(),
                                               options_m.lengthUnitSI);
                // The "none" benchmark skips deposition and uses the initial field directly.
                const auto& density = density_m ? *density_m : this->fcontainer_m->getRho();
                writer_m->addCellCenteredField("charge_density", density,
                                               ippl::Units::dimensionless(),
                                               options_m.lengthUnitSI);
            }
            try {
                writer_m->open();
            } catch (const IpplException& error) {
                IpplTimings::stopTimer(openTimer_m);
                throw OutputOpenError(error.where(), error.what());
            }
            IpplTimings::stopTimer(openTimer_m);
            if (ippl::Comm->rank() == 0)
                std::cout << "LandauDampingIO output: " << writer_m->directory().string() << '\n';
        }

        void pre_step() override {
            IpplTimings::startTimer(stepTimer_m);
            LandauWithIds::pre_step();
        }

        void par2grid() override {
            LandauWithIds::par2grid();
            if (!options_m.enabled || options_m.kind != OutputKind::Fields)
                return;

            // FFT reuses rho for the electric field components. Keep the same snapshot
            // bound to the writer even when load balancing changes the local domain.
            const auto& rho = this->fcontainer_m->getRho();
            if (!density_m) {
                density_m.emplace(rho.get_mesh(), rho.getLayout(), rho.getNghost());
            } else if (density_m->getOwned() != rho.getOwned()
                       || density_m->getNghost() != rho.getNghost()) {
                density_m->updateLayout(rho.getLayout(), rho.getNghost());
            }
            Kokkos::deep_copy(density_m->getView(), rho.getView());
        }

        void advance() override {
            Kokkos::fence("Landau advance start");
            IpplTimings::startTimer(advanceTimer_m);
            // IO-only mode keeps the timer running (the summary indexes the
            // per-step timer measurements); it skips the physics but drifts
            // the particles so every step writes fresh bytes.
            if (options_m.solve)
                LandauWithIds::advance();
            else
                driftParticles();
            Kokkos::fence("Landau advance end");
            IpplTimings::stopTimer(advanceTimer_m);
        }

        // IO-only runs must not rewrite byte-identical data every step:
        // frozen particles let the pack/staging path ride in caches and the
        // filesystem see no new dirty pages. Apply the LeapFrog drift (no
        // field: P stays constant), wrapping positions into the periodic
        // domain, so each step's output depends on the step number.
        void driftParticles() {
            auto R                 = this->pcontainer_m->R.getView();
            auto P                 = this->pcontainer_m->P.getView();
            const auto rmin        = this->rmin_m;
            const auto extent      = this->rmax_m - this->rmin_m;
            const double dt        = this->dt_m;
            const size_type localP = this->pcontainer_m->getLocalNum();
            Kokkos::parallel_for(
                localP, KOKKOS_LAMBDA(const size_type i) {
                    for (unsigned d = 0; d < DIM; ++d) {
                        double x = R(i)[d] + P(i)[d] * dt - rmin[d];
                        x        = Kokkos::fmod(x, extent[d]);
                        if (x < 0)
                            x += extent[d];
                        R(i)[d] = rmin[d] + x;
                    }
                });
            Kokkos::fence("Landau IO-only drift end");
        }

        void dump() override {
            // IO-only mode skips the per-step energy diagnostics; the base
            // post_step still updates time and iteration for the output.
            if (options_m.solve)
                LandauWithIds::dump();
        }

        void post_step() override {
            LandauWithIds::post_step();
            if (writer_m) {
                IpplTimings::startTimer(syncTimer_m);
                Kokkos::fence("Landau output start");
                ippl::Comm->barrier();
                IpplTimings::stopTimer(syncTimer_m);
                IpplTimings::startTimer(writeTimer_m);
                // write() includes packing, host staging, iteration close and backend flush.
                writer_m->write({static_cast<std::uint64_t>(this->it_m), this->time_m, this->dt_m});
                IpplTimings::stopTimer(writeTimer_m);
            }
            Kokkos::fence("Landau timestep end");
            IpplTimings::stopTimer(stepTimer_m);
            // Persist this step's row immediately so a run killed by a
            // timeout still leaves one summary row per completed step.
            appendSummaryRow();
        }

        void closeOutput() {
            if (!writer_m)
                return;
            IpplTimings::startTimer(closeTimer_m);
            writer_m->close();
            writer_m.reset();
            IpplTimings::stopTimer(closeTimer_m);
        }

        double getDt() const { return this->dt_m; }

        std::uint64_t outputBytes() const {
            if (!options_m.enabled)
                return 0;
            if (options_m.kind == OutputKind::Particles)
                return this->totalP_m * BYTES_PER_PARTICLE;
            std::uint64_t cells = 1;
            for (unsigned d = 0; d < DIM; ++d) {
                const auto extent = this->fcontainer_m->getE().getDomain()[d].length();
                if (cells
                    > std::numeric_limits<std::uint64_t>::max() / extent / (4 * sizeof(double)))
                    throw IpplException("LandauDampingIO", "Field payload overflows uint64_t");
                cells *= extent;
            }
            return cells * 4 * sizeof(double);
        }

        // Collect after the run so reductions and CSV writes are outside timestep timers.
        void writeSummary(const std::string& path = "io_summary.csv") const {
            const int rank  = ippl::Comm->rank();
            const int ranks = ippl::Comm->size();
            std::ofstream output;
            int failed = 0;
            if (rank == 0) {
                output.open(path);
                failed = !output;
            }
            MPI_Bcast(&failed, 1, MPI_INT, 0, ippl::Comm->getCommunicator());
            if (failed)
                throw IpplException("LandauDampingIO", "Cannot open timing summary " + path);
            if (rank == 0)
                output << summaryHeader() << std::setprecision(17);
            const auto& step = IpplTimings::getMeasurements(stepTimer_m);
            for (std::size_t i = 0; i < step.size(); ++i)
                writeSummaryRow(output, i);
            if (rank == 0) {
                output.close();
                failed = !output;
            }
            MPI_Bcast(&failed, 1, MPI_INT, 0, ippl::Comm->getCommunicator());
            if (failed)
                throw IpplException("LandauDampingIO", "Cannot write timing summary " + path);
        }

        // Append the row for the most recently completed step to the summary
        // file. Called from post_step() so runs killed by a timeout still
        // leave one CSV row per finished step. Collective reductions run
        // outside the step timers; rank 0 appends and flushes immediately.
        void appendSummaryRow(const std::string& path = "io_summary.csv") const {
            const int rank = ippl::Comm->rank();
            std::ofstream output;
            if (rank == 0) {
                output.open(path, std::ios::app);
                if (output) {
                    output.seekp(0, std::ios::end);
                    if (output.tellp() == 0)
                        output << summaryHeader() << std::setprecision(17);
                }
            }
            const auto& step = IpplTimings::getMeasurements(stepTimer_m);
            writeSummaryRow(output, step.size() - 1);
            if (rank == 0)
                output.flush();
        }

    private:
        static const char* summaryHeader() {
            return "step,time,dt,ranks,nx,ny,nz,particles,io_enabled,solve_enabled,"
                   "io_backend,output_kind,"
                   "payload_bytes,"
                   "advance_max_s,io_sync_max_s,io_write_min_s,io_write_mean_s,"
                   "io_write_max_s,step_max_s,payload_GiB_per_s\n";
        }

        // Reduce one step's timers across all ranks (collective: every rank
        // must call this) and, on rank 0, append the CSV row to ``output``.
        void writeSummaryRow(std::ofstream& output, std::size_t i) const {
            const int rank      = ippl::Comm->rank();
            const int ranks     = ippl::Comm->size();
            const auto& advance = IpplTimings::getMeasurements(advanceTimer_m);
            const auto& sync    = IpplTimings::getMeasurements(syncTimer_m);
            const auto& write   = IpplTimings::getMeasurements(writeTimer_m);
            const auto& step    = IpplTimings::getMeasurements(stepTimer_m);
            const auto bytes    = outputBytes();
            std::array<double, 4> local{advance.at(i), options_m.enabled ? sync.at(i) : 0,
                                        options_m.enabled ? write.at(i) : 0, step.at(i)};
            std::array<double, 4> minimum{}, maximum{}, sum{};
            const auto comm = ippl::Comm->getCommunicator();
            MPI_Reduce(local.data(), minimum.data(), 4, MPI_DOUBLE, MPI_MIN, 0, comm);
            MPI_Reduce(local.data(), maximum.data(), 4, MPI_DOUBLE, MPI_MAX, 0, comm);
            MPI_Reduce(local.data(), sum.data(), 4, MPI_DOUBLE, MPI_SUM, 0, comm);
            if (rank == 0) {
                const double time       = (i + 1) * this->dt_m;
                const double throughput = maximum[2] > 0 ? bytes / 1073741824.0 / maximum[2] : 0;
                output << i + 1 << ',' << time << ',' << this->dt_m << ',' << ranks << ','
                       << this->nr_m[0] << ',' << this->nr_m[1] << ',' << this->nr_m[2] << ','
                       << this->totalP_m << ',' << options_m.enabled << ','
                       << (options_m.solve ? 1 : 0) << ','
                       << (options_m.writer.backend == ippl::IOBackend::H5hut              ? "h5hut"
                           : options_m.writer.openPMD.backend == ippl::OpenPMDBackend::BP5 ? "bp5"
                                                                                           : "hdf5")
                       << ',' << (options_m.kind == OutputKind::Particles ? "particles" : "fields")
                       << ',' << bytes << ',' << maximum[0] << ',' << maximum[1] << ','
                       << minimum[2] << ',' << sum[2] / ranks << ',' << maximum[2] << ','
                       << maximum[3] << ',' << throughput << '\n';
            }
        }
        OutputOptions options_m;
        std::optional<Field_t<DIM>> density_m;
        std::unique_ptr<ippl::IOWriter> writer_m;
        IpplTimings::TimerRef openTimer_m    = IpplTimings::getTimer("ioOpen");
        IpplTimings::TimerRef syncTimer_m    = IpplTimings::getTimer("ioSync");
        IpplTimings::TimerRef writeTimer_m   = IpplTimings::getTimer("ioWrite");
        IpplTimings::TimerRef closeTimer_m   = IpplTimings::getTimer("ioClose");
        IpplTimings::TimerRef advanceTimer_m = IpplTimings::getTimer("advance");
        IpplTimings::TimerRef stepTimer_m    = IpplTimings::getTimer("timestep");
    };
}  // namespace alpine_stream

#endif
