#ifndef IPPL_PENNING_TRAP_IN_SITU_MANAGER_H
#define IPPL_PENNING_TRAP_IN_SITU_MANAGER_H

#include "Utility/IpplTimings.h"

#include "../alpine/PenningTrapManager.h"
#include "Stream/InSitu/CatalystAdaptor.h"

namespace alpine_stream {
    class PenningTrapInSituManager : public PenningTrapManager<double, 3> {
        using Base = PenningTrapManager<double, 3>;

    public:
        using Base::Base;

        ~PenningTrapInSituManager() override {
            if (initialized_m)
                catalyst_m.Finalize();
        }

        void pre_run() override {
            // The base class also deposits and gathers during initialization.
            // Only export frames from the subsequent time steps.
            Base::pre_run();
            auto mesh = catalyst_m.addMeshChannel<3>("penning_mesh", this->fcontainer_m->getMesh(),
                                                     this->fcontainer_m->getFL());
            mesh.addArray("density", this->fcontainer_m->getRho(), ippl::UpdatePolicy::Manual);
            mesh.addArray("electrostatic", this->fcontainer_m->getE());
            catalyst_m.addParticleChannel("ions", *this->pcontainer_m);

            const auto timer = IpplTimings::getTimer("CAinit");
            IpplTimings::startTimer(timer);
            catalyst_m.Initialize(ippl::MakeVisRegistryRuntimePtr());
            initialized_m = true;
            IpplTimings::stopTimer(timer);
        }

        void par2grid() override {
            Base::par2grid();
            if (!initialized_m)
                return;

            // Save deposited charge before the FFT solver reuses rho as scratch.
            static const auto timer = IpplTimings::getTimer("CAremember");
            IpplTimings::startTimer(timer);
            catalyst_m.refresh("density");
            IpplTimings::stopTimer(timer);
        }

        void grid2par() override {
            Base::grid2par();
            if (!initialized_m)
                return;

            // Export the gathered field and particles before the second velocity kick.
            static const auto timer = IpplTimings::getTimer("CAexecute");
            IpplTimings::startTimer(timer);
            catalyst_m.Execute(this->it_m, this->time_m);
            IpplTimings::stopTimer(timer);
        }

    private:
        ippl::CatalystAdaptor catalyst_m{std::string{TestName}};
        bool initialized_m = false;
    };
}  // namespace alpine_stream

#endif
