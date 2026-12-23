#pragma once
#include "Ippl.h"

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "Stream/InSitu/CatalystAdaptor.h"
#include "Stream/InSitu/CatalystVisitors.h"
#include "Stream/Registry/VisRegistryRuntime.h"

namespace {
    /**
     * @brief Device functor for zeroing the interior of a ghost-mask field.
     *
     * Using a named functor instead of a lambda avoids the NVCC restriction that
     * extended __host__ __device__ lambdas cannot appear inside private/protected
     * member functions.
     */
    template <typename View>
    struct ZeroGhostMaskInterior {
        View view;

        KOKKOS_INLINE_FUNCTION void operator()(const int i) const { view(i) = 0; }

        KOKKOS_INLINE_FUNCTION void operator()(const int i, const int j) const { view(i, j) = 0; }

        KOKKOS_INLINE_FUNCTION void operator()(const int i, const int j, const int k) const {
            view(i, j, k) = 0;
        }
    };
}  // namespace

namespace ippl {

    // ==============================================================================================
    //  HELPERS
    //  =====================================================================================
    // ==============================================================================================
    inline std::filesystem::path CatalystAdaptor::catalystResourceDirectory() {
#ifdef IPPL_CATALYST_RELATIVE_DIR
        // Prefer the installation next to the running executable, even if the
        // original build tree still exists. Never resolve scripts from the cwd.
        namespace fs = std::filesystem;
        std::error_code error;
        fs::path executable;
#if defined(__linux__)
        executable = fs::read_symlink("/proc/self/exe", error);
#elif defined(__APPLE__)
        std::uint32_t size = 0;
        _NSGetExecutablePath(nullptr, &size);
        std::vector<char> buffer(size);
        if (_NSGetExecutablePath(buffer.data(), &size) == 0) {
            executable = fs::canonical(buffer.data(), error);
        }
#endif
        if (!error && executable.is_absolute()) {
            const auto installed =
                (executable.parent_path() / IPPL_CATALYST_RELATIVE_DIR).lexically_normal();
            if (fs::is_regular_file(installed / "ippl_steering.py", error)) {
                return installed;
            }
        }
#endif
        // Staged build resources or the prefix provided by find_package(IPPL).
        return IPPL_CATALYST_SCRIPTS_DIR;
    }

    inline void CatalystAdaptor::setNodeScript(conduit_cpp::Node nodePath, const std::string envVar,
                                               const std::filesystem::path defaultFilePath) {
        const char* filePathEnv = std::getenv(envVar.c_str());
        std::filesystem::path filePath;
        if (filePathEnv && std::filesystem::exists(filePathEnv)) {
            catalystInfo_m << level4 << "::Initialize()::setNodeScripts(...):\n"
                           << "                Using " << envVar << " from environment:\n"
                           << "                " << filePathEnv << endl;
            filePath = filePathEnv;
        } else {
            catalystInfo_m << level4 << "::Initialize()::setNodeScripts(...): No valid " << envVar
                           << " set.\n"
                           << "                Using default:\n"
                           << "                " << defaultFilePath << endl;
            filePath = defaultFilePath;
        }
        nodePath.set(filePath.string());
    }

}  // namespace ippl

// =====================================================================================
// STEERING:
// =====================================================================================
#include "Stream/InSitu/CatalystAdaptorSteering.hpp"
// =====================================================================================

namespace ippl {
    ///////////////////////////////////////////////////////////////
    // Note:
    // this does not really need to be a separate function call,
    // May we should just inline this into the execute functions ...
    ///////////////////////////////////////////////////////////////
    inline void CatalystAdaptor::fetchResults() {
        results_m.reset();
        resultFieldsPath_m.clear();
        catalyst_status err = catalyst_results(conduit_cpp::c_node(&results_m));
        if (err != catalyst_status_ok) {
            results_m.reset();
            std::cerr << "Failed to execute Catalyst-results: " << err << std::endl;
            return;
        }
        const std::string channel = "catalyst/steerable_channel_backward_all/";
        // ParaView 6.1 wraps vtkSteeringDataGenerator output in a multimesh.
        // Previous implementations returned the fields directly on the channel.
        for (const auto* fields : {"data/partition0/fields", "data/fields", "fields"}) {
            if (results_m.has_path(channel + fields)) {
                resultFieldsPath_m = channel + fields + "/";
                break;
            }
        }
        if (pipeline_m && !pipeline_m->steeringLabels.empty() && ippl::Comm->rank() == 0) {
            for (const auto& [key, label] : pipeline_m->steeringLabels) {
                const auto path = resultFieldsPath_m + "steerable_field_b_" + key + "/values";
                if (resultFieldsPath_m.empty() || !results_m.has_path(path)
                    || !results_m[path].dtype().is_number()
                    || results_m[path].dtype().number_of_elements() != 1) {
                    if (!reportedMissingControls_m) {
                        catalystWarn_m << "No complete scalar steering result for " << label.label
                                       << ". Check the pipeline's create_scalar_controls() setup."
                                       << endl;
                        reportedMissingControls_m = true;
                    }
                    resultFieldsPath_m.clear();
                    break;
                }
            }
        }
    }

    // =====================================================================================
    // Channel-based Initialize / Execute
    // =====================================================================================

    inline void CatalystAdaptor::Initialize(const std::shared_ptr<VisRegistryRuntime>& steerReg) {
        if (!visEnabled_m)
            return;

        if (initialized_m) {
            throw IpplException("CatalystAdaptor::Initialize",
                                "Finalize before reinitializing Catalyst.");
        }
        validateParticleAttributeSelections();
        reportedMissingControls_m = false;
        node_m.reset();

        catalystInfo_m
            << level4
            << "::Initialize() START============================================================= 0"
            << endl;

        int all_ready = 1;
#if defined(MPI_VERSION)
        MPI_Allreduce(MPI_IN_PLACE, &all_ready, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
        catalystInfo_m << level4 << "::Initialize() Ranks ready for catalyst int: " << all_ready
                       << " ranks" << endl;

        if (steerEnabled_m && !steerReg)
            throw IpplException("CatalystAdaptor::Initialize", "Steering requires a registry.");
        steerRegistry_m = steerReg;

        const int fcomm       = MPI_Comm_c2f(MPI_COMM_WORLD);
        const int64_t fcomm64 = static_cast<int64_t>(fcomm);
        node_m["catalyst/mpi_comm"].set(fcomm64);

        if (pipeline_m) {
            node_m["catalyst/scripts/script/filename"].set_string(pipeline_m->script.string());
        } else {
            setNodeScript(node_m["catalyst/scripts/script/filename"], "CATALYST_PIPELINE_PATH",
                          resourceDir_m / "pipeline_default.py");
        }
        conduit_cpp::Node args = node_m["catalyst/scripts/script/args"];

        // Pass channel names from registered channels.  Mesh blocks nested
        // inside a parent multimesh are reported as "<parent>/<block>" so
        // scripts can locate them within the parent's producer.
        args.append().set_string("--channel_names");
        for (const auto& ch : channels_m) {
            const std::string parent = ch->basePath();
            args.append().set_string(parent.empty() ? ch->name() : parent + "/" + ch->name());
        }

        // Pass channel types so scripts can dispatch without name-pattern matching
        args.append().set_string("--channel_types");
        for (const auto& ch : channels_m) {
            args.append().set_string(ch->conduitType());
        }

        // Ghost layers included in each channel's export (0 when stripped)
        args.append().set_string("--channel_ghosts");
        for (const auto& ch : channels_m) {
            args.append().set_string(std::to_string(ch->ghostLayers()));
        }

        args.append().set_string("--verbosity");
        args.append().set_string(std::to_string(catalystInfo_m.getOutputLevel()));

        args.append().set_string("--VTKextract");
        args.append().set_string(catalystVtk_m);

        args.append().set_string("--png");
        args.append().set_string(catalystPng_m);

        // Directory for extracts written by the pipeline script
        args.append().set_string("--extracts_output_dir");
        args.append().set_string((outputDir_m / "vtk_extracts").string());

        if (experimentName_m) {
            args.append().set_string("--experiment_name");
            args.append().set_string(*experimentName_m);
        }

        args.append().set_string("--live");
        args.append().set_string(catalystLive_m);

        args.append().set_string("--steer");
        args.append().set_string(catalystSteer_m);

        args.append().set_string("--steer_channel_names");

        if (!pipeline_m || steerEnabled_m)
            initializeSteeringProxy();
        if (pipeline_m && steerEnabled_m) {
            args.append().set_string("--ippl-steering-dir");
            args.append().set_string(resourceDir_m.string());
        }
        if (pipeline_m) {
            for (const auto& argument : pipeline_m->arguments) {
                args.append().set_string(argument);
            }
        }

        catalystInfo_m << level4
                       << "::Initialize()   Printing Conduit `node_m` instance passed to "
                          "catalyst_initialize() =>"
                       << endl;
        catalystInfo_m << level4 << node_m.to_yaml() << endl;

        catalyst_status err = catalyst_initialize(conduit_cpp::c_node(&node_m));
        if (err != catalyst_status_ok) {
            catalystInfo_m << level4 << "::Initialize()   Catalyst initialization failed." << endl;
            throw IpplException("Stream::InSitu::CatalystAdaptor::Initialize()",
                                "Failed to initialize Catalyst!!!");
        } else {
            catalystInfo_m << level4 << "::Initialize()   Catalyst initialized successfully."
                           << endl;
        }

        // Reset node_m (scripts are consumed by catalyst_initialize).
        // Channel tree will be built on first Execute() and reused thereafter.
        node_m.reset();
        channelsBuilt_m = false;
        initialized_m   = true;

        catalystInfo_m
            << level4
            << "::Initialize()  DONE============================================================= 1"
            << endl;
    }

    inline void CatalystAdaptor::initializeSteeringProxy() {
        std::filesystem::path proxyPath = outputDir_m / "catalyst_proxy.xml";
        bool useExistingProxy           = false;
        if (const char* proxyPathEnv = std::getenv("IPPL_CATALYST_PROXY_PATH");
            !pipeline_m && proxyPathEnv && *proxyPathEnv) {
            proxyPath        = proxyPathEnv;
            useExistingProxy = true;
        } else if (const char* legacyProxyPathEnv = std::getenv("CATALYST_PROXYS_PATH");
                   !pipeline_m && legacyProxyPathEnv && *legacyProxyPathEnv) {
            proxyPath        = legacyProxyPathEnv;
            useExistingProxy = true;
            catalystWarn_m << "CATALYST_PROXYS_PATH is deprecated; use "
                              "IPPL_CATALYST_PROXY_PATH instead."
                           << endl;
        }

        std::string cfgYaml;
        if (const char* cfg_env = std::getenv("IPPL_PROXY_CONFIG_YAML"); !pipeline_m && cfg_env) {
            if (std::filesystem::exists(cfg_env)) {
                cfgYaml = std::string(cfg_env);
            } else {
                catalystInfo_m << level4
                               << "::Initialize() IPPL_PROXY_CONFIG_YAML set but file not found: '"
                               << cfg_env << "', using default." << endl;
            }
        }
        if (!pipeline_m && cfgYaml.empty()) {
            auto default_cfgYaml = (resourceDir_m / "proxy_default_config.yaml").string();
            if (std::filesystem::exists(default_cfgYaml)) {
                cfgYaml = std::move(default_cfgYaml);
            }
        }

        proxyWriter_m.initialize(proxyPath, cfgYaml, !pipeline_m);
        if (steerEnabled_m) {
            SteerInitVisitor steerInitV{*this};
            steerRegistry_m->forEach(steerInitV);
        }
        const bool generateProxy = !useExistingProxy && proxyOption_m != "OFF";
        int proxyReady           = 1;

        if (ippl::Comm->rank() == 0) {
            if (useExistingProxy) {
                proxyReady = std::filesystem::is_regular_file(proxyPath) ? 1 : 0;
            } else if (generateProxy) {
                const ProxyWriter::ScalarControls noLabels;
                proxyReady = proxyWriter_m.produceUnified(
                    "SteerableParameters_SCALARS", "SteerableParameters",
                    pipeline_m ? pipeline_m->steeringLabels : noLabels);
            } else {
                proxyReady = std::filesystem::is_regular_file(proxyPath) ? 1 : 0;
            }
        }

#if defined(MPI_VERSION)
        MPI_Bcast(&proxyReady, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Barrier(MPI_COMM_WORLD);
#endif

        if ((useExistingProxy || generateProxy) && !proxyReady) {
            throw IpplException(
                "Stream::InSitu::CatalystAdaptor::Initialize()",
                "Could not create or read Catalyst proxy XML: " + proxyPath.string());
        }

        if (proxyReady) {
            node_m["catalyst/proxies/proxy_/filename"].set(proxyPath.string());
        } else if (steerEnabled_m) {
            catalystWarn_m << "Steering is enabled without a Catalyst proxy XML because "
                              "IPPL_CATALYST_PROXY_OPTION=OFF and no existing proxy was found at "
                           << proxyPath.string() << endl;
        }

        if (proxyOption_m == "PRODUCE_ONLY") {
            throw IpplException("Stream::InSitu::CatalystAdaptor",
                                "write_proxy_only_run: proxy available at " + proxyPath.string());
        }
    }

    inline void CatalystAdaptor::Execute(int cycle, double time,
                                         int rank /* default = ippl::Comm->rank() */) {
        if (!visEnabled_m)
            return;

        catalystInfo_m
            << level4
            << "::Execute() START =============================================================== 0"
            << endl;

        static IpplTimings::TimerRef TMRcatalyst_execute =
            IpplTimings::getTimer("catalyst_execute");
        static IpplTimings::TimerRef TMRchannelExecute = IpplTimings::getTimer("channelExecute");
        static IpplTimings::TimerRef TMRexecSteerVisitor =
            IpplTimings::getTimer("execSteerVisitor");

        // Build channel tree on first Execute (after catalyst_initialize
        // consumed the scripts node).
        if (!channelsBuilt_m) {
            for (auto& ch : channels_m) {
                ch->init(node_m, rank);
            }
            channelsBuilt_m = true;

            if (cycle == 0) {
#if defined(MPI_VERSION)
                MPI_Barrier(MPI_COMM_WORLD);
                catalystInfo_m << level4
                               << "::Execute() [rank = 0]  Printing first Conduit Node ==>" << endl;
                if (catalystInfo_m.getOutputLevel() >= 4 && ippl::Comm->rank() == 0)
                    node_m.print();
                MPI_Barrier(MPI_COMM_WORLD);
#endif
            }
        }

        // Update state
        auto state = node_m["catalyst/state"];
        state["cycle"].set(cycle);
        state["time"].set(time);
        state["domain_id"].set(rank);

        // Execute channels (deep-copy dynamic data into persistent mirrors)
        IpplTimings::startTimer(TMRchannelExecute);
        for (auto& ch : channels_m) {
            ch->execute(node_m, cycle, time, rank);
        }
        IpplTimings::stopTimer(TMRchannelExecute);

        // Steering forward
        IpplTimings::startTimer(TMRexecSteerVisitor);
        if (steerEnabled_m) {
            SteerForwardVisitor steerV{*this};
            steerRegistry_m->forEach(steerV);
        }
        IpplTimings::stopTimer(TMRexecSteerVisitor);

        // catalyst_execute
        catalystInfo_m << level4 << "::Execute()::catalyst_execute() ==>" << endl;
        IpplTimings::startTimer(TMRcatalyst_execute);
        catalyst_status err = catalyst_execute(conduit_cpp::c_node(&node_m));
        IpplTimings::stopTimer(TMRcatalyst_execute);

        if (err != catalyst_status_ok) {
            std::cerr << "::Execute()   Failed to execute Catalyst (runtime path): " << err
                      << std::endl;
        }

        // Steering fetch
        if (steerEnabled_m) {
            static IpplTimings::TimerRef TMRfetchResult =
                IpplTimings::getTimer("fetchSteerParameters");
            IpplTimings::startTimer(TMRfetchResult);

            fetchResults();
            SteerFetchVisitor fetchV{*this};
            if (err == catalyst_status_ok && !resultFieldsPath_m.empty())
                steerRegistry_m->forEach(fetchV);

            IpplTimings::stopTimer(TMRfetchResult);
        }

        // NO viewRegistry_m.clear(), NO node_m.reset().
        // The Conduit tree and all staging buffers persist across steps.

        catalystInfo_m
            << level4
            << "::Execute()  DONE =============================================================== 1"
            << endl;
    }

    inline void CatalystAdaptor::Finalize() {
        if (!visEnabled_m)
            return;

        conduit_cpp::Node node;
        catalyst_status err = catalyst_finalize(conduit_cpp::c_node(&node_m));
        if (err != catalyst_status_ok) {
            std::cerr << "Failed to finalize Catalyst: " << err << std::endl;
        }
        initialized_m   = false;
        channelsBuilt_m = false;
        node_m.reset();
        viewRegistry_m.clear();
    }

    // =====================================================================================
    // New channel-based API
    // =====================================================================================

    template <unsigned Dim>
    MeshChannelHandle CatalystAdaptor::addMeshChannel(const std::string& name,
                                                      const UniformCartesian<double, Dim>& mesh,
                                                      const FieldLayout<Dim>& layout, int nghost,
                                                      bool useGhostMasks) {
        auto ch = std::make_shared<MeshChannelT<Dim>>(name, mesh, layout, nghost, useGhostMasks);
        channels_m.push_back(ch);
        catalystInfo_m << level4 << "::addMeshChannel('" << name << "', Dim=" << Dim
                       << ", nghost=" << nghost << ")" << endl;
        return MeshChannelHandle(std::static_pointer_cast<void>(ch), Dim);
    }

    template <unsigned Dim>
    MeshChannelHandle CatalystAdaptor::addMeshBlock(const std::string& parentName,
                                                    const std::string& blockName,
                                                    const UniformCartesian<double, Dim>& mesh,
                                                    const FieldLayout<Dim>& layout, int nghost,
                                                    bool useGhostMasks,
                                                    GeometryPolicy geometryPolicy) {
        auto ch = std::make_shared<MeshChannelT<Dim>>(blockName, mesh, layout, nghost,
                                                      useGhostMasks, geometryPolicy, parentName);
        channels_m.push_back(ch);
        catalystInfo_m << level4 << "::addMeshBlock(parent='" << parentName << "', block='"
                       << blockName << "', Dim=" << Dim << ", nghost=" << nghost << ", geometry="
                       << (geometryPolicy == GeometryPolicy::Static ? "Static" : "Dynamic") << ")"
                       << endl;
        return MeshChannelHandle(std::static_pointer_cast<void>(ch), Dim);
    }

    template <typename T>
        requires std::derived_from<std::decay_t<T>, ParticleBaseBase>
    ParticleChannelHandle CatalystAdaptor::addParticleChannel(const std::string& name,
                                                              const T& pc) {
        if (initialized_m) {
            throw IpplException("CatalystAdaptor::addParticleChannel",
                                "Register channels before Initialize().");
        }
        if (name.empty() || particleAttributeSources_m.contains(name)) {
            throw IpplException("CatalystAdaptor::addParticleChannel",
                                "Empty or duplicate particle channel name: " + name);
        }
        particleAttributeSources_m.emplace(name, [&pc] {
            std::vector<std::string> names;
            pc.forAllAttributes([&]<typename Attributes>(const Attributes& attributes) {
                for (const auto* attribute : attributes) {
                    if (!pc.isBuiltinAttribute(attribute)) {
                        names.push_back(attribute->get_name());
                    }
                }
            });
            std::sort(names.begin(), names.end());
            return names;
        });
        auto ch = std::make_shared<ParticleChannel>(
            name, const_cast<void*>(static_cast<const void*>(&pc)));
        auto* raw = ch.get();

        // A region is one uniform cell, including when the rank owns no particles.
        // RegionLayout already keeps the decomposition on the host.
        auto updateRegions = [&pc](conduit_cpp::Node& channel, int rank, bool initialize) {
            if constexpr (has_getRegionLayout_v<typename T::Layout_t>) {
                auto writeBox = [&](const char* name, const auto& region) {
                    auto data   = channel[std::string("data/") + name];
                    auto coords = data["coordsets/bound_helper_coords"];
                    if (initialize) {
                        channel[std::string("assembly/") + name].set_string(name);
                        data["type"].set_string("mesh");
                        coords["type"].set_string("uniform");
                        data["topologies/bound_helper_topo/type"].set_string("uniform");
                        data["topologies/bound_helper_topo/coordset"].set_string(
                            "bound_helper_coords");
                    }
                    constexpr const char* dims[]     = {"dims/i", "dims/j", "dims/k"};
                    constexpr const char* origins[]  = {"origin/x", "origin/y", "origin/z"};
                    constexpr const char* spacings[] = {"spacing/dx", "spacing/dy", "spacing/dz"};
                    for (unsigned d = 0; d < T::Layout_t::dim && d < 3; ++d) {
                        if (initialize)
                            coords[dims[d]].set(2);
                        coords[origins[d]].set(region[d].min());
                        coords[spacings[d]].set(region[d].max() - region[d].min());
                    }
                };
                const auto& layout = pc.getLayout().getRegionLayout();
                writeBox("boundingbox", layout.getDomain());
                if constexpr (requires { layout.gethLocalRegions(); }) {
                    writeBox("rankdomain", layout.gethLocalRegions()(rank));
                    if (initialize) {
                        auto owner = channel["data/rankdomain/fields/RankID"];
                        owner["association"].set_string("element");
                        owner["topology"].set_string("bound_helper_topo");
                        owner["values"].set(rank);
                    }
                }
            }
        };

        // Type-specific init function: builds multimesh, allocates mirrors,
        // sets Conduit external pointers on first Execute and after count changes.
        raw->setInitFn([this, name, &pc, raw, updateRegions](conduit_cpp::Node& channel, int rank,
                                                             Inform& info) {
            const size_t localNum = pc.getLocalNum();
            const auto& selection = getParticleAttributeSelection(name);
            channel["type"].set_string("multimesh");
            channel["assembly/particles"] = "particles";

            auto data = channel["data/particles"];
            data["type"].set_string("mesh");

            // Persistent iota + rank_id
            auto& iota   = const_cast<Kokkos::View<int64_t*, Kokkos::HostSpace>&>(raw->iota_m);
            auto& rankId = const_cast<Kokkos::View<int*, Kokkos::HostSpace>&>(raw->rankId_m);
            if (iota.extent(0) != localNum) {
                Kokkos::resize(iota, localNum);
            }
            if (selection.includesRankIds() && rankId.extent(0) != localNum) {
                Kokkos::resize(rankId, localNum);
            }
            for (size_t i = 0; i < localNum; ++i) {
                iota(i) = static_cast<int64_t>(i);
                if (selection.includesRankIds()) {
                    rankId(i) = rank;
                }
            }

            // Coordset + topology
            data["coordsets/p_explicit_coords/type"].set_string("explicit");
            data["topologies/p_unstructured_topo/coordset"].set_string("p_explicit_coords");
            data["topologies/p_unstructured_topo/type"].set_string("unstructured");
            data["topologies/p_unstructured_topo/elements/shape"].set_string("point");
            data["topologies/p_unstructured_topo/elements/connectivity"].set_external(iota.data(),
                                                                                      localNum);

            // R host mirror (persistent)
            using RAttrib_t = std::remove_reference_t<decltype(pc.R)>;
            using RHost_t   = typename RAttrib_t::host_mirror_type;
            RHost_t RHost;
            if (auto* previous = viewRegistry_m.find<RHost_t>(name + "_R")) {
                RHost = *previous;
            }
            if (RHost.extent(0) != localNum) {
                Kokkos::resize(RHost, localNum);
            }
            Kokkos::deep_copy(RHost, pc.R.getView());
            viewRegistry_m.set(name + "_R", RHost);

            constexpr unsigned ParticleDim = particle_dim_v<T>;
            static constexpr size_t R_stride =
                sizeof(std::remove_pointer_t<decltype(RHost.data())>);

            if (localNum > 0) {
                data["coordsets/p_explicit_coords/values/x"].set_external(&RHost.data()[0][0],
                                                                          localNum, 0, R_stride);
                if constexpr (ParticleDim >= 2) {
                    data["coordsets/p_explicit_coords/values/y"].set_external(
                        &RHost.data()[0][1], localNum, 0, R_stride);
                }
                if constexpr (ParticleDim >= 3) {
                    data["coordsets/p_explicit_coords/values/z"].set_external(
                        &RHost.data()[0][2], localNum, 0, R_stride);
                }
            }

            if (localNum == 0) {
                using Component    = typename RAttrib_t::value_type::value_type;
                const char* axes[] = {"x", "y", "z"};
                for (unsigned d = 0; d < ParticleDim && d < 3; ++d) {
                    data[std::string("coordsets/p_explicit_coords/values/") + axes[d]].set_external(
                        static_cast<Component*>(nullptr), 0);
                }
            }

            // RankID field
            auto fields = data["fields"];
            if (selection.includesRankIds()) {
                auto rankField = fields["RankID"];
                rankField["association"].set_string("vertex");
                rankField["topology"].set_string("p_unstructured_topo");
                rankField["volume_dependent"].set_string("false");
                if (localNum > 0) {
                    rankField["values"].set_external(rankId.data(), localNum);
                } else {
                    rankField["values"].set_external(static_cast<int*>(nullptr), 0);
                }
                data["metadata/vtk_fields/RankID/attribute_type"].set_string("ProcessIds");
            }

            // ID field (if enabled)
            if constexpr (T::EnableIDs) {
                if (selection.includesParticleIds()) {
                    using IDAttrib_t = std::remove_reference_t<decltype(pc.ID)>;
                    using IDHost_t   = typename IDAttrib_t::host_mirror_type;
                    IDHost_t IDHost;
                    if (auto* previous = viewRegistry_m.find<IDHost_t>(name + "_ID")) {
                        IDHost = *previous;
                    }
                    if (IDHost.extent(0) != localNum) {
                        Kokkos::resize(IDHost, localNum);
                    }
                    Kokkos::deep_copy(IDHost, pc.ID.getView());
                    viewRegistry_m.set(name + "_ID", IDHost);

                    auto idField = fields["ParticleIDs"];
                    idField["association"].set_string("vertex");
                    idField["topology"].set_string("p_unstructured_topo");
                    idField["volume_dependent"].set_string("false");
                    if (localNum > 0) {
                        idField["values"].set_external(IDHost.data(), localNum);
                    } else {
                        using id_value_t = typename IDHost_t::value_type;
                        idField["values"].set_external(static_cast<id_value_t*>(nullptr), 0);
                    }
                    data["metadata/vtk_fields/ParticleIDs/attribute_type"].set_string("GlobalIds");
                }
            }

            // Position field (references RHost)
            auto R_field = fields["position"];
            R_field["association"].set_string("vertex");
            R_field["topology"].set_string("p_unstructured_topo");
            R_field["volume_dependent"].set_string("false");
            if (localNum > 0) {
                R_field["values/x"].set_external(&RHost.data()[0][0], localNum, 0, R_stride);
                if constexpr (ParticleDim >= 2) {
                    R_field["values/y"].set_external(&RHost.data()[0][1], localNum, 0, R_stride);
                }
                if constexpr (ParticleDim >= 3) {
                    R_field["values/z"].set_external(&RHost.data()[0][2], localNum, 0, R_stride);
                }
            }

            if (localNum == 0) {
                using Component    = typename RAttrib_t::value_type::value_type;
                const char* axes[] = {"x", "y", "z"};
                for (unsigned d = 0; d < ParticleDim && d < 3; ++d) {
                    R_field[std::string("values/") + axes[d]].set_external(
                        static_cast<Component*>(nullptr), 0);
                }
            }

            // User-defined attributes (persistent mirrors via prepareConduitNode)
            pc.forAllAttributes([&]<typename Attributes>(const Attributes& atts) {
                for (auto* attribute : atts) {
                    if (!pc.isBuiltinAttribute(attribute)
                        && selection.selects(attribute->get_name())) {
                        attribute->prepareConduitNode(localNum, fields, info);
                    }
                }
            });

            updateRegions(channel, rank, true);

            // Publish the assembly entry only with its optional data block.
            if (raw->hasTransform()) {
                channel["assembly/transform"] = "transform";
                const auto& td                = *raw->transform();
                auto data_tf                  = channel["data/transform"];
                data_tf["type"].set_string("mesh");
                data_tf["coordsets/tf_coords/type"].set_string("explicit");
                data_tf["coordsets/tf_coords/values/x"].set(0.0);
                data_tf["coordsets/tf_coords/values/y"].set(0.0);
                data_tf["coordsets/tf_coords/values/z"].set(0.0);
                data_tf["topologies/tf_topo/coordset"].set_string("tf_coords");
                data_tf["topologies/tf_topo/type"].set_string("unstructured");
                data_tf["topologies/tf_topo/elements/shape"].set_string("point");
                data_tf["topologies/tf_topo/elements/connectivity"].set(0);

                auto setVec3Field = [&](const std::string& fieldName,
                                        const ippl::Vector<double, 3>& v) {
                    auto f = data_tf[std::string("fields/") + fieldName];
                    f["association"].set_string("vertex");
                    f["topology"].set_string("tf_topo");
                    f["volume_dependent"].set_string("false");
                    f["values/x"].set(v[0]);
                    f["values/y"].set(v[1]);
                    f["values/z"].set(v[2]);
                };
                setVec3Field("BunchOrigin", td.origin);
                setVec3Field("BunchRotRow0", td.rows[0]);
                setVec3Field("BunchRotRow1", td.rows[1]);
                setVec3Field("BunchRotRow2", td.rows[2]);
                setVec3Field("BunchInvOrigin", td.invOrigin);
                setVec3Field("BunchInvRotRow0", td.invRows[0]);
                setVec3Field("BunchInvRotRow1", td.invRows[1]);
                setVec3Field("BunchInvRotRow2", td.invRows[2]);
            }

            raw->lastLocalNum_m = localNum;
            info << level4 << "  ParticleChannel '" << name << "' initialized (" << localNum
                 << " particles)" << endl;
        });

        // Type-specific execute function: deep-copy into persistent mirrors.
        // Called every Execute().
        raw->setExecuteFn([this, name, &pc, raw, updateRegions](conduit_cpp::Node& channel,
                                                                int rank, Inform& info) {
            const size_t localNum = pc.getLocalNum();
            const auto& selection = getParticleAttributeSelection(name);

            // Rebuild when particle storage changes or the first transform is added.
            const bool transformAdded = raw->hasTransform() && !channel.has_path("data/transform");
            if (localNum != raw->lastLocalNum_m || transformAdded) {
                catalystInfo_m << level4 << "  ParticleChannel '" << name << "' rebuilding for "
                               << localNum << " particles"
                               << (transformAdded ? " and a new transform" : "") << endl;
                channel.reset();
                raw->initFn_m(channel, rank, info);
                return;
            }

            updateRegions(channel, rank, false);

            // Deep-copy R into persistent mirror
            using RAttrib_t = std::remove_reference_t<decltype(pc.R)>;
            using RHost_t   = typename RAttrib_t::host_mirror_type;
            auto* RHost     = viewRegistry_m.find<RHost_t>(name + "_R");
            if (RHost) {
                Kokkos::deep_copy(*RHost, pc.R.getView());
            }

            // Deep-copy ID (if enabled)
            if constexpr (T::EnableIDs) {
                using IDHost_t =
                    typename std::remove_reference_t<decltype(pc.ID)>::host_mirror_type;
                auto* IDHost = viewRegistry_m.find<IDHost_t>(name + "_ID");
                if (selection.includesParticleIds() && IDHost) {
                    Kokkos::deep_copy(*IDHost, pc.ID.getView());
                }
            }

            // Deep-copy selected user-defined attributes
            pc.forAllAttributes([&]<typename Attributes>(const Attributes& atts) {
                for (auto* attribute : atts) {
                    if (!pc.isBuiltinAttribute(attribute)
                        && selection.selects(attribute->get_name())) {
                        attribute->updateConduitData();
                    }
                }
            });

            // Update transform block values (if present)
            if (raw->hasTransform()) {
                const auto& td    = *raw->transform();
                auto data_tf      = channel["data/transform"];
                auto setVec3Field = [&](const std::string& fieldName,
                                        const ippl::Vector<double, 3>& v) {
                    data_tf[std::string("fields/") + fieldName + "/values/x"].set(v[0]);
                    data_tf[std::string("fields/") + fieldName + "/values/y"].set(v[1]);
                    data_tf[std::string("fields/") + fieldName + "/values/z"].set(v[2]);
                };
                setVec3Field("BunchOrigin", td.origin);
                setVec3Field("BunchRotRow0", td.rows[0]);
                setVec3Field("BunchRotRow1", td.rows[1]);
                setVec3Field("BunchRotRow2", td.rows[2]);
                setVec3Field("BunchInvOrigin", td.invOrigin);
                setVec3Field("BunchInvRotRow0", td.invRows[0]);
                setVec3Field("BunchInvRotRow1", td.invRows[1]);
                setVec3Field("BunchInvRotRow2", td.invRows[2]);
            }
        });

        channels_m.push_back(ch);
        catalystInfo_m << level4 << "::addParticleChannel('" << name
                       << "', type=" << typeid(T).name() << ")" << endl;
        return ParticleChannelHandle(raw);
    }

    inline void CatalystAdaptor::refresh(const std::string& label) {
        if (!visEnabled_m)
            return;
        for (auto& ch : channels_m) {
            auto* arr = ch->findArray(label);
            if (arr) {
                Inform info("CatalystAdaptor");
                arr->refresh(ippl::Comm->rank(), info);
                return;
            }
        }
        catalystWarn_m << "::refresh() label not found: '" << label << "'" << endl;
    }

    // =====================================================================================
    // Particle Attribute Selection, edfine which attributes are made availlabe
    // =====================================================================================

    inline void CatalystAdaptor::setParticleAttributeSelection(
        const std::string& label, ParticleAttributeSelection selection) {
        if (initialized_m) {
            throw IpplException(
                "CatalystAdaptor::setParticleAttributeSelection",
                "Configure particle attributes before Initialize(), or after Finalize().");
        }
        if (label.empty()) {
            throw IpplException("CatalystAdaptor::setParticleAttributeSelection",
                                "Empty channel label.");
        }
        particleAttributeSelections_m.insert_or_assign(label, std::move(selection));
    }

    inline const ParticleAttributeSelection& CatalystAdaptor::getParticleAttributeSelection(
        const std::string& label) const {
        static const auto DEFAULT_SELECTION = ParticleAttributeSelection::all();
        const auto it                       = particleAttributeSelections_m.find(label);
        return it == particleAttributeSelections_m.end() ? DEFAULT_SELECTION : it->second;
    }

    inline void CatalystAdaptor::validateParticleAttributeSelections() const {
        std::map<std::string, std::vector<std::string>> particleAttributeNames;
        for (const auto& [label, source] : particleAttributeSources_m) {
            particleAttributeNames.emplace(label, source());
        }
        std::string error;
        for (const auto& [label, selection] : particleAttributeSelections_m) {
            if (!particleAttributeNames.contains(label)) {
                error = "Selection refers to an unknown particle channel: '" + label + "'";
                break;
            }
        }

        // Compare effective policies and schemas, irrespective of registration or request order.
        std::string signature;
        auto append = [&](const std::string& value) {
            signature += std::to_string(value.size()) + ":" + value;
        };
        for (const auto& [label, names] : particleAttributeNames) {
            const auto& selection = getParticleAttributeSelection(label);
            const auto reason     = selection.validationError(names);
            if (!reason.empty() && error.empty()) {
                error = "Particle channel '" + label + "': " + reason;
            }
            append(label);
            append(std::to_string(static_cast<int>(selection.mode())));
            append(selection.includesParticleIds() ? "ids" : "no ids");
            append(selection.includesRankIds() ? "ranks" : "no ranks");
            append(std::to_string(selection.names().size()));
            for (const auto& name : selection.names())
                append(name);
            append(std::to_string(names.size()));
            for (const auto& name : names)
                append(name);
        }
        if (signature.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            error = "Particle attribute configuration is too large for MPI validation.";
        }

        // Every rank must reject invalid configuration before Catalyst enters collectives.
        int invalid = !error.empty();
        MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (invalid) {
            throw IpplException("CatalystAdaptor::Initialize",
                                error.empty()
                                    ? "Invalid particle attribute selection on another MPI rank."
                                    : error);
        }
        int length = static_cast<int>(signature.size());
        MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
        std::string reference = signature;
        reference.resize(length);
        MPI_Bcast(reference.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
        invalid = reference != signature;
        MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (invalid) {
            throw IpplException("CatalystAdaptor::Initialize",
                                "Particle attribute names or selections differ between MPI ranks.");
        }
    }

}  // namespace ippl
