#ifndef IPPL_IO_BACKEND_H
#define IPPL_IO_BACKEND_H
#include <memory>

#include "Stream/IO/detail/Common.h"
namespace ippl::detail::io {
    // The same descriptors identify the on-disk series when replacing existing output.
    inline constexpr char OPENPMD_HDF5_DESCRIPTOR[] = "IPPL_OPENPMD 1 data_%T.h5";
    inline constexpr char OPENPMD_BP5_DESCRIPTOR[]  = "IPPL_OPENPMD 2 BP5 data_%T.bp5";
    inline constexpr char H5HUT_DESCRIPTOR[]        = "IPPL_IO 1 H5HUT";

    struct ParticleData {
        ParticleInfo info_m;
        std::uint64_t local_m, offset_m;
        std::map<std::string, RecordSource> sources_m;
    };
    struct FieldData {
        FieldInfo info_m;
        Chunk owned_m;
        RecordSource source_m;
    };
    struct Snapshot {
        StepInfo step_m;
        std::vector<ParticleData> particles_m;
        std::vector<FieldData> fields_m;
        H5hutAttributes stepAttributes_m, fileUpdates_m;
    };
    class WriterBackend {
    public:
        virtual ~WriterBackend()                     = default;
        /// Preflight the logical schema before creating output or opening files.
        virtual void prepare(const Snapshot& schema) { validate(schema); }
        virtual void validate(const Snapshot&) const = 0;
        virtual void open()                          = 0;
        virtual std::uint64_t nextStandaloneStep() const { return 0; }
        virtual void write(const Snapshot&)          = 0;
        virtual void flush()                         = 0;
        virtual void close()                         = 0;
    };
    class ReaderBackend {
    public:
        IOSeriesInfo info_m;
        std::map<std::uint64_t, IterationInfo> iterations_m;
        bool standaloneFields_m = false;
        std::optional<H5hutAttributes> fileAttributes_m;
        std::map<std::uint64_t, H5hutAttributes> stepAttributes_m;
        virtual ~ReaderBackend() = default;
        virtual void open()      = 0;
        virtual Buffer read(std::uint64_t step, std::string_view species, std::string_view record,
                            std::string_view component, const Chunk&, DataType, bool field) = 0;
        virtual void close()                                                                = 0;
    };
#ifdef IPPL_ENABLE_OPENPMD
    std::unique_ptr<WriterBackend> openPMDWriter(IOOptions&, const Session&);
    std::unique_ptr<ReaderBackend> openPMDReader(const std::filesystem::path&, const Session&);
#endif
#ifdef IPPL_ENABLE_H5HUT
    std::unique_ptr<WriterBackend> h5hutWriter(IOOptions&, const Session&);
    std::unique_ptr<ReaderBackend> h5hutReader(const std::filesystem::path&, const Session&, bool);
    std::uint64_t standaloneSteps(const std::filesystem::path&);
    void inspectStandaloneFile(const std::filesystem::path&, ReaderBackend&);
    void readBlockComponent(const std::filesystem::path&, const Session&, std::uint64_t,
                            const FieldInfo&, unsigned, const Chunk&, Buffer&);
    void compactParticleFile(const std::filesystem::path&, std::uint64_t, std::uint64_t);
#endif
}  // namespace ippl::detail::io
#endif
