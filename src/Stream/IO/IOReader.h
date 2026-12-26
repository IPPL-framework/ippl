#ifndef IPPL_IO_READER_H
#define IPPL_IO_READER_H
#if !defined(IPPL_ENABLE_OPENPMD) && !defined(IPPL_ENABLE_H5HUT)
#error "Enable openPMD or H5hut in IPPL to use IOReader"
#endif

#include <memory>
#include <mpi.h>
#include <string_view>

#include "Stream/IO/detail/Sources.h"

namespace ippl {
    /**
     * Read IPPL file output into owned host arrays. open/read/close are collective;
     * info/inspect use cached metadata and can be called locally after open(). All ranks
     * read the same component but may request different regions, including empty ones.
     */
    class IOReader {
    public:
        /// Accept a series directory or a standalone H5Part file. For a file, use
        /// species "particles", physical scalar dataset names and component "".
        /// No unit conversion is applied. Step time and dt come from Float64
        /// attributes TIME and DT. Missing values and unknown SI scales are NaN.
        IOReader(std::filesystem::path path, MPI_Comm communicator);
        ~IOReader();
        IOReader(const IOReader&)            = delete;
        IOReader& operator=(const IOReader&) = delete;
        void open();
        IOSeriesInfo info() const;
        IterationInfo inspect(std::uint64_t step) const;
        /// Cached standalone attributes. A length-one numeric array reads as a scalar.
        H5hutAttributes fileAttributes() const;
        H5hutAttributes stepAttributes(std::uint64_t step) const;

        /// Collectively retain steps [0, keepSteps) in an exclusively owned standalone file.
        /// Rank zero compacts to a sibling file and atomically replaces the original.
        /// The caller selects the prefix and must close this reader before appending.
        void rewind(std::uint64_t keepSteps);

        template <class T>
        std::vector<T> readParticleComponent(std::uint64_t step, std::string_view species,
                                             std::string_view record, std::string_view component,
                                             std::uint64_t offset, std::uint64_t count) {
            return std::get<std::vector<T>>(read(step, species, record, component,
                                                 {{offset}, {count}}, detail::io::dataType<T>(),
                                                 false));
        }
        template <class T>
        std::vector<T> readFieldComponent(std::uint64_t step, std::string_view record,
                                          std::string_view component, const Chunk& region) {
            return std::get<std::vector<T>>(
                read(step, {}, record, component, region, detail::io::dataType<T>(), true));
        }
        void close();

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_m;
        detail::io::Buffer read(std::uint64_t step, std::string_view species,
                                std::string_view record, std::string_view component,
                                const Chunk& region, DataType type, bool field);
    };
}  // namespace ippl
#endif
