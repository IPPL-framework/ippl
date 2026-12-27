#ifndef IPPL_IO_READER_H
#define IPPL_IO_READER_H
#if !defined(IPPL_ENABLE_OPENPMD) && !defined(IPPL_ENABLE_H5HUT)
#error "Enable openPMD or H5hut in IPPL to use IOReader"
#endif

#include <array>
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
#ifdef IPPL_ENABLE_H5HUT
        struct TriangleMesh {
            std::vector<std::array<double, 3>> vertices;
            std::vector<std::array<std::int64_t, 3>> triangles;
        };

        /// Collectively load level zero of H5Fed triangle mesh "0" on every rank.
        /// Preserve file order and units. Connectivity indexes the returned vertex rows.
        static TriangleMesh readTriangleMesh(const std::filesystem::path& path, MPI_Comm comm);
#endif

        /// Accept a series directory or a standalone H5Part or H5Block file.
        /// H5Part uses species "particles", physical dataset names and component "".
        /// H5Block uses physical field names, "" for scalars and x/y/z for vectors.
        /// Origin is the first sample position without a half-cell shift. Missing
        /// origin, spacing, SI scales and times are NaN. No unit conversion is applied.
        /// Step time and dt use TIME and DT, with time as a fallback for H5Block.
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

        /// Collectively retain steps [0, keepSteps) in an exclusively owned standalone H5Part file.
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
        /// Specify zero-based offsets and extents in axis order (x,y,z for H5Block).
        /// Returned host values are last-index-fastest, including for standalone files.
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
