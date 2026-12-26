#ifndef IPPL_IO_WRITER_H
#define IPPL_IO_WRITER_H
#if !defined(IPPL_ENABLE_OPENPMD) && !defined(IPPL_ENABLE_H5HUT)
#error "Enable openPMD or H5hut in IPPL to use IOWriter"
#endif

#include <memory>
#include <mpi.h>
#include <string_view>

#include "Stream/IO/detail/Sources.h"
#include "Stream/ParticleAttributeSelection.h"

namespace ippl {
    class IOWriter;

    namespace detail::io {
        template <unsigned Dim>
        std::vector<std::string> cartesianLabels() {
            static_assert(Dim >= 1 && Dim <= 3);
            const std::array<std::string, 3> axes{"x", "y", "z"};
            return {axes.begin(), axes.begin() + Dim};
        }

        template <class Value>
        RecordMetadata cartesianRecord(Units units) {
            RecordMetadata record{units, {}};
            if constexpr (Components<Value>::VECTOR)
                record.components = cartesianLabels<Components<Value>::COUNT>();
            return record;
        }
    }  // namespace detail::io

    /** Typed, borrowed attributes. The owning writer fixes registration at open(). */
    class ParticleOutputBinding {
    public:
        ParticleOutputBinding(const ParticleOutputBinding&)            = delete;
        ParticleOutputBinding& operator=(const ParticleOutputBinding&) = delete;

        /// Use Cartesian component labels for vectors and no labels for scalars.
        template <class Attribute>
        void bind(const Attribute& attribute, Units units) {
            bind(attribute, detail::io::cartesianRecord<typename Attribute::value_type>(units));
        }
        template <class Attribute>
        void bind(std::string_view name, const Attribute& attribute, Units units) {
            bind(name, attribute,
                 detail::io::cartesianRecord<typename Attribute::value_type>(units));
        }
        template <class Attribute>
        void bind(const Attribute& attribute, RecordMetadata metadata) {
            addAttribute(attribute.get_name(),
                         detail::io::attributeSource(attribute, std::move(metadata)));
        }
        /** Bind an attribute under a different record name, e.g. "weighting". */
        template <class Attribute>
        void bind(std::string_view name, const Attribute& attribute, RecordMetadata metadata) {
            addAttribute(std::string(name),
                         detail::io::attributeSource(attribute, std::move(metadata)));
        }

        /// Borrow a named scalar or Cartesian vector column. The array object must
        /// outlive the binding. Its length must match the local positions at each write.
        template <class Array>
        void bindBuffer(std::string name, Array& array, Units units) {
            using Value = detail::io::BufferValue<Array>;
            auto source =
                detail::io::bufferSource(name, array, detail::io::cartesianRecord<Value>(units));
            addAttribute(std::move(name), std::move(source));
        }

        /// Supply the optional built-in ID column for buffered particles.
        template <class Array>
        void bindIds(Array& ids) {
            using Value = detail::io::BufferValue<Array>;
            static_assert(std::is_integral_v<Value>, "Particle IDs must be integers");
            detail::io::require(!frozen_m && !attributes_m,
                                "IDs require an unfrozen buffered species");
            auto source = detail::io::bufferSource("id", ids, {Units::dimensionless(), {}});
            detail::io::require(records_m.emplace("id", std::move(source)).second,
                                "Duplicate particle IDs");
        }

        /// Widen an integer attribute while packing, preserving its registered identity.
        template <class Output, class Attribute>
        void bindAs(std::string_view name, const Attribute& attribute, RecordMetadata metadata) {
            addAttribute(std::string(name),
                         detail::io::attributeSource<Output>(attribute, std::move(metadata)));
        }

        /// Broadcast a scalar into each local output chunk. The value is copied at binding.
        /// Selection uses the supplied name, which must not shadow a registered attribute.
        template <class T>
        void bindConstant(std::string name, T value, Units units) {
            using namespace detail::io;
            RecordSource source{{dataType<T>(), {units, {}}},
                                1,
                                false,
                                nullptr,
                                [name] {
                                    return name;
                                },
                                count_m,
                                [value](unsigned, const Chunk& chunk, ArrayOrder) -> Buffer {
                                    return std::vector<T>(chunk.extent[0], value);
                                }};
            addAttribute(std::move(name), std::move(source));
        }

    private:
        friend class IOWriter;
        ParticleOutputBinding() = default;
        void addAttribute(std::string name, detail::io::RecordSource source);
        bool frozen_m = false;
        ParticleAttributeSelection selection_m;
        std::function<std::vector<std::pair<const void*, std::string>>()> attributes_m;
        std::function<std::uint64_t()> count_m;
        std::map<std::string, detail::io::RecordSource> records_m;
    };

    /**
     * Synchronous output on the supplied communicator. Bindings borrow their sources;
     * keep those objects alive at stable addresses until close(). Reallocation is allowed.
     * All ranks call open/write/flush/close in the same order, before MPI finalization.
     */
    class IOWriter {
    public:
        explicit IOWriter(MPI_Comm communicator)
            : IOWriter(IOOptions{}, communicator) {}
        IOWriter(IOOptions options, MPI_Comm communicator);
        /// The resolved series path, including the default when no path was supplied.
        const std::filesystem::path& directory() const;
        ~IOWriter();
        IOWriter(const IOWriter&)            = delete;
        IOWriter& operator=(const IOWriter&) = delete;

        template <class ParticleContainer>
        ParticleOutputBinding& addParticles(std::string speciesName,
                                            const ParticleContainer& particles,
                                            PositionMetadata positions) {
            using Vector = typename ParticleContainer::vector_type;
            static_assert(Vector::dim >= 1 && Vector::dim <= 3);
            auto binding     = std::unique_ptr<ParticleOutputBinding>(new ParticleOutputBinding);
            binding->count_m = [&particles] {
                return particles.getLocalNum();
            };
            binding->attributes_m = [&particles] {
                std::vector<std::pair<const void*, std::string>> result;
                particles.forAllAttributes([&](const auto& attributes) {
                    for (const auto* attribute : attributes)
                        if (!particles.isBuiltinAttribute(attribute))
                            result.emplace_back(dynamic_cast<const void*>(attribute),
                                                attribute->get_name());
                });
                return result;
            };
            RecordMetadata metadata{{positions.lengthUnitSI, {1, 0, 0, 0, 0, 0, 0}},
                                    detail::io::cartesianLabels<Vector::dim>(),
                                    positions.timeOffset};
            binding->records_m.emplace("position",
                                       detail::io::attributeSource(particles.R, metadata));
            if constexpr (ParticleContainer::EnableIDs)
                binding->records_m.emplace(
                    "id", detail::io::attributeSource(particles.ID, RecordMetadata{{1.0, {}}, {}}));
            return addParticleSource(std::move(speciesName), std::move(binding));
        }
        /** Borrow a contiguous host array (e.g. std::vector or std::span) or rank-one
         * Kokkos view of ippl::Vector<float/double, Dim> positions. Its current length
         * defines the local count, including zero. Register other columns with bindBuffer
         * and optional IDs with bindIds. Keep array objects alive until close(). Storage
         * may change between writes. Finish asynchronous producers before write().
         */
        template <class Array>
        ParticleOutputBinding& addBufferedParticles(std::string speciesName, Array& positions,
                                                    PositionMetadata units) {
            using Vector = detail::io::BufferValue<Array>;
            using Traits = detail::io::Components<Vector>;
            static_assert(Traits::VECTOR && std::is_floating_point_v<typename Traits::scalar_type>,
                          "Positions must be floating-point IPPL vectors");
            auto binding = std::unique_ptr<ParticleOutputBinding>(new ParticleOutputBinding);
            auto metadata =
                detail::io::cartesianRecord<Vector>({units.lengthUnitSI, {1, 0, 0, 0, 0, 0, 0}});
            metadata.timeOffset = units.timeOffset;
            auto source      = detail::io::bufferSource("position", positions, std::move(metadata));
            binding->count_m = source.size_m;
            binding->records_m.emplace("position", std::move(source));
            return addParticleSource(std::move(speciesName), std::move(binding));
        }

        /// Register a cell-centred Cartesian field. The grid scale is in metres per mesh unit.
        template <class Field>
        void addCellCenteredField(std::string recordName, const Field& field, Units units,
                                  double gridUnitSI) {
            addField(
                std::move(recordName), field,
                {detail::io::cartesianRecord<typename Field::value_type>(units), gridUnitSI,
                 detail::io::cartesianLabels<Field::dim>(), std::vector<double>(Field::dim, 0.5)});
        }

        template <class Field>
        void addField(std::string recordName, const Field& field, FieldMetadata metadata) {
            auto source = detail::io::fieldSource(recordName, field, std::move(metadata));
            addFieldSource(std::move(recordName), std::move(source));
        }
        void setParticleAttributeSelection(
            std::string_view speciesName,
            ParticleAttributeSelection selection = ParticleAttributeSelection::all());
        /// Freeze registration and open the selected output. Standalone files never use overwrite.
        /// For directory series, existing output requires
        /// IOOptions::overwrite and a recognized IPPL series.
        void open();
        /// Next contiguous step for an open standalone particle file, including on append.
        /// Uses the cached index so the caller need not inspect prior steps with IOReader.
        std::uint64_t nextParticleStep() const;
        /// Next contiguous step for an open standalone field file, including on append.
        std::uint64_t nextFieldStep() const;
        void write(const StepInfo& step);  // Source memory can be reused when this returns.
        /// Standalone H5hut files only. All ranks must supply identical attributes.
        void write(const StepInfo& step, H5hutAttributes stepAttributes,
                   H5hutAttributes fileUpdates = {});
        void flush();
        void close();

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_m;
        ParticleOutputBinding& addParticleSource(std::string name,
                                                 std::unique_ptr<ParticleOutputBinding> binding);
        void addFieldSource(std::string name, detail::io::FieldSource source);
    };
}  // namespace ippl
#endif
