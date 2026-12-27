#ifndef IPPL_IO_METADATA_H
#define IPPL_IO_METADATA_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace ippl {
    enum class IOBackend {
        OpenPMD,
        H5hut
    };
    enum class OpenPMDBackend {
        HDF5,
        BP5
    };
    enum class H5hutTransferMode {
        Collective,
        Independent
    };
    struct OpenPMDSettings {
#if defined(IPPL_ENABLE_OPENPMD) && !IPPL_OPENPMD_HAVE_HDF5 && IPPL_OPENPMD_HAVE_ADIOS2
        OpenPMDBackend backend = OpenPMDBackend::BP5;
#else
        OpenPMDBackend backend = OpenPMDBackend::HDF5;
#endif
        std::string backendConfig = "{}";
    };
    /// Native H5hut attributes. Numeric scalars are stored as one-element arrays.
    using H5hutAttributes =
        std::map<std::string, std::variant<std::string, std::int64_t, double, std::vector<double>,
                                           std::vector<std::int64_t>>>;

    enum class DataType;

    /// Opt in to a standalone H5Part file for one particle species, without IPPL sidecars.
    /// Steps are contiguous from zero. Pass the file path to IOReader to read it.
    struct H5hutParticleFile {
        std::filesystem::path filename;  ///< Leaf name relative to IOOptions::directory.
        bool append = false;  ///< Require an existing compatible file instead of creating.
        /// Optional physical dataset names in component order, keyed by logical record.
        std::map<std::string, std::vector<std::string>> datasets;
        H5hutAttributes attributes;  ///< Initial file attributes, create mode only.
        /// Physical columns allowed to appear or disappear between appended steps.
        /// All other names, types and lengths retain strict append validation.
        std::map<std::string, DataType> optionalDatasets;
    };

    /// Single H5Block file, contiguous steps from zero, without IPPL series metadata.
    /// Register 3-D scalars or three-component vectors on the same mesh and layout.
    /// Geometry uses the mesh origin and spacing in mesh units without a half-cell shift.
    /// Reopen with append=true for a moving mesh. Names, types and component counts
    /// must match the last step. Supply application-specific metadata via attributes.
    struct H5hutFieldFile {
        std::filesystem::path filename;  ///< Leaf name relative to IOOptions::directory.
        bool append = false;
        H5hutAttributes attributes;  ///< Initial file attributes, create mode only.
        /// By default vectors use one native H5Block group. Map a vector record
        /// to three scalar field names here to store its components separately.
        std::map<std::string, std::array<std::string, 3>> splitVectors;
    };

    struct H5hutSettings {
        H5hutTransferMode transferMode = H5hutTransferMode::Collective;
        // Collective metadata operations (H5Pset_all_coll_metadata_ops /
        // H5Pset_coll_metadata_write); requires an H5hut built with the
        // H5SetPropFileCollMetadata API and HDF5 >= 1.10.  Default 'true'
        // mirrors openPMD's collective-metadata default; builds against
        // H5hut versions without the API fall back to independent metadata
        // with a warning.
        bool collectiveMetadata = true;
        std::optional<H5hutParticleFile> particleFile;
        std::optional<H5hutFieldFile> fieldFile;

        bool standalone() const { return particleFile || fieldFile; }
    };
    struct IOOptions {
        /// Empty selects the fixed path returned by defaultDirectory().
        std::filesystem::path directory{};
#ifdef IPPL_ENABLE_OPENPMD
        IOBackend backend = IOBackend::OpenPMD;
#else
        IOBackend backend = IOBackend::H5hut;
#endif
        double timeUnitSI        = 1.0;
        std::size_t stagingBytes = 64 * 1024 * 1024;
        OpenPMDSettings openPMD{};
        H5hutSettings h5hut{};
        /// Allow open() to delete and recreate an existing IPPL series directory, including
        /// all of its contents. Only use this for a dedicated directory with exclusive access.
        bool overwrite = false;

        std::filesystem::path defaultDirectory() const {
            return backend == IOBackend::H5hut ? "data/h5hut" : "data/pmd";
        }
    };
    struct StepInfo {
        std::uint64_t step;
        double time;
        double dt;
    };
    struct Units {
        double unitSI;
        // SI exponents: length, mass, time, current, temperature, amount, luminosity.
        std::array<double, 7> dimension;

        static constexpr Units dimensionless() { return {1.0, {}}; }
        /// The scale converts one stored velocity unit to metres per second.
        static constexpr Units velocity(double unitSI) { return {unitSI, {1, 0, -1, 0, 0, 0, 0}}; }
        /// The scale converts one stored electric field unit to volts per metre.
        static constexpr Units electricField(double unitSI) {
            return {unitSI, {1, 1, -3, -1, 0, 0, 0}};
        }
        /// The scale converts one stored charge density unit to coulombs per cubic metre.
        static constexpr Units chargeDensity(double unitSI) {
            return {unitSI, {-3, 0, 1, 1, 0, 0, 0}};
        }
    };
    struct TimeOffset {
        double constant         = 0.0;
        double timestepFraction = 0.0;
    };
    struct RecordMetadata {
        Units units;
        std::vector<std::string> components;
        TimeOffset timeOffset = {};
    };
    struct PositionMetadata {
        double lengthUnitSI;
        TimeOffset timeOffset = {};
    };
    struct FieldMetadata {
        RecordMetadata record;
        double gridUnitSI;
        std::vector<std::string> axisLabels;
        std::vector<double> samplePosition;
    };
    enum class DataType {
        INT8,
        UINT8,
        INT16,
        UINT16,
        INT32,
        UINT32,
        INT64,
        UINT64,
        FLOAT32,
        FLOAT64
    };
    struct Chunk {
        std::vector<std::uint64_t> offset;
        std::vector<std::uint64_t> extent;
    };
    struct RecordInfo {
        DataType dataType;
        RecordMetadata metadata;
    };
    struct ParticleInfo {
        std::string name;
        std::uint64_t count;
        std::map<std::string, RecordInfo> records;
    };
    struct FieldInfo {
        std::string name;
        DataType dataType;
        FieldMetadata metadata;
        std::vector<std::int64_t> indexBegin;
        std::vector<std::uint64_t> extent;
        std::vector<double> meshOrigin;
        std::vector<double> spacing;
        std::vector<double> gridGlobalOffset;
    };
    struct IterationInfo {
        StepInfo step;
        std::vector<ParticleInfo> particles;
        std::vector<FieldInfo> fields;
    };
    struct IOSeriesInfo {
        IOBackend backend;
        std::optional<OpenPMDBackend> openPMDBackend;
        double timeUnitSI;
        std::vector<std::uint64_t> iterations;
    };
}  // namespace ippl
#endif
