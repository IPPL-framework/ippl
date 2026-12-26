// Standalone H5Part has no series descriptor. Inspect the physical schema directly
// and preserve native attribute datatypes and dataspaces when compacting a prefix.
#include <hdf5.h>

#include "Stream/IO/H5hut/Metadata.h"

namespace ippl::detail::io {
    namespace {
        namespace fs             = std::filesystem;
        constexpr double UNKNOWN = std::numeric_limits<double>::quiet_NaN();

        template <auto Close>
        struct Handle {
            hid_t id_m;
            explicit Handle(hid_t id)
                : id_m(id) {
                require(id >= 0, "Cannot open HDF5 object in particle file");
            }
            Handle(const Handle&)            = delete;
            Handle& operator=(const Handle&) = delete;
            ~Handle() {
                if (id_m >= 0)
                    Close(id_m);
            }
            operator hid_t() const { return id_m; }
            void close() {
                require(Close(id_m) >= 0, "Failed to close HDF5 object");
                id_m = H5I_INVALID_HID;
            }
        };

        // Standalone writers emit fixed strings, signed Int64 and Float64 arrays.
        // Copy root attributes with the original file type, including string padding.
        H5hutAttributes attributes(hid_t object, hid_t destination = H5I_INVALID_HID) {
            H5O_info2_t info{};
            require(H5Oget_info3(object, &info, H5O_INFO_NUM_ATTRS) >= 0, "Cannot list attributes");
            H5hutAttributes result;
            for (hsize_t i = 0; i < info.num_attrs; ++i) {
                Handle<H5Aclose> attr(H5Aopen_by_idx(object, ".", H5_INDEX_NAME, H5_ITER_INC, i,
                                                     H5P_DEFAULT, H5P_DEFAULT));
                const auto length = H5Aget_name(attr, 0, nullptr);
                require(length > 0, "Invalid attribute name");
                std::string name(length, '\0');
                require(H5Aget_name(attr, length + 1, name.data()) == length,
                        "Cannot read attribute name");
                Handle<H5Tclose> type(H5Aget_type(attr));
                Handle<H5Sclose> space(H5Aget_space(attr));
                const auto n     = H5Sget_simple_extent_npoints(space);
                const auto width = H5Tget_size(type);
                require(n > 0 && H5Sget_simple_extent_ndims(space) <= 1 && width > 0
                            && static_cast<hsize_t>(n) <= h5hut::MAX_METADATA_BYTES / width,
                        "Invalid particle attribute shape or size: " + name);
                const auto kind = H5Tget_class(type);
                if (kind == H5T_STRING && H5Tis_variable_str(type) == 0 && n == 1) {
                    std::string value(width, '\0');
                    require(H5Aread(attr, type, value.data()) >= 0, "Cannot read string: " + name);
                    value.resize(std::char_traits<char>::length(value.c_str()));
                    result.emplace(name, std::move(value));
                } else if (kind == H5T_INTEGER && width == 8 && H5Tget_sign(type) == H5T_SGN_2) {
                    std::vector<std::int64_t> values(n);
                    require(H5Aread(attr, H5T_NATIVE_INT64, values.data()) >= 0,
                            "Cannot read integer: " + name);
                    if (n == 1)
                        result.emplace(name, values.front());
                    else
                        result.emplace(name, std::move(values));
                } else {
                    require(kind == H5T_FLOAT && width == 8,
                            "Unsupported particle attribute: " + name);
                    std::vector<double> values(n);
                    require(H5Aread(attr, H5T_NATIVE_DOUBLE, values.data()) >= 0,
                            "Cannot read floats: " + name);
                    if (n == 1)
                        result.emplace(name, values.front());
                    else
                        result.emplace(name, std::move(values));
                }
                if (destination >= 0) {
                    Handle<H5Aclose> copy(H5Acreate2(destination, name.c_str(), type, space,
                                                     H5P_DEFAULT, H5P_DEFAULT));
                    std::vector<unsigned char> raw(n * width);
                    require(H5Aread(attr, type, raw.data()) >= 0
                                && H5Awrite(copy, type, raw.data()) >= 0,
                            "Cannot copy particle attribute: " + name);
                }
            }
            return result;
        }

        hsize_t links(hid_t group) {
            H5G_info_t info{};
            require(H5Gget_info(group, &info) >= 0, "Cannot enumerate H5Part links");
            return info.nlinks;
        }
        void checkLink(hid_t group, const std::string& name, H5O_type_t kind) {
            H5L_info2_t link{};
            H5O_info2_t info{};
            require(
                H5Lexists(group, name.c_str(), H5P_DEFAULT) > 0
                    && H5Lget_info2(group, name.c_str(), &link, H5P_DEFAULT) >= 0
                    && link.type == H5L_TYPE_HARD
                    && H5Oget_info_by_name3(group, name.c_str(), &info, H5O_INFO_BASIC, H5P_DEFAULT)
                           >= 0
                    && info.type == kind,
                "Invalid H5Part object: " + name);
        }
        DataType datasetType(hid_t dataset) {
            Handle<H5Tclose> type(H5Dget_type(dataset));
            auto kind  = H5Tget_class(type);
            auto width = H5Tget_size(type);
            require((width == 4 || width == 8)
                        && (kind == H5T_FLOAT
                            || (kind == H5T_INTEGER && H5Tget_sign(type) == H5T_SGN_2)),
                    "Unsupported H5Part dataset type");
            if (kind == H5T_FLOAT)
                return width == 4 ? DataType::FLOAT32 : DataType::FLOAT64;
            return width == 4 ? DataType::INT32 : DataType::INT64;
        }
        ParticleInfo inspectDatasets(hid_t group) {
            ParticleInfo particle{"particles", 0, {}};
            const auto count = links(group);
            for (hsize_t i = 0; i < count; ++i) {
                char name[64]{};
                const auto length = H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, i,
                                                       name, sizeof(name), H5P_DEFAULT);
                require(length > 0 && static_cast<size_t>(length) < sizeof(name),
                        "Invalid H5Part dataset name");
                checkLink(group, name, H5O_TYPE_DATASET);
                Handle<H5Dclose> dataset(H5Dopen2(group, name, H5P_DEFAULT));
                Handle<H5Sclose> space(H5Dget_space(dataset));
                hsize_t size = 0;
                require(H5Sget_simple_extent_ndims(space) == 1
                            && H5Sget_simple_extent_dims(space, &size, nullptr) == 1
                            && size <= INT64_MAX && (!i || size == particle.count),
                        "Inconsistent H5Part dataset extent");
                particle.count = size;
                particle.records.emplace(name,
                                         RecordInfo{datasetType(dataset), {{UNKNOWN, {}}, {}}});
            }
            return particle;
        }
    }  // namespace

    // Zero steps are legal after rewind, but an unrelated HDF5 hierarchy must
    // never be treated as an empty standalone file and opened for appending.
    std::uint64_t standaloneSteps(const fs::path& path) {
        Handle<H5Fclose> file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
        Handle<H5Gclose> root(H5Gopen2(file, "/", H5P_DEFAULT));
        const auto steps = links(root);
        for (hsize_t i = 0; i < steps; ++i)
            checkLink(root, "Step#" + std::to_string(i), H5O_TYPE_GROUP);
        return steps;
    }

    void inspectParticleFile(const fs::path& path, ReaderBackend& reader) {
        require(H5Fis_hdf5(path.c_str()) > 0, "Not an HDF5 particle file");
        Handle<H5Fclose> file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
        Handle<H5Gclose> root(H5Gopen2(file, "/", H5P_DEFAULT));
        reader.fileAttributes_m  = attributes(root);
        reader.info_m.timeUnitSI = UNKNOWN;
        const auto steps         = links(root);
        for (hsize_t i = 0; i < steps; ++i) {
            auto name = "Step#" + std::to_string(i);
            checkLink(root, name, H5O_TYPE_GROUP);
            Handle<H5Gclose> group(H5Gopen2(root, name.c_str(), H5P_DEFAULT));
            const auto& values =
                reader.stepAttributes_m.emplace(i, attributes(group)).first->second;
            auto number = [&](const char* key) {
                auto it = values.find(key);
                return it != values.end() && std::holds_alternative<double>(it->second)
                           ? std::get<double>(it->second)
                           : UNKNOWN;
            };
            auto& iteration = reader.iterations_m[i];
            iteration.step  = {i, number("TIME"), number("DT")};
            // Legacy monitor records may carry only step attributes.
            auto particle = inspectDatasets(group);
            require(!particle.records.empty() || !values.empty(), "Empty H5Part step");
            iteration.particles.push_back(std::move(particle));
            reader.info_m.iterations.push_back(i);
        }
    }

    void compactParticleFile(const fs::path& path, std::uint64_t total, std::uint64_t keep) {
        const auto status = fs::symlink_status(path);
        require(fs::is_regular_file(status) && fs::hard_link_count(path) == 1,
                "Rewind requires a regular, unaliased particle file");
        Handle<H5Fclose> source(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
        Handle<H5Gclose> root(H5Gopen2(source, "/", H5P_DEFAULT));
        require(links(root) == total, "Particle file changed before rewind");
        auto temporary = path;
        temporary += ".rewind";
        require(!fs::exists(fs::symlink_status(temporary)), "Rewind destination already exists");
        Handle<H5Fclose> output(
            H5Fcreate(temporary.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT));
        try {
            attributes(root, output);
            for (std::uint64_t i = 0; i < keep; ++i) {
                const auto name = "Step#" + std::to_string(i);
                require(H5Ocopy(root, name.c_str(), output, name.c_str(), H5P_DEFAULT, H5P_DEFAULT)
                            >= 0,
                        "Cannot copy retained H5Part step");
            }
            output.close();
            root.close();
            source.close();
            fs::permissions(temporary, status.permissions());
            fs::rename(temporary, path);
        } catch (...) {
            std::error_code ignored;
            fs::remove(temporary, ignored);
            throw;
        }
    }
}  // namespace ippl::detail::io
