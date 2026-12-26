// Standalone H5Part and H5Block have no series descriptor. Inspect the physical schema directly
// and preserve native attribute datatypes and dataspaces when compacting a prefix.
#include <hdf5.h>
#include <unordered_map>

#include "Stream/IO/H5hut/Metadata.h"
#include "Stream/IO/IOReader.h"

namespace ippl::detail::io {
    namespace {
        namespace fs             = std::filesystem;
        constexpr double UNKNOWN = std::numeric_limits<double>::quiet_NaN();

        template <auto Close>
        struct Handle {
            hid_t id_m;
            explicit Handle(hid_t id)
                : id_m(id) {
                require(id >= 0, "Cannot open HDF5 object in standalone file");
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
                        "Invalid standalone attribute shape or size: " + name);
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
                            "Unsupported standalone attribute: " + name);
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
            require(H5Gget_info(group, &info) >= 0, "Cannot enumerate HDF5 links");
            return info.nlinks;
        }
        H5O_type_t linkType(hid_t group, const std::string& name) {
            H5L_info2_t link{};
            H5O_info2_t info{};
            require(
                H5Lexists(group, name.c_str(), H5P_DEFAULT) > 0
                    && H5Lget_info2(group, name.c_str(), &link, H5P_DEFAULT) >= 0
                    && link.type == H5L_TYPE_HARD
                    && H5Oget_info_by_name3(group, name.c_str(), &info, H5O_INFO_BASIC, H5P_DEFAULT)
                           >= 0,
                "Invalid HDF5 object: " + name);
            return info.type;
        }
        void checkLink(hid_t group, const std::string& name, H5O_type_t kind) {
            require(linkType(group, name) == kind, "Unexpected object type: " + name);
        }
        std::string linkName(hid_t group, hsize_t index) {
            char name[64]{};
            const auto length = H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, index,
                                                   name, sizeof(name), H5P_DEFAULT);
            require(length > 0 && static_cast<size_t>(length) < sizeof(name),
                    "Invalid standalone record name");
            return name;
        }
        DataType datasetType(hid_t dataset) {
            Handle<H5Tclose> type(H5Dget_type(dataset));
            auto kind  = H5Tget_class(type);
            auto width = H5Tget_size(type);
            require((width == 4 || width == 8)
                        && (kind == H5T_FLOAT
                            || (kind == H5T_INTEGER && H5Tget_sign(type) == H5T_SGN_2)),
                    "Unsupported standalone dataset type");
            if (kind == H5T_FLOAT)
                return width == 4 ? DataType::FLOAT32 : DataType::FLOAT64;
            return width == 4 ? DataType::INT32 : DataType::INT64;
        }
        ParticleInfo inspectDatasets(hid_t group) {
            ParticleInfo particle{"particles", 0, {}};
            const auto count = links(group);
            for (hsize_t i = 0; i < count; ++i) {
                const auto name = linkName(group, i);
                checkLink(group, name, H5O_TYPE_DATASET);
                Handle<H5Dclose> dataset(H5Dopen2(group, name.c_str(), H5P_DEFAULT));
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

        // Only the native geometry attributes define the grid. Other field
        // annotations may use application-specific types or array shapes.
        std::vector<double> geometry(hid_t group, const char* key) {
            const auto present = H5Aexists(group, key);
            require(present >= 0, "Cannot inspect H5Block geometry");
            std::vector<double> values(3, UNKNOWN);
            if (!present)
                return values;
            Handle<H5Aclose> attr(H5Aopen(group, key, H5P_DEFAULT));
            Handle<H5Sclose> space(H5Aget_space(attr));
            Handle<H5Tclose> type(H5Aget_type(attr));
            require(H5Sget_simple_extent_ndims(space) == 1
                        && H5Sget_simple_extent_npoints(space) == 3
                        && H5Tget_class(type) == H5T_FLOAT
                        && H5Aread(attr, H5T_NATIVE_DOUBLE, values.data()) >= 0,
                    std::string("Invalid H5Block geometry: ") + key);
            return values;
        }

        FieldInfo inspectField(hid_t block, const std::string& name) {
            checkLink(block, name, H5O_TYPE_GROUP);
            Handle<H5Gclose> group(H5Gopen2(block, name.c_str(), H5P_DEFAULT));
            const auto count = links(group);
            require(count == 1 || count == 3, "Expected scalar or vector H5Block field: " + name);
            FieldInfo field{};
            field.name       = name;
            field.indexBegin = {0, 0, 0};
            field.metadata   = {{{UNKNOWN, {}}, {}}, UNKNOWN, {"x", "y", "z"}, {0., 0., 0.}};
            if (count == 3)
                field.metadata.record.components = {"x", "y", "z"};
            field.meshOrigin       = geometry(group, "__Origin__");
            field.gridGlobalOffset = field.meshOrigin;
            field.spacing          = geometry(group, "__Spacing__");
            for (hsize_t i = 0; i < count; ++i) {
                const auto key = std::to_string(i);
                checkLink(group, key, H5O_TYPE_DATASET);
                Handle<H5Dclose> dataset(H5Dopen2(group, key.c_str(), H5P_DEFAULT));
                Handle<H5Sclose> space(H5Dget_space(dataset));
                hsize_t dims[3]{};
                require(H5Sget_simple_extent_ndims(space) == 3
                            && H5Sget_simple_extent_dims(space, dims, nullptr) == 3 && dims[0]
                            && dims[1] && dims[2],
                        "Invalid H5Block extent: " + name);
                // H5Block stores (z,y,x), with x varying fastest on disk.
                std::vector<std::uint64_t> extent{dims[2], dims[1], dims[0]};
                const auto type = datasetType(dataset);
                if (!i) {
                    field.dataType = type;
                    field.extent   = extent;
                } else
                    require(field.dataType == type && field.extent == extent,
                            "Inconsistent H5Block components: " + name);
            }
            return field;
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

    void inspectStandaloneFile(const fs::path& path, ReaderBackend& reader) {
        require(H5Fis_hdf5(path.c_str()) > 0, "Not an HDF5 standalone file");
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
            auto& iteration     = reader.iterations_m[i];
            const auto hasBlock = H5Lexists(group, "Block", H5P_DEFAULT);
            require(hasBlock >= 0, "Cannot inspect standalone step");
            // A particle column named Block is a dataset, not a field container.
            const bool fields = hasBlock && linkType(group, "Block") == H5O_TYPE_GROUP;
            require(!i || fields == reader.standaloneFields_m, "Mixed H5Block and H5Part steps");
            reader.standaloneFields_m = fields;
            iteration.step = {i, number(fields && !values.contains("TIME") ? "time" : "TIME"),
                              number("DT")};
            if (fields) {
                require(links(group) == 1, "Mixed particle and field data in H5Block step");
                Handle<H5Gclose> block(H5Gopen2(group, "Block", H5P_DEFAULT));
                const auto count = links(block);
                require(count > 0, "Empty H5Block step");
                for (hsize_t j = 0; j < count; ++j)
                    iteration.fields.push_back(inspectField(block, linkName(block, j)));
            } else {
                // Legacy monitor records may carry only step attributes.
                auto particle = inspectDatasets(group);
                require(!particle.records.empty() || !values.empty(), "Empty H5Part step");
                iteration.particles.push_back(std::move(particle));
            }
            reader.info_m.iterations.push_back(i);
        }
    }

    // Read only the requested component. The native H5Block vector API would
    // transfer all three arrays for each component request.
    void readBlockComponent(const fs::path& path, const Session& active, std::uint64_t step,
                            const FieldInfo& field, unsigned component, const Chunk& region,
                            Buffer& result) {
        const auto name = "Step#" + std::to_string(step) + "/Block/" + field.name + "/"
                          + std::to_string(component);
        Handle<H5Pclose> access(H5Pcreate(H5P_FILE_ACCESS));
        require(H5Pset_fapl_mpio(access, active.comm_m, MPI_INFO_NULL) >= 0,
                "Cannot set field communicator");
        Handle<H5Fclose> file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, access));
        Handle<H5Dclose> dataset(H5Dopen2(file, name.c_str(), H5P_DEFAULT));
        Handle<H5Sclose> space(H5Dget_space(dataset));
        Handle<H5Pclose> transfer(H5Pcreate(H5P_DATASET_XFER));
        hsize_t offset[3], size[3];
        for (unsigned d = 0; d < 3; ++d) {
            offset[d] = region.offset[2 - d];
            size[d]   = region.extent[2 - d];
        }
        Handle<H5Sclose> memory(H5Screate_simple(3, size, nullptr));
        collective(active, [&] {
            require(
                H5Sget_simple_extent_ndims(space) == 3
                    && H5Sselect_hyperslab(space, H5S_SELECT_SET, offset, nullptr, size, nullptr)
                           >= 0
                    && H5Sselect_valid(space) > 0
                    && H5Pset_dxpl_mpio(transfer, H5FD_MPIO_COLLECTIVE) >= 0,
                "Invalid H5Block selection");
        });
        const auto type = field.dataType == DataType::FLOAT64   ? H5T_NATIVE_DOUBLE
                          : field.dataType == DataType::FLOAT32 ? H5T_NATIVE_FLOAT
                          : field.dataType == DataType::INT64   ? H5T_NATIVE_INT64
                                                                : H5T_NATIVE_INT32;
        auto* data      = std::visit(
            [](auto& v) -> void* {
                return v.data();
            },
            result);
        require(H5Dread(dataset, type, memory, space, transfer, data) >= 0,
                "Cannot read H5Block dataset: " + name);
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

namespace ippl::detail::io {
    namespace {
        struct Vertex {
            std::int64_t index_m;
            std::array<double, 3> position_m;
        };

        // H5Fed stores cumulative counts per refinement level. Only read the coarse prefix.
        template <class Row>
        void readRows(hid_t mesh, const char* name, const char* counts, const char* member,
                      hid_t scalar, std::vector<Row>& rows) {
            checkLink(mesh, name, H5O_TYPE_DATASET);
            Handle<H5Dclose> dataset(H5Dopen2(mesh, name, H5P_DEFAULT));
            Handle<H5Sclose> space(H5Dget_space(dataset));
            Handle<H5Aclose> attr(H5Aopen(mesh, counts, H5P_DEFAULT));
            Handle<H5Sclose> levels(H5Aget_space(attr));
            auto n = H5Sget_simple_extent_npoints(levels);
            require(n > 0 && n <= std::numeric_limits<short>::max(), "Invalid mesh levels");
            std::vector<std::int64_t> sizes(n);
            require(H5Aread(attr, H5T_NATIVE_INT64, sizes.data()) >= 0 && sizes.front() > 0
                        && H5Sget_simple_extent_ndims(space) == 1
                        && sizes.front() <= H5Sget_simple_extent_npoints(space),
                    "Invalid mesh size");
            hsize_t count = sizes.front(), start = 0, three = 3;
            Handle<H5Sclose> memory(H5Screate_simple(1, &count, nullptr));
            Handle<H5Tclose> disk(H5Dget_type(dataset));
            Handle<H5Tclose> type(H5Tcreate(H5T_COMPOUND, sizeof(Row)));
            Handle<H5Tclose> triple(H5Tarray_create2(scalar, 1, &three));
            size_t offset = 0;
            if constexpr (std::is_same_v<Row, Vertex>) {
                require(
                    H5Tget_member_index(disk, "idx") >= 0
                        && H5Tinsert(type, "idx", HOFFSET(Vertex, index_m), H5T_NATIVE_INT64) >= 0,
                    "Missing vertex index");
                offset = HOFFSET(Vertex, position_m);
            }
            require(H5Tget_member_index(disk, member) >= 0
                        && H5Tinsert(type, member, offset, triple) >= 0,
                    "Missing mesh component");
            rows.resize(count);
            require(
                H5Sselect_hyperslab(space, H5S_SELECT_SET, &start, nullptr, &count, nullptr) >= 0
                    && H5Dread(dataset, type, memory, space, H5P_DEFAULT, rows.data()) >= 0,
                "Cannot read mesh rows");
        }

        template <class T>
        void replicate(Session& session, std::vector<std::array<T, 3>>& rows,
                       MPI_Datatype datatype) {
            static_assert(sizeof(rows[0]) == 3 * sizeof(T));
            constexpr size_t limit = std::numeric_limits<int>::max() / 3;
            for (size_t i = 0; i < rows.size(); i += limit) {
                MPI_Bcast(rows[i].data(), static_cast<int>(3 * std::min(limit, rows.size() - i)),
                          datatype, 0, session.comm_m);
            }
        }
    }  // namespace
}  // namespace ippl::detail::io

namespace ippl {
    IOReader::TriangleMesh IOReader::readTriangleMesh(const std::filesystem::path& path,
                                                      MPI_Comm comm) {
        using namespace detail::io;
        Session session;
        session.start(comm);
        agree(session, path.string(), "Mesh path");
        TriangleMesh result;
        collective(session, [&] {
            if (session.rank_m != 0)
                return;
            Handle<H5Fclose> file(H5Fopen(path.string().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT));
            Handle<H5Gclose> mesh(H5Gopen2(file, "/Topo/TriangleMeshes/0", H5P_DEFAULT));
            std::vector<Vertex> vertices;
            readRows(mesh, "Vertices", "__num_vertices__", "P", H5T_NATIVE_DOUBLE, vertices);
            readRows(mesh, "Elems", "__num_elems__", "vertex_indices", H5T_NATIVE_INT64,
                     result.triangles);
            std::unordered_map<std::int64_t, std::int64_t> indices;
            result.vertices.reserve(vertices.size());
            for (const auto& v : vertices) {
                require(v.index_m >= 0 && indices.emplace(v.index_m, result.vertices.size()).second,
                        "Invalid or duplicate mesh vertex index");
                for (double x : v.position_m)
                    require(std::isfinite(x), "Non-finite mesh coordinate");
                result.vertices.push_back(v.position_m);
            }
            for (auto& face : result.triangles) {
                for (auto& id : face) {
                    auto it = indices.find(id);
                    require(it != indices.end(), "Unknown triangle vertex");
                    id = it->second;
                }
                require(face[0] != face[1] && face[0] != face[2] && face[1] != face[2],
                        "Repeated triangle vertex");
            }
        });
        std::uint64_t sizes[]{result.vertices.size(), result.triangles.size()};
        MPI_Bcast(sizes, 2, MPI_UINT64_T, 0, session.comm_m);
        collective(session, [&] {
            result.vertices.resize(sizes[0]);
            result.triangles.resize(sizes[1]);
        });
        replicate(session, result.vertices, MPI_DOUBLE);
        replicate(session, result.triangles, MPI_INT64_T);
        return result;
    }
}  // namespace ippl
