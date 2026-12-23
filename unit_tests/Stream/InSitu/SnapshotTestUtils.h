// Helpers for comparing the data sent to Catalyst with IPPL fields and domains.
// interior() reads a host mirror and lists each rank's owned cells in x-fastest
// order, skipping ghost cells.
#pragma once

#include "Ippl.h"

#include <catalyst.hpp>
#include <catalyst_conduit.hpp>
#include <string>
#include <vector>

#include "gtest/gtest.h"

namespace snapshot_test {
    // Read the last Initialize() or Execute() node saved by SnapshotCapture.cpp.
    // This calls catalyst_results() on the test backend and never refreshes a field.
    inline conduit_cpp::Node captured() {
        conduit_cpp::Node node;
        EXPECT_EQ(catalyst_results(conduit_cpp::c_node(&node)), catalyst_status_ok);
        return node;
    }

    template <class Field>
    auto interior(const Field& field) {
        const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), field.getView());
        const auto local = field.getLayout().getLocalNDIndex();
        const auto g     = field.getNghost();
        std::vector<typename Field::value_type> result;
        for (size_t k = 0; k < local[2].length(); ++k)
            for (size_t j = 0; j < local[1].length(); ++j)
                for (size_t i = 0; i < local[0].length(); ++i)
                    result.push_back(host(i + g, j + g, k + g));
        return result;
    }

    inline void expectValues(conduit_cpp::Node values, const std::vector<double>& expected) {
        ASSERT_EQ(values.dtype().number_of_elements(), expected.size());
        ASSERT_TRUE(values.dtype().is_float64());
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_EQ(*static_cast<const double*>(values.element_ptr(i)), expected[i])
                << "element " << i;
        }
    }

    // The particle channel represents the whole domain and the rank's region
    // as one uniform cell each, even when the rank owns no particles.
    template <class Layout>
    void expectParticleDomains(conduit_cpp::Node channel, const Layout& layout) {
        const int rank = ippl::Comm->rank();
        auto check     = [&](const std::string& name, const typename Layout::NDRegion_t& region) {
            SCOPED_TRACE(name);
            ASSERT_TRUE(channel.has_path("assembly/" + name));
            auto coords = channel["data/" + name + "/coordsets/bound_helper_coords"];
            for (unsigned d = 0; d < 3; ++d) {
                const std::string axis(1, "xyz"[d]);
                SCOPED_TRACE(axis);
                EXPECT_EQ(coords[std::string("dims/") + "ijk"[d]].to_int32(), 2);
                // CUDA 13.4 can drop bare initializer lists when compiling lambdas.
                expectValues(coords["origin/" + axis], std::vector<double>{region[d].min()});
                expectValues(coords["spacing/d" + axis],
                                 std::vector<double>{region[d].max() - region[d].min()});
            }
        };
        check("boundingbox", layout.getDomain());
        check("rankdomain", layout.gethLocalRegions()(rank));
        EXPECT_EQ(channel["data/rankdomain/fields/RankID/values"].to_int32(), rank);
    }
}  // namespace snapshot_test
