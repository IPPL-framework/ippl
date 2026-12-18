//
// Class Communicator
//   Defines a class to do MPI communication.
//
#ifndef IPPL_MPI_COMMUNICATOR_H
#define IPPL_MPI_COMMUNICATOR_H

#include <memory>
#include <mpi.h>

#include "Communicate/BufferHandler.h"
#include "Communicate/LoggingBufferHandler.h"
#include "Communicate/MessageChunks.h"
#include "Communicate/Request.h"
#include "Communicate/Status.h"

////////////////////////////////////////////////
// For message size check; see below

#include <climits>
#include <cstdlib>

#include "Utility/TypeUtils.h"

#include "Communicate/Archive.h"
#include "Communicate/TagMaker.h"
#include "Communicate/Tags.h"
////////////////////////////////////////////////////

namespace ippl {
    namespace mpi {
        class Communicator : public TagMaker {
        public:
            Communicator();

            Communicator(MPI_Comm comm);

            Communicator& operator=(MPI_Comm comm);

            ~Communicator() = default;

            Communicator split(int color, int key) const;

            operator const MPI_Comm&() const noexcept { return *comm_m; }

            int size() const noexcept { return size_m; }

            int rank() const noexcept { return rank_m; }

            void barrier() { MPI_Barrier(*comm_m); }

            void abort(int errorcode = -1) { MPI_Abort(*comm_m, errorcode); }

            /*
             * Blocking point-to-point communication
             *
             */

            template <typename T>
            void send(const T& buffer, int count, int dest, int tag);

            template <typename T>
            void send(const T* buffer, int count, int dest, int tag);

            template <typename T>
            void recv(T& output, int count, int source, int tag, Status& status);

            template <typename T>
            void recv(T* output, int count, int source, int tag, Status& status);

            void probe(int source, int tag, Status& status);

            /*
             * Non-blocking point-to-point communication
             *
             */

            template <typename T>
            void isend(const T& buffer, int count, int dest, int tag, Request& request);

            template <typename T>
            void isend(const T* buffer, int count, int dest, int tag, Request& request);

            template <typename T>
            void irecv(T& buffer, int count, int source, int tag, Request& request);

            template <typename T>
            void irecv(T* buffer, int count, int source, int tag, Request& request);

            bool iprobe(int source, int tag, Status& status);

            /*
             * Collective communication
             */

            /* Gather the data in the given source container from all other nodes to a
             * specific node (default: 0).
             */
            template <typename T>
            void gather(const T* input, T* output, int count, int root = 0);

            /* Scatter the data from all other nodes to a
             * specific node (default: 0).
             */
            template <typename T>
            void scatter(const T* input, T* output, int count, int root = 0);

            /* Reduce data coming from all nodes to a specific node
             * (default: 0). Apply certain operation
             *
             */
            template <typename T, class Op>
            void reduce(const T* input, T* output, int count, Op op, int root = 0);

            template <typename T, class Op>
            void reduce(const T& input, T& output, int count, Op op, int root = 0);

            template <typename T, class Op>
            void allreduce(const T* input, T* output, int count, Op op);

            template <typename T, class Op>
            void allreduce(const T& input, T& output, int count, Op op);

            template <typename T, class Op>
            void allreduce(T* inout, int count, Op op);

            template <typename T, class Op>
            void allreduce(T& inout, int count, Op op);

            /////////////////////////////////////////////////////////////////////////////////////
            template <typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
            using archive_type = detail::Archive<MemorySpace>;

            template <typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
            using buffer_type = std::shared_ptr<archive_type<MemorySpace>>;

        private:
            template <typename MemorySpace>
            using buffer_container_type = DefaultBufferHandler<MemorySpace>;

            using buffer_handler_type =
                typename detail::ContainerForAllSpaces<buffer_container_type>::type;

        public:
            using size_type = detail::size_type;
            double getDefaultOverallocation() const { return defaultOveralloc_m; }
            void setDefaultOverallocation(double factor);

            //! Default for getMaxMessageBytes(); IPPL_MAX_MESSAGE_BYTES (a positive integer with
            //! an optional K, M or G suffix) overrides it at ippl::initialize(). With two rounds
            //! in flight, 64 MiB was never slower than whole-buffer messages on GH200 and MI300A
            //! nodes and needed the least buffer memory on GH200
            //! (test/particle/benchmarkLargeMessageMigration).
            static constexpr size_type defaultMaxMessageBytes = size_type(64) << 20;

            /**
             * @brief Upper bound in bytes for the particle data sent to one peer per round.
             * @details A migration round carries this value divided by the packed bytes of one
             * particle, summed over all memory spaces, particles per peer (at least one). The
             * messages of one round, one per memory space, therefore stay below this value
             * together, unless a single particle is larger. With
             * W = getMessageRoundsInFlight(), the buffers of a migration stay below about
             * W x (send peers + receive peers) x this value. Both peers derive the round
             * boundaries from it, so every rank must use the same value.
             */
            size_type getMaxMessageBytes() const noexcept { return maxMessageBytes_m; }

            /**
             * @param bytes positive message bound; values above INT_MAX are clamped to INT_MAX
             * because MPI byte counts are int.
             * @note Call it on every rank with the same value. ippl::initialize() checks this
             * only for the values it reads from the environment.
             * @throws std::invalid_argument if bytes is zero
             */
            void setMaxMessageBytes(size_type bytes);

            //! Default for getMessageRoundsInFlight(); IPPL_MESSAGE_ROUNDS_IN_FLIGHT overrides
            //! it at ippl::initialize().
            static constexpr size_type defaultMessageRoundsInFlight = 2;

            /**
             * @brief Number of particle-migration rounds that may be posted at once.
             * @details Once this many rounds are in flight, migration waits for and unpacks the
             * oldest one before packing the next. With 1, every round completes before the next
             * is packed; with 2, the next round is packed while the previous one is on the
             * wire. Every further round in flight adds one set of send and receive buffers.
             */
            size_type getMessageRoundsInFlight() const noexcept { return roundsInFlight_m; }

            /**
             * @note Call it on every rank with the same value, as for setMaxMessageBytes().
             * @throws std::invalid_argument if rounds is zero
             */
            void setMessageRoundsInFlight(size_type rounds);

            template <typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space,
                      typename T           = char>
            buffer_type<MemorySpace> getBuffer(size_type size, double overallocation = 1.0);

            void deleteAllBuffers();
            void freeAllBuffers();

            template <typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
            void freeBuffer(buffer_type<MemorySpace> buffer);

            const MPI_Comm& getCommunicator() const noexcept { return *comm_m; }

            // MPI uses int for byte counts; messages exceeding INT_MAX must
            // be split. This shared check aborts the run with a single
            // diagnostic instead of silently truncating.
            void assertMessageSize(size_type msize) const {
                if (msize > static_cast<size_type>(INT_MAX)) {
                    std::cerr << "Communicator: message size " << msize
                              << " bytes exceeds INT_MAX (" << INT_MAX << ")\n";
                    MPI_Abort(*comm_m, -1);
                }
            }

            template <class Buffer, typename Archive>
            void recv(int src, int tag, Buffer& buffer, Archive& ar, size_type msize,
                      size_type nrecvs) {
                recv(src, tag, ar, msize);
                buffer.deserialize(ar, nrecvs);
            }

            template <class Buffer, typename Archive>
            void isend(int dest, int tag, Buffer& buffer, Archive& ar, MPI_Request& request,
                       size_type nsends) {
                buffer.serialize(ar, nsends);
                assertMessageSize(ar.getSize());
                MPI_Isend(ar.getBuffer(), ar.getSize(), MPI_BYTE, dest, tag, *comm_m, &request);
            }

            template <class Buffer, typename Archive>
            void isend(int dest, int tag, Buffer& buffer, Archive& ar,
                       std::vector<MPI_Request>& requests, size_type nsends) {
                buffer.serialize(ar, nsends);
                isend(dest, tag, ar, requests);
            }

            /**
             * @brief Append all requests for a possibly large archive transfer.
             * @note Keep the archive alive until every request completes. Both peers must use
             * the same maxChunkBytes; the default preserves single-message small transfers.
             */
            template <typename Archive>
            void isend(int dest, int tag, Archive& ar, std::vector<MPI_Request>& requests,
                       int maxChunkBytes = INT_MAX) {
                auto* data = ar.getBuffer();
                detail::forEachMessageChunk(
                    ar.getSize(),
                    [&](size_type offset, int count) {
                        MPI_Request request;
                        MPI_Isend(offset ? data + offset : data, count, MPI_BYTE, dest, tag,
                                  *comm_m, &request);
                        requests.push_back(request);
                    },
                    maxChunkBytes);
            }

            template <typename Archive>
            void isend(int dest, int tag, Archive& ar, MPI_Request& request) {
                assertMessageSize(ar.getSize());
                MPI_Isend(ar.getBuffer(), ar.getSize(), MPI_BYTE, dest, tag, *comm_m, &request);
            }

            template <typename Archive>
            void recv(int src, int tag, Archive& ar, size_type msize, int maxChunkBytes = INT_MAX) {
                auto* data = ar.getBuffer();
                detail::forEachMessageChunk(
                    msize,
                    [&](size_type offset, int count) {
                        MPI_Status status;
                        MPI_Recv(offset ? data + offset : data, count, MPI_BYTE, src, tag, *comm_m,
                                 &status);
                        // If the first receive used a wildcard, bind the remaining chunks to it.
                        src = status.MPI_SOURCE;
                        tag = status.MPI_TAG;
                    },
                    maxChunkBytes);
            }

            template <typename Archive>
            void irecv(int src, int tag, Archive& ar, std::vector<MPI_Request>& requests,
                       size_type msize, int maxChunkBytes = INT_MAX) {
                if (src == MPI_ANY_SOURCE || tag == MPI_ANY_TAG) {
                    throw std::invalid_argument("Chunked irecv requires a concrete source and tag");
                }
                auto* data = ar.getBuffer();
                detail::forEachMessageChunk(
                    msize,
                    [&](size_type offset, int count) {
                        MPI_Request request;
                        MPI_Irecv(offset ? data + offset : data, count, MPI_BYTE, src, tag, *comm_m,
                                  &request);
                        requests.push_back(request);
                    },
                    maxChunkBytes);
            }

            template <typename Archive>
            void irecv(int src, int tag, Archive& ar, MPI_Request& request, size_type msize) {
                assertMessageSize(msize);
                MPI_Irecv(ar.getBuffer(), msize, MPI_BYTE, src, tag, *comm_m, &request);
            }

            void printLogs(const std::string& filename);

        private:
            std::vector<LogEntry> gatherLocalLogs();
            void sendLogsToRank0(const std::vector<LogEntry>& localLogs);
            std::vector<LogEntry> gatherLogsFromAllRanks(const std::vector<LogEntry>& localLogs);
            void writeLogsToFile(const std::vector<LogEntry>& allLogs, const std::string& filename);

            static buffer_handler_type& getBufferHandler() {
                static buffer_handler_type handler;
                return handler;
            }

            double defaultOveralloc_m = 1.0;

            size_type maxMessageBytes_m = defaultMaxMessageBytes;

            size_type roundsInFlight_m = defaultMessageRoundsInFlight;

            /////////////////////////////////////////////////////////////////////////////////////

        protected:
            std::shared_ptr<MPI_Comm> comm_m;
            int size_m;
            int rank_m;
        };

    }  // namespace mpi

}  // namespace ippl

#include "Communicate/Collectives.hpp"
#include "Communicate/PointToPoint.hpp"

////////////////////////////////////

#include "Communicate/Buffers.hpp"

////////////////////////////////////

#endif
