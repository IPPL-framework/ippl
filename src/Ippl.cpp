//
// Class Ippl
//   Ippl environment.
//
#include <Kokkos_Core.hpp>
#if defined(KOKKOS_ENABLE_OPENMP)
#include <omp.h>
#endif
#include "Ippl.h"

#include <charconv>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <list>

#include "Utility/IpplInfo.h"

#include "Interpolation/Scatter/AutoTune.h"
#include "Particle/SortBuffer.h"

namespace ippl {

    namespace {
        /**
         * @brief Reads a positive integer from the environment variable `name`.
         * @param allowSuffix accept one trailing K, M or G (powers of 1024)
         * @return the value, or 0 if the variable is not set
         * @note A malformed, zero or overflowing value aborts the run with an error message.
         */
        unsigned long long readPositiveEnv(const char* name, bool allowSuffix) {
            const char* text = std::getenv(name);
            if (text == nullptr) {
                return 0;
            }
            const char* end          = text + std::strlen(text);
            unsigned long long value = 0;
            auto [next, error]       = std::from_chars(text, end, value);
            unsigned shift           = 0;
            if (error == std::errc() && allowSuffix && next + 1 == end) {
                switch (*next) {
                    case 'K':
                    case 'k':
                        shift = 10;
                        break;
                    case 'M':
                    case 'm':
                        shift = 20;
                        break;
                    case 'G':
                    case 'g':
                        shift = 30;
                        break;
                    default:
                        break;
                }
                next += shift > 0;
            }
            if (error != std::errc() || next != end || value == 0
                || value > (ULLONG_MAX >> shift)) {
                std::cerr << "IPPL: invalid " << name << "=\"" << text
                          << "\", expected a positive integer"
                          << (allowSuffix ? " with an optional K, M or G suffix" : "") << std::endl;
                Comm->abort(1);
            }
            return value << shift;
        }

        /**
         * @brief Aborts the run unless every rank uses the same message cap and rounds in flight.
         * @note Both peers of a particle migration derive the round boundaries from these values,
         * so a mismatch would pair messages of different rounds.
         */
        void checkMessageSettingsAgree() {
            const unsigned long long cap    = Comm->getMaxMessageBytes();
            const unsigned long long rounds = Comm->getMessageRoundsInFlight();
            // The maximum of each value and of its complement give maximum and minimum at once.
            unsigned long long local[4] = {cap, rounds, ~cap, ~rounds};
            unsigned long long global[4];
            MPI_Allreduce(local, global, 4, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                          Comm->getCommunicator());
            if (global[0] == ~global[2] && global[1] == ~global[3]) {
                return;
            }
            if (Comm->rank() == 0) {
                std::cerr << "IPPL: the ranks use different message settings (maximum message "
                             "bytes from "
                          << ~global[2] << " to " << global[0] << ", rounds in flight from "
                          << ~global[3] << " to " << global[1]
                          << "); set IPPL_MAX_MESSAGE_BYTES and IPPL_MESSAGE_ROUNDS_IN_FLIGHT "
                             "to the same values on every rank"
                          << std::endl;
                Comm->abort(1);
            }
            // Rank 0 aborts the run; the other ranks wait here so the message is not lost.
            Comm->barrier();
        }
    }  // namespace

    void initialize(int& argc, char* argv[], MPI_Comm comm) {
        Env = std::make_unique<mpi::Environment>(argc, argv, comm);

        Comm = std::make_unique<mpi::Communicator>(comm);

        Info  = std::make_unique<Inform>("Ippl");
        Warn  = std::make_unique<Inform>("Warning", std::cerr);
        Error = std::make_unique<Inform>("Error", std::cerr, INFORM_ALL_NODES);

        if (const auto bytes = readPositiveEnv("IPPL_MAX_MESSAGE_BYTES", true)) {
            Comm->setMaxMessageBytes(bytes);
        }
        if (const auto rounds = readPositiveEnv("IPPL_MESSAGE_ROUNDS_IN_FLIGHT", false)) {
            Comm->setMessageRoundsInFlight(rounds);
        }
        checkMessageSettingsAgree();

        try {
            std::list<std::string> notparsed;
            int infoLevel = 0;
            int nargs     = 0;
            while (nargs < argc) {
                if (detail::checkOption(argv[nargs], "--help", "-h")) {
                    if (Comm->rank() == 0) {
                        IpplInfo::printHelp(argv);
                    }
                    std::exit(0);
                } else if (detail::checkOption(argv[nargs], "--info", "-i")) {
                    ++nargs;
                    if (nargs >= argc) {
                        throw std::runtime_error("Missing info level value!");
                    }
                    infoLevel = detail::getNumericalOption<int>(argv[nargs]);
                } else if (detail::checkOption(argv[nargs], "--timer-fences", "")) {
                    ++nargs;
                    if (nargs >= argc) {
                        throw std::runtime_error("Missing timer fence enable option!");
                    }
                    if (std::strcmp(argv[nargs], "on") == 0) {
                        Timer::enableFences = true;
                    } else if (std::strcmp(argv[nargs], "off") == 0) {
                        Timer::enableFences = false;
                    } else {
                        throw std::runtime_error("Invalid timer fence option");
                    }
                } else if (detail::checkOption(argv[nargs], "--version", "-v")) {
                    IpplInfo::printVersion();
                    std::string options = IpplInfo::compileOptions();
                    std::string header("Compile-time options: ");
                    while (options.length() > 58) {
                        std::string line = options.substr(0, 58);
                        size_t n         = line.find_last_of(' ');
                        *Info << header << line.substr(0, n) << "\n";

                        header  = std::string(22, ' ');
                        options = options.substr(n + 1);
                    }
                    *Info << header << options << endl;
                    std::exit(0);
                } else if (detail::checkOption(argv[nargs], "--overallocate", "-b")) {
                    ++nargs;
                    if (nargs >= argc) {
                        throw std::runtime_error("Missing overallocation factor value!");
                    }
                    auto factor = detail::getNumericalOption<double>(argv[nargs]);
                    Comm->setDefaultOverallocation(factor);
                } else if (detail::checkOption(argv[nargs], "--debug", "-g")) {
                    ++nargs;
                    if (Comm->rank() == 0) {
                        std::cout << "Please attach debugger and hit return" << std::endl;
                        char c;
                        std::cin >> c;
                    }
                    Comm->barrier();
                } else if (nargs > 0 && std::strstr(argv[nargs], "--kokkos") == nullptr) {
                    notparsed.push_back(argv[nargs]);
                }
                ++nargs;
            }

            Info->setOutputLevel(infoLevel);
            Error->setOutputLevel(infoLevel);
            Warn->setOutputLevel(infoLevel);

        } catch (const std::exception& e) {
            if (Comm->rank() == 0) {
                std::cerr << e.what() << std::endl;
            }
            std::exit(0);
        }

#if defined(KOKKOS_ENABLE_OPENMP) && defined(KOKKOS_ENABLE_HIP)
        // Initialize the host OpenMP runtime before Kokkos. With ROCm libomp,
        // using omp_in_parallel() as the first OpenMP call can abort during
        // Kokkos initialization; omp_get_max_threads() provides a lightweight
        // first touch without creating an OpenMP worker team.
        const int openmpMaxThreads = omp_get_max_threads();
        (void)openmpMaxThreads;
#endif
        Kokkos::initialize(argc, argv);

        // Seed scatter/gather caches with per-exec-space defaults and, when
        // IPPL_AUTO_TUNE is set, run the sweep.
        ippl::Interpolation::AutoTune::initialize();
    }

    void finalize() {
        Comm->deleteAllBuffers();
        ippl::detail::finalizeBinSortBuffers();
        Kokkos::finalize();
        // we must first delete the communicator and
        // afterwards the MPI environment
        Comm.reset(nullptr);
        Env.reset(nullptr);
    }

    void fence() {
        Kokkos::fence();
    }

    void abort(const char* msg, int errorcode) {
        if (msg) {
            *Error << msg << endl;
        }
        Comm->abort(errorcode);
    }

    namespace detail {
        bool checkOption(const char* arg, const char* lstr, const char* sstr) {
            return (std::strcmp(arg, lstr) == 0) || (std::strcmp(arg, sstr) == 0);
        }

        template <typename T, typename>
        T getNumericalOption(const char* arg) {
            constexpr bool isInt = std::is_integral_v<T>;
            std::string sarg     = arg;
            try {
                T ret;
                size_t parsed;
                if constexpr (isInt) {
                    ret = std::stoll(sarg, &parsed);
                } else {
                    ret = std::stold(sarg, &parsed);
                }
                if (parsed != sarg.length())
                    throw std::invalid_argument("Failed to parse");
                return ret;
            } catch (std::invalid_argument& e) {
                if constexpr (isInt) {
                    throw std::runtime_error("Expected integer argument!");
                } else {
                    throw std::runtime_error("Expected floating point argument!");
                }
            }
            // Silence nvcc warning: missing return statement at end of non-void function
            throw std::runtime_error("Unreachable state");
        }
    }  // namespace detail
}  // namespace ippl
