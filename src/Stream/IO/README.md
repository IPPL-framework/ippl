# IPPL Stream IO — `IOWriter` / `IOReader`

Synchronous, backend-agnostic file output and input for IPPL particle and
field containers. The same application code drives either backend:

| `IOBackend` | file | sub-options |
|-------------|------|-------------|
| `OpenPMD`   | openPMD (HDF5 or ADIOS2) | `OpenPMDBackend::HDF5` (default) or `BP5`, plus raw `backendConfig` JSON |
| `H5hut`     | H5hut | collective or independent metadata/transfer |

Both are compile-time gated: build with `IPPL_ENABLE_OPENPMD=ON` and/or
`IPPL_ENABLE_H5HUT=ON`. The headers `#error` if neither is enabled.

Full working examples: `demos/alpineStream/LandauDampingStreamManager.h`
(writer, real physics loop) and `unit_tests/Stream/IORoundTrip.cpp`
(writer + reader round trip, both backends).

## Writing: `ippl::IOWriter`

```cpp
#include "Stream/IO/IOWriter.h"

ippl::IOOptions options;
options.directory        = "output";
options.backend          = ippl::IOBackend::OpenPMD;        // or H5hut
options.openPMD.backend  = ippl::OpenPMDBackend::BP5;       // HDF5 (default) or BP5
options.timeUnitSI       = 1.0;

ippl::IOWriter writer(options, MPI_COMM_WORLD);

// Register particles: position (+id) is created automatically from the
// container; every other attribute is borrowed from the container.
auto& species = writer.addParticles("electrons", particles,
                                    ippl::PositionMetadata{/*lengthUnitSI*/ 1e-9});

// Bind an attribute under an explicit record name, with units
// (unitSI + 7 SI exponents: L, M, T, I, Θ, N, J) and components:
species.bind("velocity", particles.P,
             ippl::RecordMetadata{{/*unitSI*/ 1e-9, {1, 0, -1, 0, 0, 0, 0}},
                                  {/*components*/ "x", "y", "z"}});

// Restrict which attributes are written (default: all user attributes):
writer.setParticleAttributeSelection(
    "electrons", ippl::ParticleAttributeSelection::minimal({"velocity"})
                     .withParticleIds());

writer.open();                       // freezes registration; never overwrites
for (std::uint64_t step = 0; step < nSteps; ++step) {
    // ... advance the simulation; sources may be reallocated between steps ...
    writer.write({step, time, dt});  // source memory free for reuse on return
}
writer.close();
```

Fields follow the same pattern:

```cpp
writer.addField("electric_field", fieldContainer.getE(),
                ippl::FieldMetadata{/*record*/ {{1.0, {}}, {"x", "y", "z"}},
                                    /*gridUnitSI*/ 1.0,
                                    /*axisLabels*/ {"x", "y", "z"},
                                    /*samplePosition*/ {0.5, 0.5, 0.5}});
```

**Contract**

- `open()` freezes registration and creates the output directory; it never
  overwrites an existing one.
- Bindings **borrow** their sources: keep the container (and its views) alive
  at stable addresses until `close()`. Container reallocation between steps
  is fine — `write()` re-reads the current pointers.
- All ranks must call `open`/`write`/`flush`/`close` in the same order,
  before MPI finalization.
- `write()` completes once the source memory may be reused; `flush()` forces
  intermediate IO without ending a step.

## Reading: `ippl::IOReader`

```cpp
#include "Stream/IO/IOReader.h"

ippl::IOReader reader("output", MPI_COMM_WORLD);
reader.open();                                    // collective

auto info = reader.info();                        // backend, iterations, timeUnitSI
auto meta = reader.inspect(step);                 // per-iteration particle/field info

// Particle components by (offset, count): ranks may request different
// regions — including empty ones.  Data is converted to the requested type.
auto x   = reader.readParticleComponent<double>(step, "electrons", "position",
                                                "y", offset, count);
auto ids = reader.readParticleComponent<std::int64_t>(step, "electrons",
                                                      "id", "", offset, count);

// Fields by hyperslab chunk:
auto ex = reader.readFieldComponent<double>(step, "E", "x",
                                            ippl::Chunk{/*offset*/ {i0, j0, k0},
                                                        /*extent*/ {ni, nj, nk}});

reader.close();                                   // collective
```

`inspect()` returns an `IterationInfo` (particle counts, record names, data
types, units, field extents) — use it to discover what a file contains before
issuing reads. `info()` gives the series-level view (`IOSeriesInfo`: backend,
iteration list, time unit).

## Options reference (`ippl::IOOptions`)

| field | default | meaning |
|-------|---------|---------|
| `directory` | — | output location; created by `open()`, never overwritten |
| `backend` | `OpenPMD` | `OpenPMD` or `H5hut` |
| `timeUnitSI` | `1.0` | scaling applied to step times |
| `stagingBytes` | 64 MiB | internal staging buffer size |
| `openPMD.backend` | `HDF5` | `HDF5` or `BP5` (ADIOS2) |
| `openPMD.backendConfig` | `{}` | raw JSON passed through to the ADIOS2 engine (e.g. `NumAggregators`, `NumSubFiles` for BP5 aggregation) |
| `h5hut.transferMode` | `Collective` | collective or independent dataset transfer |
| `h5hut.collectiveMetadata` | `true` | collective metadata ops (`H5SetPropFileCollMetadata`); needs HDF5 ≥ 1.10 and an H5hut with that API — falls back to independent with a warning otherwise |

## Semantics worth knowing

- **Never overwrites**: `open()` on an existing directory is an error — point
  `directory` at a fresh location per run (or clean it yourself).
- **Step indexing**: steps are `0..N-1` as passed to `write({step, time, dt})`;
  the reader lists the same numbers in `info().iterations`.
- **Type conversion on read**: request any `DataType`-compatible type; e.g.
  write positions as `double`, read them back as `float`.
- **Empty reads are valid**: a rank may request `count = 0` (common when a
  rank owns no particles).
