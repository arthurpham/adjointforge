# Saving a recorded function

Include `<adjointforge/serialization.hpp>` to store or transfer an immutable
`Function` as a vector of bytes. The format preserves input order, literal
bits (including signed zero), graph operations and output order, including
repeated outputs. It stores no pointers, workspaces, input samples, gradients,
accelerator state or machine code.

```cpp
#include <adjointforge/serialization.hpp>

namespace af = adjointforge;

af::Recorder r;
const auto x = r.input();
const auto y = x * -2.5;
const auto bytes = af::serialize(r.finalize({y, y}));

af::DeserializeLimits limits;
limits.maxNodes = 10000;
limits.maxBytes = 1024 * 1024;
const auto loaded = af::deserialize(bytes, limits);
auto w = loaded.createWorkspace();
w.setInputs({3.0});
loaded.forward(w);
loaded.reverse(w, {2.0, -0.5});
// Both outputs are -7.5 and w.gradient(0) is -3.75.
```

Use binary mode when writing or reading files. Create a new workspace and,
if needed, a new accelerator for the loaded function. Ordinary evaluation
checks still apply. For example, loading a logarithm does not establish that
a later input will be positive.

## Application-owned buffers

Use `serializedSize(f)` to plan the exact byte count for either version.
It checks the graph dimensions and host size limit. It does not check
callback bindings. For example, an application can reserve a prefix for
its own message header and write the graph directly into the payload.

```cpp
#include <adjointforge/serialization.hpp>
#include <cstdint>
#include <vector>

adjointforge::Function copyGraph(const adjointforge::Function& f) {
    namespace af = adjointforge;
    constexpr std::size_t prefix = 9;
    std::vector<std::uint8_t> message(prefix + af::serializedSize(f), 0xff);
    auto* payload = message.data() + prefix;
    const auto used = af::serializeInto(f, payload, message.size() - prefix);
    return af::deserializeFrom(payload, used);
}
```

`serializeInto(f, data, capacity)` returns the number of bytes written. It
performs no heap allocation on success and leaves any extra capacity alone.
The capacity and byte count arguments accept unsigned 64-bit lengths. The
library checks for null pointers, unaddressable ranges and insufficient
capacity before writing. Null pointers throw `std::invalid_argument`.
Invalid lengths or insufficient capacity throw `std::length_error`.

`deserializeFrom(data, count, limits)` accepts a pointer to a complete
archive, including one in a read-only mapped file or a message buffer.
Pass the exact byte count. Both APIs work at any byte alignment. The
caller must supply a valid range for the duration of the call and prevent
concurrent changes. The decoder allocates its own graph and retains no
pointer to the source bytes. Once it returns, release or reuse the buffer.

## Limits and failures

`deserialize(bytes)` defaults to 1,000,000 each for `maxNodes`, `maxInputs`
and `maxOutputs`, and 64 MiB for `maxBytes`. These inclusive bounds apply
together. Serialization of larger graphs is possible within the format and
host container limits. Set larger decode limits explicitly when appropriate.

Bound the size of the file or message **before** reading it into memory.
The byte cap covers the supplied archive's length. The decoder checks counts,
exact length and checksum before allocating graph storage. It then validates
operands, verifies reachability and rebuilds activity flags in the final node
array. Budget about 24 additional bytes per node and `sizeof(std::size_t)`
per output, plus allocator and object overhead. Choose limits that fit the
process, especially on 32-bit hosts. The [preparation benchmark](../benchmarks/preparation.md)
measures additional storage during decoding.

- `std::invalid_argument` indicates a malformed, corrupted or unsupported archive.
- `std::length_error` indicates a count or size limit was exceeded.
- Allocation failures can propagate as `std::bad_alloc`.

CRC-32 detects accidental corruption. The reader and writer use a shared
4 KiB read-only table to process four bytes at a time. Both versions use
the same checksum on all platforms. Authenticate archives from untrusted
sources separately before loading them.

## User-defined functions

Plain `serialize` and `deserialize` use version 1. Calling `serialize` with
a live [custom callback](custom.md) throws `std::invalid_argument` before
allocating an archive. To save and restore those graphs, bind the callbacks
to stable numeric IDs in an application-owned [CustomRegistry](registry.md).
Its version 2 format stores IDs and arities. Keep the corresponding model
configuration separately.

## Binary format, version 1

All multibyte fields use little-endian order. Counts and zero-based IDs are
unsigned 32-bit integers. There is no padding. Literals use IEEE 754 binary64.

| Offset in bytes | Field |
| --- | --- |
| 0 | Four ASCII bytes `AFGR` |
| 4 | Unsigned 32-bit version, 1 for this format |
| 8 | Input count |
| 12 | Node count N, including all inputs |
| 16 | Output count M |
| 20 | N consecutive 16-byte node records |
| 20 + 16N | M ordered output IDs, possibly repeated |
| 20 + 16N + 4M | Unsigned 32-bit CRC-32/ISO-HDLC over all preceding bytes |

The total length is exactly `24 + 16N + 4M` bytes. N and M are positive.
The CRC uses reflected polynomial `0xedb88320`, initial value `0xffffffff`
and final XOR `0xffffffff`. Unknown versions and operation tags are rejected.

Each node starts with four one-byte fields in order. They hold the operation
tag, subtag, operand count and a reserved zero. Offsets 4, 8 and 12 hold
operand IDs in evaluation order. Each ID must refer to an earlier node.
Unused fields are zero. A constant instead holds its finite binary64 value
at offsets 4 through 11 and zeros at offsets 12 through 15.

| Tag | Operation | Operand count |
| --- | --- | --- |
| 0 | Input | 0 |
| 1 | Constant | 0 |
| 2 | Unary | 1 |
| 3, 4, 5, 6 | Add, subtract, multiply, divide | 2 |
| 7 | Binary | 2 |
| 8 | Compare | 2 |
| 9 | Select condition, true value, false value | 3 |
| 10 | Fused multiply-add | 3 |

Subtags are numbered from zero in each list. Other operations use subtag zero.

- Unary operations are negate, exp, log, sqrt, expm1, log1p, sin, cos, tan,
  atan, sinh, cosh, tanh, abs, erf, erfc, normal_pdf, normal_cdf.
- Binary operations are pow, atan2, hypot, min, max.
- Comparisons are `<`, `<=`, `==`, `!=`, `>`, `>=`.

Inputs occupy the first input-count records and may be unused. Every other
node must contribute to an output. A comparison can only serve as a select
condition. A folded constant zero or one is also a valid condition.
The decoder derives activity from the graph when it builds the function.

## Reusing loaded models

Deserialize once per model version, keep the resulting function or its copies,
then request a plan from an [accelerator cache](cache.md). Separate calls to
`deserialize` create different program identities, even for identical bytes.
Choose the backend on the machine that runs the model. This lets a 32-bit
process read a graph written by a 64-bit producer, subject to memory limits.
