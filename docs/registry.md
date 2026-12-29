# Saving a model with custom functions

Use `CustomRegistry` when a service reloads a graph with
[user-defined derivatives](custom.md). The registry belongs to the
application. Each binding associates a stable number with a specific
unary or binary rule. A file contains the number and argument indices.
Code, callback addresses, parameters and captured objects stay in the
application.

## Producer and consumer

In this example, the model schema assigns ID `1001` to a quadratic
cost with coefficient 3. The consumer creates a fresh callback. Either
side can run in a different process or on a different supported target.

```cpp
#include <adjointforge/registry.hpp>

namespace af = adjointforge;

af::CustomUnary cost(double coefficient) {
    return {
        [coefficient](double x) { return coefficient*x*x; },
        [coefficient](double x) { return 2*coefficient*x; },
        [coefficient](double)   { return 2*coefficient; }
    };
}

std::vector<std::uint8_t> saveModel() {
    const auto fee = cost(3);
    af::CustomRegistry writer;
    writer.bind(1001, fee);
    af::Recorder r;
    auto x = r.input();
    return writer.serialize(r.finalize(fee(x) + x));
}

int main() {
    const auto bytes = saveModel();
    af::CustomRegistry reader;
    reader.bind(1001, cost(3));
    const auto f = reader.deserialize(bytes);
    auto w = f.createWorkspace();
    w.setInputs({2});
    f.forward(w);
    f.reverse(w);
    return w.value() == 14 && w.gradient(0) == 13 ? 0 : 1;
}
```

- Bind the original wrapper or a copy when writing. A newly constructed
  wrapper is a distinct rule even if it wraps the same C++ function.
- Assign IDs from 1 through 4,294,967,295. Duplicate IDs, duplicate
  registrations of one wrapper and out-of-range IDs throw
  `std::invalid_argument`. `size()` counts the bindings.
- Keep an explicit schema for the ID, arity, value, derivatives and
  captured data. Allocate a new ID when the definition changes. Two
  different strikes in a pricing model require distinct IDs. The reader
  checks ID and arity. It cannot detect different semantics or captured
  parameters for a matching ID.
- Bind just the rules a model is allowed to use. Authenticate externally
  supplied files and configuration before loading. Reading a file does
  not invoke any callback. Later evaluation or optimization can execute
  the bound functions.
- Finish binding before sharing the registry among threads. Const
  operations may run concurrently. Reading retains shared ownership of
  only the referenced callbacks in the restored function. Keep any
  module containing the callback code loaded for their full lifetime.

## Compatibility and errors

`registry.serialize(f)` emits the usual [version 1](serialization.md)
bytes when the graph has no custom operations. Otherwise all live rules
must be registered and it emits version 2. `registry.deserialize(bytes,
limits)` reads both versions with the same `DeserializeLimits`. Missing
bindings and mismatches throw `std::invalid_argument`. The plain
`serialize` and `deserialize` functions continue to support version 1 only.
The [option strip benchmark](../benchmarks/custom.md) measures both formats.

For [application-owned buffers](serialization.md#application-owned-buffers),
use `adjointforge::serializedSize(f)` with
`registry.serializeInto(f, data, capacity)` and
`registry.deserializeFrom(data, count, limits)`. The registry checks all
bindings before modifying the destination. A single immutable registry
can serve multiple threads with independent buffers.

## Version 2 layout

Version 2 uses the same header, counts, record size, built-in tags, output
list and CRC-32 as version 1. The version field is 2. At least one record
has tag 11. Its layout is as follows.

| Offset | Width | Field |
| --- | --- | --- |
| 0 | 1 | Tag 11 |
| 1 | 1 | Zero |
| 2 | 1 | Arity 1 or 2 |
| 3 | 1 | Zero |
| 4 | 4 | First operand index |
| 8 | 4 | Second operand index, zero for unary calls |
| 12 | 4 | Nonzero application rule ID |

All four-byte integers are little-endian. Both operands must be earlier
numeric nodes. Repeating an operand in a binary call retains arity 2.
Unknown versions, operations, malformed fields, unreachable operations
and invalid references are rejected. The independent [wire fixture](../tests/registry.cpp)
exercises both arities and a rule ID above the signed 32-bit range.
