#include "model.hpp"

#ifdef EXPECTED_BITS
static_assert(sizeof(void*) * 8 == EXPECTED_BITS, "Unexpected consumer target width");
#endif

int main() {
    adjointforge::Tape tape;
    auto output = square(tape.input());
    auto result = tape.evaluate(output, {3.0});
    return result.value == 9.0 && result.gradient.at(0) == 6.0 ? 0 : 1;
}
