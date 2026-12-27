#include "model.hpp"
#include <pricing.hpp>
#include <cmath>

namespace pricing {
template<class T>
T discounted(T cash, T rate) {
    using std::exp;
    return cash * exp(-2.0 * rate);
}

double price(double cash, double rate) {
    return discounted(cash, rate);
}

adjointforge::Function recordPrice() {
    adjointforge::Recorder recorder;
    auto cash = recorder.input();
    auto rate = recorder.input();
    return recorder.finalize(discounted(cash, rate));
}
} // namespace pricing
