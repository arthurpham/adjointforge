#include "model.hpp"

adjointforge::Tape::Var square(adjointforge::Tape::Var x) {
    return x * x;
}
