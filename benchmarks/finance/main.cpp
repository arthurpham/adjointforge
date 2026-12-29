#include "bermudan.hpp"
#include "calibration.hpp"
#include "curves.hpp"
#include "cva.hpp"
#include "portfolio.hpp"
#include "scenarios.hpp"

namespace {
finance::Config parse(int argc, char** argv) {
    if (argc < 4 || argc > 6)
        throw std::invalid_argument("Usage: adjointforge_finance_benchmark CASE METHOD WORKERS [--smoke] [--audit]");
    const std::string_view count = argv[3];
    if (count != "1" && count != "2" && count != "4")
        throw std::invalid_argument("Workers must be 1, 2 or 4");
    finance::Config c{argv[1], argv[2], static_cast<finance::Size>(count[0]-'0')};
    for (int i = 4; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--smoke" && !c.smoke) c.smoke = true;
        else if (arg == "--audit" && !c.audit) c.audit = true;
        else throw std::invalid_argument("Invalid or duplicate flag");
    }
    const auto reference = c.scenario == "calibration" ? "analytic" : "price";
    if (!c.adjoint() && c.method != reference && c.method != "bumps")
        throw std::invalid_argument("Unknown method for this case");
    if (!c.adjoint() && c.workers != 1)
        throw std::invalid_argument("Double controls are serial");
    return c;
}
} // namespace

int main(int argc, char** argv) try {
    using namespace finance;
    const auto c = parse(argc, argv);
    if (c.scenario == "curves") scenarios(c, Curves{});
    else if (c.scenario == "bermudan") scenarios(c, Bermudan{});
    else if (c.scenario == "portfolio") scenarios(c, Portfolio{c.smoke});
    else if (c.scenario == "calibration") calibration::run(c);
    else if (c.scenario == "cva") cva::run(c);
    else throw std::invalid_argument("Unknown finance case");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
