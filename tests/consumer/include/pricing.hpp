#pragma once

namespace pricing {
struct Quote {
    double value;
    double dCash;
    double dRate;
};

double price(double cash, double rate);
Quote checkpointRisk(double cash, double rate);
Quote sparseRisk(double cash, double rate);
Quote priceWithRisk(double cash, double rate);
double rateCurvature(double cash, double rate);
double compactPrice(double cash, double rate);
} // namespace pricing
