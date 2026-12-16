// Minimal local-only C ABI for Ruckig state-to-state scalar progress trajectories.
#include <ruckig/ruckig.hpp>
#include <array>
#include <cmath>

struct ScalarTrajectory { ruckig::Trajectory<1> trajectory; };

extern "C" {
__declspec(dllexport) void* progress_create(double velocity, double acceleration, double jerk, double minimum_duration) {
    try {
        if (!(velocity > 0 && acceleration > 0 && jerk > 0 && minimum_duration >= 0)) return nullptr;
        ruckig::Ruckig<1> generator;
        ruckig::InputParameter<1> input;
        input.current_position = {0.0};
        input.current_velocity = {0.0};
        input.current_acceleration = {0.0};
        input.target_position = {1.0};
        input.target_velocity = {0.0};
        input.target_acceleration = {0.0};
        input.max_velocity = {velocity};
        input.max_acceleration = {acceleration};
        input.max_jerk = {jerk};
        input.minimum_duration = minimum_duration;
        auto out = new ScalarTrajectory;
        if (generator.calculate(input, out->trajectory) < 0) { delete out; return nullptr; }
        return out;
    } catch (...) { return nullptr; }
}
__declspec(dllexport) double progress_duration(void* handle) {
    return static_cast<ScalarTrajectory*>(handle)->trajectory.get_duration();
}
__declspec(dllexport) void progress_sample(void* handle, double t, double* output) {
    std::array<double, 1> p, v, a;
    static_cast<ScalarTrajectory*>(handle)->trajectory.at_time(t, p, v, a);
    output[0] = p[0]; output[1] = v[0]; output[2] = a[0];
}
__declspec(dllexport) void progress_destroy(void* handle) { delete static_cast<ScalarTrajectory*>(handle); }
}
