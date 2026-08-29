#include "Camera2.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace {

bool fail(std::string* error_message, const std::string& message) {
    if (error_message != nullptr) {
        *error_message = message;
    }
    return false;
}

std::uint8_t to_byte(double value) {
    value = std::clamp(value, 0.0, 255.0);
    return static_cast<std::uint8_t>(std::lround(value));
}

int clamp_coordinate(int value, int lower, int upper) {
    return std::clamp(value, lower, upper);
}


double standard_normal(std::mt19937& generator,
                       std::uniform_real_distribution<double>& uniform) {
    constexpr double two_pi = 6.283185307179586476925286766559;
    double u1 = 0.0;
    while (u1 <= std::numeric_limits<double>::min()) {
        u1 = uniform(generator);
    }
    const auto u2 = uniform(generator);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(two_pi * u2);
}

}  // namespace

bool Camera2::add_gaussian_noise(double mean,
                                 double standard_deviation,
                                 std::uint32_t seed,
                                 std::string* error_message) {
    if (!has_image() || (channels() != 1 && channels() != 3)) {
        return fail(error_message, "Camera2 requires a loaded grayscale or RGB image");
    }
    if (!std::isfinite(mean) || !std::isfinite(standard_deviation) ||
        standard_deviation < 0.0) {
        return fail(error_message, "Noise mean must be finite and standard deviation must be non-negative");
    }

    std::random_device random_device;
    const auto actual_seed = seed == 0 ? random_device() : seed;
    std::mt19937 generator(actual_seed);
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    for (auto& value : image_.data) {
        const auto noise = mean + standard_deviation * standard_normal(generator, uniform);
        value = to_byte(static_cast<double>(value) + noise);
    }

    if (error_message != nullptr) {
        error_message->clear();
    }
    return true;
}

bool Camera2::denoise(int kernel_size,
                      double sigma,
                      std::string* error_message) {
    if (!has_image() || (channels() != 1 && channels() != 3)) {
        return fail(error_message, "Camera2 requires a loaded grayscale or RGB image");
    }
    if (kernel_size <= 0 || kernel_size % 2 == 0) {
        return fail(error_message, "Denoise kernel size must be a positive odd number");
    }
    if (!std::isfinite(sigma) || sigma <= 0.0) {
        return fail(error_message, "Denoise sigma must be a positive finite number");
    }

    const auto radius = kernel_size / 2;
    const auto channel_count = channels();
    std::vector<double> kernel(static_cast<std::size_t>(kernel_size) *
                                static_cast<std::size_t>(kernel_size));
    double weight_sum = 0.0;
    const auto sigma_squared = sigma * sigma;

    for (int offset_y = -radius; offset_y <= radius; ++offset_y) {
        for (int offset_x = -radius; offset_x <= radius; ++offset_x) {
            const auto distance_squared = static_cast<double>(offset_x) * offset_x +
                                          static_cast<double>(offset_y) * offset_y;
            const auto weight = std::exp(-distance_squared / (2.0 * sigma_squared));
            const auto kernel_index = static_cast<std::size_t>(offset_y + radius) *
                                      static_cast<std::size_t>(kernel_size) +
                                      static_cast<std::size_t>(offset_x + radius);
            kernel[kernel_index] = weight;
            weight_sum += weight;
        }
    }
    for (auto& weight : kernel) {
        weight /= weight_sum;
    }

    std::vector<std::uint8_t> filtered(image_.data.size(), 0);
    for (int y = 0; y < height(); ++y) {
        for (int x = 0; x < width(); ++x) {
            const auto output_index =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(width()) +
                 static_cast<std::size_t>(x)) * static_cast<std::size_t>(channel_count);

            for (int channel = 0; channel < channel_count; ++channel) {
                double weighted_sum = 0.0;
                for (int offset_y = -radius; offset_y <= radius; ++offset_y) {
                    const auto sample_y = clamp_coordinate(y + offset_y, 0, height() - 1);
                    for (int offset_x = -radius; offset_x <= radius; ++offset_x) {
                        const auto sample_x = clamp_coordinate(x + offset_x, 0, width() - 1);
                        const auto sample_index =
                            (static_cast<std::size_t>(sample_y) * static_cast<std::size_t>(width()) +
                             static_cast<std::size_t>(sample_x)) * static_cast<std::size_t>(channel_count) +
                            static_cast<std::size_t>(channel);
                        const auto kernel_index = static_cast<std::size_t>(offset_y + radius) *
                                                  static_cast<std::size_t>(kernel_size) +
                                                  static_cast<std::size_t>(offset_x + radius);
                        weighted_sum += static_cast<double>(image_.data[sample_index]) *
                                        kernel[kernel_index];
                    }
                }
                filtered[output_index + static_cast<std::size_t>(channel)] =
                    to_byte(weighted_sum);
            }
        }
    }

    image_.data.swap(filtered);
    if (error_message != nullptr) {
        error_message->clear();
    }
    return true;
}
