#include "Camera1.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

double luminance(const Image& image, int x, int y) {
    const auto index = (static_cast<std::size_t>(y) *
                       static_cast<std::size_t>(image.width) +
                       static_cast<std::size_t>(x)) *
                      static_cast<std::size_t>(image.channels);
    return 0.299 * image.data[index] +
           0.587 * image.data[index + 1] +
           0.114 * image.data[index + 2];
}

}  // namespace

bool Camera1::histogram_equalization(std::string* error_message) {
    if (!has_image() || (channels() != 1 && channels() != 3)) {
        return fail(error_message, "Camera1 requires a loaded grayscale or RGB image");
    }

    std::vector<std::uint64_t> histogram(256, 0);
    const auto total_pixels = static_cast<std::uint64_t>(image_.pixel_count());

    if (channels() == 1) {
        for (const auto value : image_.data) {
            ++histogram[value];
        }
    } else {
        for (int y = 0; y < height(); ++y) {
            for (int x = 0; x < width(); ++x) {
                const auto gray = static_cast<int>(std::lround(luminance(image_, x, y)));
                ++histogram[static_cast<std::size_t>(std::clamp(gray, 0, 255))];
            }
        }
    }

    std::vector<std::uint8_t> mapping(256, 0);
    std::uint64_t cumulative = 0;
    std::uint64_t first_nonzero_cdf = 0;
    for (std::size_t value = 0; value < histogram.size(); ++value) {
        cumulative += histogram[value];
        if (first_nonzero_cdf == 0 && cumulative != 0) {
            first_nonzero_cdf = cumulative;
        }
    }

    const auto denominator = total_pixels - first_nonzero_cdf;
    cumulative = 0;
    for (std::size_t value = 0; value < histogram.size(); ++value) {
        cumulative += histogram[value];
        if (denominator == 0) {
            mapping[value] = static_cast<std::uint8_t>(value);
        } else if (cumulative <= first_nonzero_cdf) {
            // Values below the first populated histogram bin map to black.
            mapping[value] = 0;
        } else {
            const auto normalized =
                static_cast<double>(cumulative - first_nonzero_cdf) /
                static_cast<double>(denominator);
            mapping[value] = to_byte(normalized * 255.0);
        }
    }

    if (channels() == 1) {
        for (auto& value : image_.data) {
            value = mapping[value];
        }
    } else {
        // Equalize luminance and scale each RGB triplet by the luminance ratio.
        for (int y = 0; y < height(); ++y) {
            for (int x = 0; x < width(); ++x) {
                const auto index = (static_cast<std::size_t>(y) *
                                    static_cast<std::size_t>(width()) +
                                    static_cast<std::size_t>(x)) * 3U;
                const auto old_luminance = luminance(image_, x, y);
                const auto gray = static_cast<int>(std::lround(old_luminance));
                const auto new_luminance =
                    static_cast<double>(mapping[static_cast<std::size_t>(std::clamp(gray, 0, 255))]);

                if (old_luminance <= std::numeric_limits<double>::epsilon()) {
                    image_.data[index] = to_byte(new_luminance);
                    image_.data[index + 1] = to_byte(new_luminance);
                    image_.data[index + 2] = to_byte(new_luminance);
                } else {
                    const auto ratio = new_luminance / old_luminance;
                    image_.data[index] = to_byte(image_.data[index] * ratio);
                    image_.data[index + 1] = to_byte(image_.data[index + 1] * ratio);
                    image_.data[index + 2] = to_byte(image_.data[index + 2] * ratio);
                }
            }
        }
    }

    if (error_message != nullptr) {
        error_message->clear();
    }
    return true;
}

bool Camera1::mean_filtering(int kernel_size, std::string* error_message) {
    if (!has_image() || (channels() != 1 && channels() != 3)) {
        return fail(error_message, "Camera1 requires a loaded grayscale or RGB image");
    }
    if (kernel_size <= 0 || kernel_size % 2 == 0) {
        return fail(error_message, "Mean-filter kernel size must be a positive odd number");
    }

    const auto radius = kernel_size / 2;
    const auto area = static_cast<std::uint64_t>(kernel_size) *
                      static_cast<std::uint64_t>(kernel_size);
    std::vector<std::uint8_t> filtered(image_.data.size(), 0);

    for (int y = 0; y < height(); ++y) {
        for (int x = 0; x < width(); ++x) {
            const auto output_index =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(width()) +
                 static_cast<std::size_t>(x)) * static_cast<std::size_t>(channels());

            for (int channel = 0; channel < channels(); ++channel) {
                std::uint64_t sum = 0;
                for (int offset_y = -radius; offset_y <= radius; ++offset_y) {
                    const auto sample_y = clamp_coordinate(y + offset_y, 0, height() - 1);
                    for (int offset_x = -radius; offset_x <= radius; ++offset_x) {
                        const auto sample_x = clamp_coordinate(x + offset_x, 0, width() - 1);
                        const auto sample_index =
                            (static_cast<std::size_t>(sample_y) * static_cast<std::size_t>(width()) +
                             static_cast<std::size_t>(sample_x)) * static_cast<std::size_t>(channels()) +
                            static_cast<std::size_t>(channel);
                        sum += image_.data[sample_index];
                    }
                }
                filtered[output_index + static_cast<std::size_t>(channel)] =
                    static_cast<std::uint8_t>((sum + area / 2U) / area);
            }
        }
    }

    image_.data.swap(filtered);
    if (error_message != nullptr) {
        error_message->clear();
    }
    return true;
}
