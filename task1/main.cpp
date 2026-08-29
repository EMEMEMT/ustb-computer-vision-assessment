#include "Camera1.h"
#include "Camera2.h"

#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <string>

namespace {

void print_usage(const char* program_name) {
    std::cout
        << "Usage:\n"
        << "  " << program_name << " equalize <input> <output>\n"
        << "  " << program_name << " mean     <input> <output> [kernel_size]\n"
        << "  " << program_name << " noise    <input> <output> [mean] [stddev] [seed]\n"
        << "  " << program_name << " denoise  <input> <output> [kernel_size] [sigma]\n\n"
        << "Supported input/output formats: PGM, PPM, PNG, JPG/JPEG, BMP and TGA.\n"
        << "Examples:\n"
        << "  " << program_name << " equalize input.pgm equalized.pgm\n"
        << "  " << program_name << " mean input.ppm mean.ppm 5\n"
        << "  " << program_name << " noise input.pgm noisy.pgm 0 20 1234\n"
        << "  " << program_name << " denoise noisy.pgm clean.pgm 5 1.2\n";
}

bool parse_int(const std::string& text, int& value) {
    try {
        std::size_t consumed = 0;
        value = std::stoi(text, &consumed);
        return consumed == text.size();
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_double(const std::string& text, double& value) {
    try {
        std::size_t consumed = 0;
        value = std::stod(text, &consumed);
        return consumed == text.size();
    } catch (const std::exception&) {
        return false;
    }
}

bool parse_seed(const std::string& text, std::uint32_t& value) {
    try {
        std::size_t consumed = 0;
        const auto parsed = std::stoull(text, &consumed);
        if (consumed != text.size() ||
            parsed > std::numeric_limits<std::uint32_t>::max()) {
            return false;
        }
        value = static_cast<std::uint32_t>(parsed);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc < 2 || std::string(argv[1]) == "--help" ||
        std::string(argv[1]) == "-h") {
        print_usage(argv[0]);
        return argc < 2 ? 1 : 0;
    }

    const std::string operation = argv[1];
    if (argc < 4) {
        std::cerr << "Not enough arguments.\n\n";
        print_usage(argv[0]);
        return 1;
    }

    const std::string input_filename = argv[2];
    const std::string output_filename = argv[3];
    std::string error;

    if (operation == "equalize" || operation == "mean") {
        Camera1 camera;
        if (!camera.load_image(input_filename, &error)) {
            std::cerr << "Failed to load image: " << error << '\n';
            return 1;
        }

        bool success = false;
        if (operation == "equalize") {
            if (argc != 4) {
                std::cerr << "equalize does not accept extra arguments.\n";
                return 1;
            }
            success = camera.histogram_equalization(&error);
        } else {
            int kernel_size = 3;
            if (argc > 5 || (argc == 5 && !parse_int(argv[4], kernel_size))) {
                std::cerr << "kernel_size must be a positive odd integer.\n";
                return 1;
            }
            success = camera.mean_filtering(kernel_size, &error);
        }

        if (!success || !camera.save_image(output_filename, &error)) {
            std::cerr << "Camera1 operation failed: " << error << '\n';
            return 1;
        }
    } else if (operation == "noise" || operation == "denoise") {
        Camera2 camera;
        if (!camera.load_image(input_filename, &error)) {
            std::cerr << "Failed to load image: " << error << '\n';
            return 1;
        }

        bool success = false;
        if (operation == "noise") {
            double mean = 0.0;
            double standard_deviation = 10.0;
            std::uint32_t seed = 0;
            if (argc > 7 ||
                (argc >= 5 && !parse_double(argv[4], mean)) ||
                (argc >= 6 && !parse_double(argv[5], standard_deviation)) ||
                (argc == 7 && !parse_seed(argv[6], seed))) {
                std::cerr << "noise parameters: [mean] [stddev] [seed].\n";
                return 1;
            }
            success = camera.add_gaussian_noise(mean, standard_deviation, seed, &error);
        } else {
            int kernel_size = 3;
            double sigma = 1.0;
            if (argc > 6 ||
                (argc >= 5 && !parse_int(argv[4], kernel_size)) ||
                (argc == 6 && !parse_double(argv[5], sigma))) {
                std::cerr << "denoise parameters: [kernel_size] [sigma].\n";
                return 1;
            }
            success = camera.denoise(kernel_size, sigma, &error);
        }

        if (!success || !camera.save_image(output_filename, &error)) {
            std::cerr << "Camera2 operation failed: " << error << '\n';
            return 1;
        }
    } else {
        std::cerr << "Unknown operation: " << operation << "\n\n";
        print_usage(argv[0]);
        return 1;
    }

    std::cout << "Saved processed image to " << output_filename << '\n';
    return 0;
}
