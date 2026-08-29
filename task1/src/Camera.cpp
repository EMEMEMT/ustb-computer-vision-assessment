#include "Camera.h"

#include "stb_image.h"
#include "stb_image_write.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <string>
#include <utility>

namespace {

bool set_error(std::string* error_message, const std::string& message) {
    if (error_message != nullptr) {
        *error_message = message;
    }
    return false;
}

std::string extension_lowercase(const std::string& filename) {
    const auto dot = filename.find_last_of('.');
    if (dot == std::string::npos) {
        return {};
    }

    std::string extension = filename.substr(dot);
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    return extension;
}

bool checked_byte_count(int width, int height, int channels,
                        std::size_t& result) {
    if (width <= 0 || height <= 0 || channels <= 0) {
        return false;
    }
    const auto max_size = std::numeric_limits<std::size_t>::max();
    const auto width_size = static_cast<std::size_t>(width);
    const auto height_size = static_cast<std::size_t>(height);
    const auto channels_size = static_cast<std::size_t>(channels);
    if (width_size > max_size / height_size ||
        width_size * height_size > max_size / channels_size) {
        return false;
    }
    result = width_size * height_size * channels_size;
    return true;
}

bool save_pnm(const Image& image, const std::string& filename,
              std::string* error_message) {
    std::ofstream output(filename, std::ios::binary);
    if (!output) {
        return set_error(error_message, "Cannot open output image file: " + filename);
    }

    output << (image.channels == 1 ? "P5\n" : "P6\n")
           << image.width << ' ' << image.height << "\n255\n";
    output.write(reinterpret_cast<const char*>(image.data.data()),
                 static_cast<std::streamsize>(image.data.size()));
    if (!output) {
        return set_error(error_message, "Failed while writing PGM/PPM pixels");
    }
    return true;
}

}  // namespace

bool Image::empty() const noexcept {
    return width <= 0 || height <= 0 || channels <= 0 || data.empty();
}

std::size_t Image::pixel_count() const noexcept {
    if (width <= 0 || height <= 0) {
        return 0;
    }
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
}

std::size_t Image::byte_count() const noexcept {
    return data.size();
}

void Image::clear() noexcept {
    width = 0;
    height = 0;
    channels = 0;
    data.clear();
}

Camera::Camera(const std::string& filename) {
    load_image(filename);
}

bool Camera::load_image(const std::string& filename,
                        std::string* error_message) {
    int loaded_width = 0;
    int loaded_height = 0;
    int source_channels = 0;

    stbi_uc* pixels = stbi_load(filename.c_str(), &loaded_width, &loaded_height,
                                &source_channels, 3);
    if (pixels == nullptr) {
        const char* reason = stbi_failure_reason();
        return set_error(error_message,
                         "Cannot load image '" + filename + "': " +
                             (reason == nullptr ? "unknown decoder error" : reason));
    }

    const int channels = source_channels <= 2 ? 1 : 3;
    std::size_t byte_count = 0;
    if (!checked_byte_count(loaded_width, loaded_height, channels, byte_count)) {
        stbi_image_free(pixels);
        return set_error(error_message, "Image dimensions are too large");
    }

    Image loaded;
    loaded.width = loaded_width;
    loaded.height = loaded_height;
    loaded.channels = channels;
    loaded.data.resize(byte_count);

    if (channels == 1) {
        for (std::size_t pixel = 0; pixel < loaded.pixel_count(); ++pixel) {
            const auto red = pixels[pixel * 3U];
            const auto green = pixels[pixel * 3U + 1U];
            const auto blue = pixels[pixel * 3U + 2U];
            const auto gray = static_cast<double>(
                std::lround(0.299 * red + 0.587 * green + 0.114 * blue));
            loaded.data[pixel] = static_cast<std::uint8_t>(
                std::clamp(gray, 0.0, 255.0));
        }
    } else {
        std::copy(pixels, pixels + byte_count, loaded.data.begin());
    }
    stbi_image_free(pixels);

    image_ = std::move(loaded);
    if (error_message != nullptr) {
        error_message->clear();
    }
    return true;
}

bool Camera::save_image(const std::string& filename,
                        std::string* error_message) const {
    if (image_.empty() || (image_.channels != 1 && image_.channels != 3)) {
        return set_error(error_message, "No valid grayscale or RGB image is loaded");
    }

    std::size_t expected_bytes = 0;
    if (!checked_byte_count(image_.width, image_.height, image_.channels,
                            expected_bytes) ||
        image_.data.size() != expected_bytes) {
        return set_error(error_message, "Image metadata and pixel buffer size do not match");
    }

    const auto extension = extension_lowercase(filename);
    bool success = false;
    if (extension == ".pgm" || extension == ".ppm") {
        success = save_pnm(image_, filename, error_message);
    } else if (extension == ".png") {
        success = stbi_write_png(filename.c_str(), image_.width, image_.height,
                                 image_.channels, image_.data.data(),
                                 image_.width * image_.channels) != 0;
    } else if (extension == ".jpg" || extension == ".jpeg") {
        success = stbi_write_jpg(filename.c_str(), image_.width, image_.height,
                                 image_.channels, image_.data.data(), 95) != 0;
    } else if (extension == ".bmp") {
        success = stbi_write_bmp(filename.c_str(), image_.width, image_.height,
                                 image_.channels, image_.data.data()) != 0;
    } else if (extension == ".tga") {
        success = stbi_write_tga(filename.c_str(), image_.width, image_.height,
                                 image_.channels, image_.data.data()) != 0;
    } else {
        return set_error(error_message,
                         "Unsupported output extension; use .png, .jpg, .bmp, .tga, .pgm or .ppm");
    }

    if (!success) {
        return set_error(error_message, "Failed while writing image: " + filename);
    }
    if (error_message != nullptr) {
        error_message->clear();
    }
    return true;
}

bool Camera::has_image() const noexcept {
    return !image_.empty();
}

int Camera::width() const noexcept {
    return image_.width;
}

int Camera::height() const noexcept {
    return image_.height;
}

int Camera::channels() const noexcept {
    return image_.channels;
}

const Image& Camera::image() const noexcept {
    return image_;
}

Image& Camera::image() noexcept {
    return image_;
}

void Camera::clear_image() noexcept {
    image_.clear();
}
