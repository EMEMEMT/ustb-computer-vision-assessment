#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

struct Image {
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<std::uint8_t> data;

    [[nodiscard]] bool empty() const noexcept;
    [[nodiscard]] std::size_t pixel_count() const noexcept;
    [[nodiscard]] std::size_t byte_count() const noexcept;

    void clear() noexcept;
};

class Camera {
public:
    Camera() = default;
    explicit Camera(const std::string& filename);
    virtual ~Camera() = default;

    // Read a binary PGM (grayscale) or PPM (RGB) image.
    bool load_image(const std::string& filename,
                    std::string* error_message = nullptr);

    // Save a grayscale image as PGM or an RGB image as PPM.
    bool save_image(const std::string& filename,
                    std::string* error_message = nullptr) const;

    [[nodiscard]] bool has_image() const noexcept;
    [[nodiscard]] int width() const noexcept;
    [[nodiscard]] int height() const noexcept;
    [[nodiscard]] int channels() const noexcept;

    [[nodiscard]] const Image& image() const noexcept;
    [[nodiscard]] Image& image() noexcept;

    void clear_image() noexcept;

protected:
    Image image_;
};
