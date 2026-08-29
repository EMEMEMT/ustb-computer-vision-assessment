#pragma once

#include "Camera.h"

#include <cstdint>
#include <string>


class Camera2 : public Camera {
public:
    using Camera::Camera;

  
    bool add_gaussian_noise(double mean = 0.0,
                            double standard_deviation = 10.0,
                            std::uint32_t seed = 0,
                            std::string* error_message = nullptr);


    bool denoise(int kernel_size = 3,
                 double sigma = 1.0,
                 std::string* error_message = nullptr);
};

