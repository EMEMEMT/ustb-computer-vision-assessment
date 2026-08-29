#pragma once

#include "Camera.h"

#include <string>

class Camera1 : public Camera {
public:
    using Camera::Camera;


    bool histogram_equalization(std::string* error_message = nullptr);


    bool mean_filtering(int kernel_size = 3,
                       std::string* error_message = nullptr);
};

