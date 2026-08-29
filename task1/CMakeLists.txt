cmake_minimum_required(VERSION 3.16)
project(task1_camera LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(camera_base src/Camera.cpp src/Camera1.cpp src/Camera2.cpp src/stb_impl.cpp)
target_include_directories(camera_base PUBLIC include PRIVATE third_party)
if (MSVC)
    target_compile_definitions(camera_base PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

add_executable(camera_demo main.cpp)
target_link_libraries(camera_demo PRIVATE camera_base)
target_include_directories(camera_demo PRIVATE include)

if (MSVC)
    target_compile_options(camera_base PRIVATE /W4 /permissive-)
else()
    target_compile_options(camera_base PRIVATE -Wall -Wextra -Wpedantic)
endif()
