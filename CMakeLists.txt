cmake_minimum_required(VERSION 3.16)
project(rgbd_bundle_adjustment LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED)

# Core library
add_library(rgbd_core
  src/TumRgbdDataset.cpp
)
target_include_directories(rgbd_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(rgbd_core PUBLIC ${OpenCV_LIBS})

# Dev tools
add_executable(visualize_dataset tools/visualize_dataset.cpp)
target_link_libraries(visualize_dataset PRIVATE rgbd_core)



# Main pipeline
add_executable(main_pipeline src/main.cpp)
target_link_libraries(main_pipeline PRIVATE rgbd_core Ceres::ceres)
