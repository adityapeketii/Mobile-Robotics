# Boilerplate
cmake_minimum_required(VERSION 3.10)
project(ExtrinsicEstimation-mr-task1-a3)

# Set C++17 standard (needed for std::filesystem)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Eigen
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Find Ceres
# This one command finds Ceres and all its dependencies (glog, etc.)
find_package(Ceres REQUIRED)

# Add your executable
# I've named the output file 'extrinsic_solver_quat'
add_executable(extrinsic_solver_quat task1.cc)

# Link all the libraries!
target_link_libraries(extrinsic_solver_quat PRIVATE 
    Ceres::ceres
)

