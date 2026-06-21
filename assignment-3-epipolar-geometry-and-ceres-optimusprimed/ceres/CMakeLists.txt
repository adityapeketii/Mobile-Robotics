# Boilerplate
cmake_minimum_required(VERSION 3.10)
project(ExtrinsicEstimation-mr-a3-task1)

# Set C++17 standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find Eigen
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Find Ceres
# This one command finds Ceres and all its dependencies (glog, etc.)
find_package(Ceres REQUIRED)


# --- EXECUTABLE FOR TASK 1.2 ---
add_executable(robust_solver task1_2.cpp)

# Link libraries for your new program
target_link_libraries(robust_solver PRIVATE 
    Ceres::ceres
)




# -------------------------------
# Executable for your BA code
# -------------------------------
