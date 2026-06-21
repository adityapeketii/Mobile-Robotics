// Solver Libraries
#include <ceres/ceres.h>
#include <ceres/rotation.h>

// File io libraries
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <filesystem> // For C++17 directory creation
#include <cmath>      // For std::sqrt

// Eigen libraries
#include <Eigen/Core>
#include <Eigen/Dense>

struct Correspondence{
    Eigen::Vector2d pixel; //(px,py)
    Eigen::Vector3d point3d; //(x,y,z)
};

// Ceres cost function (MODIFIED FOR QUATERNIONS)
struct ReprojectionError{
    const Correspondence correspondence;
    Eigen::Matrix3d K; //Intrinsic Matrix

    //constructor for this struct
    ReprojectionError(const Correspondence correspondence,
                const Eigen::Matrix3d &K) : correspondence(correspondence),K(K) {}
    
    // operator() now takes TWO parameter blocks: translation[3] and rotation[4]
    template <typename T>
    bool operator()(const T* const translation, const T* const rotation, T* residuals) const {
        
        T points[3] = {
            T(correspondence.point3d[0]),
            T(correspondence.point3d[1]),
            T(correspondence.point3d[2])
        };
        
        T p_rotated[3];
        
        // 1. Rotate the point using the Quaternion
        //    'rotation' is [qw, qx, qy, qz]
        ceres::QuaternionRotatePoint(rotation, points, p_rotated);
        
        // 2. Translate the point
        T p_final[3];
        p_final[0] = p_rotated[0] + translation[0];
        p_final[1] = p_rotated[1] + translation[1];
        p_final[2] = p_rotated[2] + translation[2];
        
        // p_final is the transformed coordinates from world to cam frame
        T Z_cam = p_final[2];
        if(Z_cam < T(1e-6)) Z_cam  = T(1e-6); // Safeguard
        
        T xp = p_final[0] / Z_cam;
        T yp = p_final[1] / Z_cam;

        // Apply intrinsics
        T predicted_x = T(K(0, 0)) * xp + T(K(0, 2));
        T predicted_y = T(K(1, 1)) * yp + T(K(1, 2));

        // Calculate residuals
        residuals[0] = predicted_x - T(correspondence.pixel[0]);
        residuals[1] = predicted_y - T(correspondence.pixel[1]);
        return true;
    }

    // Factory method (MODIFIED)
    // Now creates a cost function with 2 residuals, 3 translation params, 4 rotation params
    static ceres::CostFunction *Create(const Correspondence &corres, const Eigen::Matrix3d &K) {
        return (new ceres::AutoDiffCostFunction<ReprojectionError, 2, 3, 4>(
            new ReprojectionError(corres, K)
        ));
    }
};

// Helper function to load correspondences (Unchanged)
std::vector<Correspondence> LoadCorrespondences(const std::string& path) {
    std::ifstream file(path);
    std::vector<Correspondence> corrs;
    if (!file.is_open()) {
        std::cerr << "Unable to open correspondences file: " << path << std::endl;
        return corrs;
    }
    double px, py, X, Y, Z;
    int idx;
    while (file >> px >> py >> X >> Y >> Z >> idx) {
        Correspondence c;
        c.pixel = Eigen::Vector2d(px, py);
        c.point3d = Eigen::Vector3d(X, Y, Z);
        corrs.push_back(c);
    }
    return corrs;
}

// NEW Helper function to read pose (tx, ty, tz, qw, qx, qy, qz)
bool readPose(const std::string& filename, double translation[3], double rotation[4]) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening pose file: " << filename << std::endl;
        return false;
    }
    file >> translation[0] >> translation[1] >> translation[2]
         >> rotation[0] >> rotation[1] >> rotation[2] >> rotation[3];
    
    // Normalize the quaternion to be safe
    double norm = std::sqrt(rotation[0] * rotation[0] +
                            rotation[1] * rotation[1] +
                            rotation[2] * rotation[2] +
                            rotation[3] * rotation[3]);
    if (norm < 1e-12) norm = 1.0;
    for (int i = 0; i < 4; ++i) rotation[i] /= norm;

    return true;
}

// NEW Helper to convert (trans, quat) to 4x4 Matrix
Eigen::Matrix4d PoseToMatrix(const double translation[3], const double rotation[4]) {
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    
    // 1. Convert Quaternion to Rotation Matrix
    double R_matrix[9]; // 3x3 row-major
    ceres::QuaternionToRotation(rotation, R_matrix);
    
    T.block<3,3>(0,0) = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(R_matrix);
    
    // 2. Set Translation
    T.block<3,1>(0,3) = Eigen::Map<const Eigen::Vector3d>(translation);
    
    return T;
}


// ----------------------------------------------------
// MODIFIED MAIN FUNCTION
// ----------------------------------------------------
int main(){
    Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
    K(0, 0) = 800.0; // fx
    K(1, 1) = 800.0; // fy
    K(0, 2) = 320.0; // cx
    K(1, 2) = 240.0; // cy

    // 1. Create the output directory
    std::string output_dir = "../results_task_1_noise_added";
    try {
        std::filesystem::create_directory(output_dir);
    } catch (const std::exception& e) {
        std::cerr << "Error creating directory: " << e.what() << std::endl;
        return 1;
    }

    // 2. Loop through all 5 pose files
    for (int i = 0; i < 5; ++i) {
        std::string corr_filename = "../data/Correspondences/pose_" + std::to_string(i) + ".txt";
        std::string noisy_filename = "../data/init/pose_noisy" + std::to_string(i) + ".txt";
        std::string gt_filename = "../data/init/pose_gt" + std::to_string(i) + ".txt";
        
        std::cout << "--- Processing file: " << corr_filename << " ---" << std::endl;

        // 3. Create the output file stream
        std::string out_filename = output_dir + "/pose_" + std::to_string(i) + "_results.txt";
        std::ofstream out_file(out_filename);
        if (!out_file.is_open()) {
            std::cerr << "Failed to open output file: " << out_filename << std::endl;
            continue;
        }

        // 4. Load data and poses
        std::vector<Correspondence> corrs = LoadCorrespondences(corr_filename);
        
        // Define parameter blocks
        double translation[3];
        double rotation[4]; // (qw, qx, qy, qz)
        
        double gt_translation[3];
        double gt_rotation[4];

        // Load "noisy" guess to initialize the solver
        if (!readPose(noisy_filename, translation, rotation)) continue;

        // Load ground truth for final comparison
        if (!readPose(gt_filename, gt_translation, gt_rotation)) continue;
        
        if (corrs.empty()) {
            std::cerr << "Could not load correspondences or file is empty." << std::endl;
            out_file << "ERROR: Could not load correspondences: " << corr_filename << std::endl;
            continue;
        }

        // 5. Create the ceres::Problem
        ceres::Problem problem;

        // 6. Add Parameter Blocks with MANIFOLD
        // This tells Ceres "rotation" is a 4-param block, but it's really a 3D rotation
        problem.AddParameterBlock(rotation, 4, new ceres::QuaternionManifold());
        // Translation is a standard 3-param block
        problem.AddParameterBlock(translation, 3);


        // 7. Add all correspondences to the problem
        for (const auto& c : corrs) {
            ceres::CostFunction* cost_function = ReprojectionError::Create(c, K);
            problem.AddResidualBlock(cost_function,
                                     nullptr,        // No loss function
                                     translation,    // First parameter block
                                     rotation);      // Second parameter block
        }

        // 8. Configure and Run the Solver
        ceres::Solver::Options options;
        options.linear_solver_type = ceres::DENSE_SCHUR;
        options.minimizer_progress_to_stdout = true; 
        options.max_num_iterations = 200; // Usually converges fast now
        options.function_tolerance = 1e-12;
        options.parameter_tolerance = 1e-10;
        
        ceres::Solver::Summary summary;
        ceres::Solve(options, &problem, &summary);

        // 9. Write results TO THE FILE
        out_file << "--- Results for file: " << corr_filename << " ---\n\n";
        out_file << summary.FullReport() << "\n";
        out_file << std::fixed << std::setprecision(8);

        // --- Convert poses to 4x4 Matrices ---
        Eigen::Matrix4d T_est = PoseToMatrix(translation, rotation);
        Eigen::Matrix4d T_gt = PoseToMatrix(gt_translation, gt_rotation);
        
        // --- Print T_est (Predicted) ---
        out_file << "Estimated Extrinsic [4x4 Matrix]:\n";
        out_file << T_est << "\n\n";
        
        // --- Print T_gt (Ground Truth) ---
        out_file << "Ground Truth Extrinsic [4x4 Matrix]:\n";
        out_file << T_gt << "\n\n";

        // --- Print raw poses ---
        out_file << "Final Pose (tx, ty, tz):\n"
                 << translation[0] << " " << translation[1] << " " << translation[2] << "\n";
        out_file << "Final Pose (qw, qx, qy, qz):\n"
                 << rotation[0] << " " << rotation[1] << " " << rotation[2] << " " << rotation[3] << "\n";
        
        out_file << "\n-------------------------------------\n";
        out_file.close();
        
        std::cout << "--- Results saved to: " << out_filename << " ---\n" << std::endl;
    }
    
    return 0;
}