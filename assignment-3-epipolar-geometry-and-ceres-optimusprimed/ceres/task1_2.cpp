// Solver Libraries
#include <ceres/ceres.h>
#include <ceres/rotation.h>

// File io libraries
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <filesystem>
#include <cmath>      // For std::sqrt
#include <random>     // For outlier injection

// Eigen libraries
#include <Eigen/Core>
#include <Eigen/Dense>

struct Correspondence{
    Eigen::Vector2d pixel; //(px,py)
    Eigen::Vector3d point3d; //(x,y,z)
};


struct ReprojectionError{
    const  Correspondence correspondence;
    Eigen::Matrix3d K;
    ReprojectionError(const Correspondence correspondence,
        const Eigen::Matrix3d &K) :correspondence(correspondence) ,K(K) {}
    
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
    // Factory method (2 residuals, 3 translation params, 4 rotation params)
    static ceres::CostFunction *Create(const Correspondence &corres, const Eigen::Matrix3d &K) {
        return (new ceres::AutoDiffCostFunction<ReprojectionError, 2, 3, 4>(
            new ReprojectionError(corres, K)
        ));
    }

};

// Loads 2D-3D correspondences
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

// Custom iteration callback to track cost vs. iteration
// This answers the "Cost vs. Iteration curve" part of the question
class CostCallback : public ceres::IterationCallback {
public:
    explicit CostCallback(std::vector<double>* cost_history) 
        : cost_history_(cost_history) {}
    
    virtual ceres::CallbackReturnType operator()(const ceres::IterationSummary& summary) {
        cost_history_->push_back(summary.cost);
        return ceres::SOLVER_CONTINUE;
    }
    
private:
    std::vector<double>* cost_history_;
};
// Reads a pose file (tx, ty, tz, qw, qx, qy, qz)
bool readPose(const std::string& filename, double translation[3], double rotation[4]) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening pose file: " << filename << std::endl;
        return false;
    }
    file >> translation[0] >> translation[1] >> translation[2]
         >> rotation[0] >> rotation[1] >> rotation[2] >> rotation[3];
    
    // Normalize the quaternion
    double norm = std::sqrt(rotation[0] * rotation[0] +
                            rotation[1] * rotation[1] +
                            rotation[2] * rotation[2] +
                            rotation[3] * rotation[3]);
    if (norm < 1e-12) norm = 1.0;
    for (int i = 0; i < 4; ++i) rotation[i] /= norm;

    return true;
}

// Converts a (translation, rotation) to a 4x4 T matrix
Eigen::Matrix4d PoseToMatrix(const double translation[3], const double rotation[4]) {
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    
    double R_matrix[9]; // 3x3 row-major
    ceres::QuaternionToRotation(rotation, R_matrix);
    
    T.block<3,3>(0,0) = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(R_matrix);
    T.block<3,1>(0,3) = Eigen::Map<const Eigen::Vector3d>(translation);
    
    return T;
}

void InjectOutliers(std::vector<Correspondence>&corrs,double outlier_percent,int seed){
    if (outlier_percent <= 0.0 || corrs.empty()) {
        return;
    }
    int num_corrs = corrs.size();
    int num_to_corrupt = static_cast<int>(num_corrs * (outlier_percent / 100.0));
    std::mt19937 gen(seed); 
    std::uniform_int_distribution<> distr(0, num_corrs - 1);
    std::cout << "Injecting " << num_to_corrupt << " outliers (" << outlier_percent << "%)" << std::endl;
    for (size_t i = 0; i < num_to_corrupt; ++i) {
        size_t idx_to_corrupt = distr(gen);
        size_t idx_to_steal_from = distr(gen);

        while (idx_to_corrupt == idx_to_steal_from) {
            idx_to_steal_from = distr(gen);
        }
        corrs[idx_to_corrupt].point3d = corrs[idx_to_steal_from].point3d;
    }


}

// Calculates final pose error.
// This answers the "Final camera pose error w.r.t. ground truth" part.
void CalculatePoseError(const Eigen::Matrix4d& T_est, const Eigen::Matrix4d& T_gt, 
                        double& trans_err, double& rot_err) {
    Eigen::Matrix4d T_err = T_gt.inverse() * T_est;
    trans_err = T_err.block<3,1>(0,3).norm();
    Eigen::AngleAxisd aa(T_err.block<3,3>(0,0));
    rot_err = std::abs(aa.angle()) * (180.0 / M_PI); // Convert to degrees
}

// Calculates final RMSE, which is a fair (L2) comparison.
// This answers the "Final reprojection error" part.
double ComputeReprojectionRMSE(
    const Eigen::Matrix4d& T,
    const std::vector<Correspondence>& corrs,
    const Eigen::Matrix3d& K)
{
    double total_squared_error = 0.0;
    Eigen::Matrix3d R = T.block<3,3>(0,0);
    Eigen::Vector3d t = T.block<3,1>(0,3);

    for (const auto& c : corrs) {
        Eigen::Vector3d p_cam = R * c.point3d + t;
        
        double Z_cam = p_cam[2];
        if (Z_cam < 1e-6) Z_cam = 1e-6;

        double predicted_x = K(0,0) * (p_cam[0] / Z_cam) + K(0,2);
        double predicted_y = K(1,1) * (p_cam[1] / Z_cam) + K(1,2);

        double dx = predicted_x - c.pixel[0];
        double dy = predicted_y - c.pixel[1];
        
        total_squared_error += (dx*dx + dy*dy);
    }
    return std::sqrt(total_squared_error / corrs.size());
}

// This function gets the final weights for each residual.
// This answers the "Per-residual effective weights" part.
void ExtractResidualsAndWeights(
    const double translation[3], const double rotation[4],
    const std::vector<Correspondence>& corrs,
    const Eigen::Matrix3d& K,
    ceres::LossFunction* loss_function,
    std::vector<double>& residuals,
    std::vector<double>& weights) 
{
    residuals.clear();
    weights.clear();

    for (const auto& c : corrs) {
        ReprojectionError error(c, K);
        double res_block[2];
        // Manually run the operator() to get the final residual
        error(translation, rotation, res_block);
        
        double squared_norm = res_block[0] * res_block[0] + res_block[1] * res_block[1];
        residuals.push_back(std::sqrt(squared_norm));
        
        double weight = 1.0;
        if (loss_function) {
            double rho[3];
            loss_function->Evaluate(squared_norm, rho);
            // rho[1] is the first derivative, rho'(s)
            // The "effective weight" is rho'(s)
            weight = rho[1];
        }
        weights.push_back(weight);
    }
}



int main(){
    const int pose_id = 0; // We'll just do this for pose 0
    const std::vector<double> percentages = {0, 10, 20, 30, 40};
    const std::vector<std::string> loss_names = {"l2", "huber", "cauchy"};

    Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
    K(0, 0) = 800.0; // fx
    K(1, 1) = 800.0; // fy
    K(0, 2) = 320.0; // cx
    K(1, 2) = 240.0; // cy
    std::string corr_filename = "../data/Correspondences/pose_" + std::to_string(pose_id) + ".txt";
    std::string noisy_filename = "../data/init/pose_noisy" + std::to_string(pose_id) + ".txt";
    std::string gt_filename = "../data/init/pose_gt" + std::to_string(pose_id) + ".txt";

    std::string output_dir = "../results_task_1_2_robustness";
    try {
        std::filesystem::create_directory(output_dir);
    } catch (const std::exception& e) {
        std::cerr << "Error creating directory: " << e.what() << std::endl;
        return 1;
    }

    // --- 3. Load Clean Data (once) ---
    std::vector<Correspondence> clean_corrs = LoadCorrespondences(corr_filename);
    if (clean_corrs.empty()) {
        std::cerr << "Failed to load clean correspondences!" << std::endl;
        return 1;
    }

    double gt_translation[3], gt_rotation[4];
    if (!readPose(gt_filename, gt_translation, gt_rotation)) {
        return 1;
    }
    Eigen::Matrix4d T_gt = PoseToMatrix(gt_translation, gt_rotation);

    // --- 4. Create Summary CSV File ---
    std::ofstream summary_file(output_dir + "/summary_results.csv");
    summary_file << "Loss,Percent,TransErr,RotErr,FinalRMSE,Iterations,Converged,L2Fail\n";

    
    // --- 5. Run the Experiment Loops ---
    for (const std::string& loss_name : loss_names) {
        
        bool l2_failed = false; // To track the failure point

        for (double percent : percentages) {
            
            std::cout << "\n--- RUNNING: Pose " << pose_id << ", Outliers " << percent << "%, Loss " << loss_name << " ---" << std::endl;

            // --- 5a. Prepare Data for this Run ---
            std::vector<Correspondence> corrupted_corrs = clean_corrs;
            int seed = static_cast<int>(percent); // Use same seed for L2/Huber/Cauchy
            InjectOutliers(corrupted_corrs, percent, seed);

            double translation[3], rotation[4];
            if (!readPose(noisy_filename, translation, rotation)) continue;
            
            ceres::LossFunction* loss_function = nullptr;
            if (loss_name == "huber") {
                loss_function = new ceres::HuberLoss(1.0); // 1.0 pixel scale
            } else if (loss_name == "cauchy") {
                loss_function = new ceres::CauchyLoss(1.0); // 1.0 pixel scale
            }

            // --- 5b. Build and Solve the Problem ---
            ceres::Problem problem;
            problem.AddParameterBlock(rotation, 4, new ceres::QuaternionManifold());
            problem.AddParameterBlock(translation, 3);

            for (const auto& c : corrupted_corrs) {
                ceres::CostFunction* cost_function = ReprojectionError::Create(c, K);
                problem.AddResidualBlock(cost_function, loss_function, translation, rotation);
            }

            std::vector<double> cost_history;
            CostCallback callback(&cost_history);
            
            ceres::Solver::Options options;
            options.linear_solver_type = ceres::DENSE_SCHUR;
            options.minimizer_progress_to_stdout = true;
            options.max_num_iterations = 200;
            options.callbacks.push_back(&callback); // Add the callback
            options.update_state_every_iteration = true; // Tell solver to update callback
            
            ceres::Solver::Summary summary;
            ceres::Solve(options, &problem, &summary);

            // --- 5c. Calculate Errors and Save Results ---
            std::string file_prefix = output_dir + "/pose_" + std::to_string(pose_id) +
                                      "_outlier_" + std::to_string(static_cast<int>(percent)) +
                                      "_loss_" + loss_name;

            std::ofstream out_file(file_prefix + "_report.txt");
            out_file << "--- Results for: Pose " << pose_id << ", Outlier " << percent << "%, Loss " << loss_name << " ---\n\n";
            out_file << summary.FullReport() << "\n";
            
            Eigen::Matrix4d T_est = PoseToMatrix(translation, rotation);
            
            double trans_err, rot_err;
            CalculatePoseError(T_est, T_gt, trans_err, rot_err);
            
            double final_rmse = ComputeReprojectionRMSE(T_est, corrupted_corrs, K);

            // --- Save all requested metrics ---
            out_file << std::fixed << std::setprecision(8);
            out_file << "--- METRICS FOR QUESTION 1.2 ---\n";
            out_file << "Final reprojection error (RMSE): " << final_rmse << " px\n";
            out_file << "Final camera pose error (Translation): " << trans_err << " m\n";
            out_file << "Final camera pose error (Rotation): " << rot_err << " deg\n";
            out_file << "Convergence behavior (Iterations): " << summary.num_successful_steps << "\n";
            out_file << "Convergence behavior (Converged): " << (summary.termination_type == ceres::CONVERGENCE ? "Yes" : "No") << "\n\n";
            
            // L2 Failure Point check
            if (loss_name == "l2" && (trans_err > 1.0 || rot_err > 5.0)) { // Define "failure"
                l2_failed = true;
            }
            out_file << "L2 Loss Failure Point Reached: " << (l2_failed ? "Yes" : "No") << "\n\n";
            
            // --- Save Cost History ---
            std::ofstream cost_file(file_prefix + "_cost_curve.csv");
            cost_file << "Iteration,Cost\n";
            for(size_t i = 0; i < cost_history.size(); ++i) {
                cost_file << i << "," << std::setprecision(12) << cost_history[i] << "\n";
            }
            cost_file.close();
            out_file << "Cost vs. Iteration curve saved to: " << file_prefix << "_cost_curve.csv\n";

            // --- Save Weights ---
            std::vector<double> residuals, weights;
            ExtractResidualsAndWeights(translation, rotation, corrupted_corrs, K, loss_function, residuals, weights);
            
            std::ofstream weight_file(file_prefix + "_weights.csv");
            weight_file << "Residual_ID,Residual_Magnitude,Effective_Weight\n";
            for(size_t i = 0; i < residuals.size(); ++i) {
                weight_file << i << "," << residuals[i] << "," << weights[i] << "\n";
            }
            weight_file.close();
            out_file << "Per-residual effective weights saved to: " << file_prefix << "_weights.csv\n\n";

            out_file.close();

            // --- Save to Summary CSV ---
            summary_file << loss_name << "," << percent << ","
                         << trans_err << "," << rot_err << ","
                         << final_rmse << "," << summary.num_successful_steps << ","
                         << (summary.termination_type == ceres::CONVERGENCE ? "Yes" : "No") << ","
                         << (l2_failed ? "Yes" : "No") << "\n";

            std::cout << "--- Done. Report saved. ---" << std::endl;
            std::cout << "--- FINAL ERROR: Translation = " << trans_err << " m, Rotation = " << rot_err << " deg ---" << std::endl;

        } // end percentages loop
    } // end loss_names loop

    summary_file.close();
    std::cout << "\n--- Robustness Experiment Finished! ---" << std::endl;
    std::cout << "Main summary file saved to: " << output_dir + "/summary_results.csv" << std::endl;
    return 0;

}