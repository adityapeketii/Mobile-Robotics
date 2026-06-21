// extrinsic_estimation_robust_analysis.cpp
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <iomanip>
#include <random>
#include <cmath>
#include <numeric>

// ----------------------------
// Data structures
// ----------------------------
struct Correspondence {
    Eigen::Vector2d pixel;   // (px, py)
    Eigen::Vector3d point3d; // (X, Y, Z)
};

// Structure to store detailed results
struct OptimizationResult {
    double initial_rmse;
    double final_rmse;
    double final_cost;
    int num_iterations;
    bool converged;
    Eigen::Matrix4d T_estimated;
    Eigen::Matrix4d T_ground_truth;
    double rotation_error_deg;
    double translation_error;
    std::vector<double> cost_history;
    std::vector<double> residuals;
    std::vector<double> effective_weights;
};

// Custom iteration callback to track cost
class CostCallback : public ceres::IterationCallback {
public:
    explicit CostCallback(std::vector<double>* cost_history) 
        : cost_history_(cost_history) {}
    
    ceres::CallbackReturnType operator()(const ceres::IterationSummary& summary) override {
        cost_history_->push_back(summary.cost);
        return ceres::SOLVER_CONTINUE;
    }
    
private:
    std::vector<double>* cost_history_;
};

// ----------------------------
// Main Estimator Class
// ----------------------------
class ExtrinsicEstimator {
public:
    static Eigen::Matrix3d AxisAngleToRotMat(const Eigen::Vector3d& axis_angle) {
        double angle = axis_angle.norm();
        if (angle < 1e-12) return Eigen::Matrix3d::Identity();
        Eigen::Vector3d axis = axis_angle / angle;
        Eigen::AngleAxisd aa(angle, axis);
        return aa.toRotationMatrix();
    }

    static Eigen::Vector3d RotMatToAxisAngle(const Eigen::Matrix3d& R) {
        Eigen::AngleAxisd aa(R);
        double angle = aa.angle();
        if (angle < 1e-12) return Eigen::Vector3d::Zero();
        return aa.axis() * angle;
    }

    static std::vector<Correspondence> LoadCorr(const std::string& path) {
        std::ifstream file(path);
        std::vector<Correspondence> corrs;
        if (!file.is_open()) {
            std::cerr << " Unable to open correspondences file: " << path << std::endl;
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

    static Eigen::Matrix4d LoadGT(const std::string& path) {
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        std::ifstream file(path);
        if (!file.is_open()) {
            std::cerr << "Unable to open ground truth file: " << path << std::endl;
            return T;
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                file >> T(i, j);
        return T;
    }

    static std::vector<Correspondence> InjectOutliers(
        const std::vector<Correspondence>& original_corrs,
        double outlier_fraction,
        std::mt19937& gen)
    {
        if (outlier_fraction <= 1e-6) {
            return original_corrs;
        }

        size_t num_corrs = original_corrs.size();
        if (num_corrs < 2) {
            return original_corrs;
        }

        std::vector<Eigen::Vector3d> all_3d_points;
        all_3d_points.reserve(num_corrs);
        for (const auto& c : original_corrs) {
            all_3d_points.push_back(c.point3d);
        }
        
        std::vector<Correspondence> corrupted_corrs = original_corrs;

        size_t num_outliers = static_cast<size_t>(std::round(num_corrs * outlier_fraction));
        
        std::vector<size_t> indices(num_corrs);
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), gen);

        std::uniform_int_distribution<size_t> point_dist(0, num_corrs - 1);

        for (size_t i = 0; i < num_outliers; ++i) {
            size_t corr_idx_to_corrupt = indices[i];
            size_t new_point_idx = corr_idx_to_corrupt;
            while (new_point_idx == corr_idx_to_corrupt) {
                new_point_idx = point_dist(gen);
            }
            corrupted_corrs[corr_idx_to_corrupt].point3d = all_3d_points[new_point_idx];
        }

        return corrupted_corrs;
    }

    // Ceres cost functor
    struct ReprojectionError {
        ReprojectionError(const Eigen::Vector2d& observed,
                          const Eigen::Vector3d& point,
                          const Eigen::Vector4d& camera_params)
            : observed_(observed), point_(point), cam_params_(camera_params) {}

        template <typename T>
        bool operator()(const T* const axis_angle, const T* const translation, T* residuals) const {
            T p[3] = {T(point_[0]), T(point_[1]), T(point_[2])};
            T p_trans[3];
            ceres::AngleAxisRotatePoint(axis_angle, p, p_trans);
            p_trans[0] += translation[0];
            p_trans[1] += translation[1];
            p_trans[2] += translation[2];

            if (p_trans[2] == T(0)) p_trans[2] += T(1e-6);

            T fx = T(cam_params_[0]);
            T fy = T(cam_params_[1]);
            T cx = T(cam_params_[2]);
            T cy = T(cam_params_[3]);

            T xp = p_trans[0] / p_trans[2];
            T yp = p_trans[1] / p_trans[2];

            residuals[0] = fx * xp + cx - T(observed_[0]);
            residuals[1] = fy * yp + cy - T(observed_[1]);
            return true;
        }

        Eigen::Vector2d observed_;
        Eigen::Vector3d point_;
        Eigen::Vector4d cam_params_;
    };

    static double ComputeReprojectionRMSE(
        const Eigen::Matrix4d& T,
        const std::vector<Correspondence>& corrs,
        const Eigen::Vector4d& cam_params)
    {
        double fx = cam_params[0], fy = cam_params[1], cx = cam_params[2], cy = cam_params[3];
        double err2 = 0.0;
        size_t N = corrs.size();
        if (N == 0) return 0.0;
        Eigen::Matrix3d R = T.block<3,3>(0,0);
        Eigen::Vector3d t = T.block<3,1>(0,3);
        for (const auto& c : corrs) {
            Eigen::Vector3d p_cam = R * c.point3d + t;
            if (p_cam[2] == 0.0) p_cam[2] = 1e-6;
            Eigen::Vector2d proj;
            proj[0] = fx * (p_cam[0] / p_cam[2]) + cx;
            proj[1] = fy * (p_cam[1] / p_cam[2]) + cy;
            Eigen::Vector2d res = proj - c.pixel;
            err2 += res.squaredNorm();
        }
        return std::sqrt(err2 / double(N));
    }

    // Compute rotation error in degrees
    static double ComputeRotationError(const Eigen::Matrix3d& R_est, const Eigen::Matrix3d& R_gt) {
        Eigen::Matrix3d R_error = R_gt.transpose() * R_est;
        Eigen::AngleAxisd aa(R_error);
        return aa.angle() * 180.0 / M_PI;
    }

    // Compute translation error (Euclidean distance)
    static double ComputeTranslationError(const Eigen::Vector3d& t_est, const Eigen::Vector3d& t_gt) {
        return (t_est - t_gt).norm();
    }

    // Extract residuals and compute effective weights
    static void ExtractResidualsAndWeights(
        ceres::Problem& problem,
        const std::vector<Correspondence>& corrs,
        const double* axis_angle,
        const double* translation,
        const Eigen::Vector4d& camera_params,
        ceres::LossFunction* loss_function,
        std::vector<double>& residuals,
        std::vector<double>& effective_weights)
    {
        residuals.clear();
        effective_weights.clear();
        
        for (const auto& c : corrs) {
            ReprojectionError error(c.pixel, c.point3d, camera_params);
            double residual_block[2];
            error(axis_angle, translation, residual_block);
            
            double squared_norm = residual_block[0] * residual_block[0] + 
                                 residual_block[1] * residual_block[1];
            residuals.push_back(std::sqrt(squared_norm));
            
            // Compute effective weight based on loss function
            double weight = 1.0;
            if (loss_function) {
                double rho[3];
                loss_function->Evaluate(squared_norm, rho);
                // rho[1] is the first derivative: rho'(s) / s gives the weight
                if (squared_norm > 1e-10) {
                    weight = rho[1];
                }
            }
            effective_weights.push_back(weight);
        }
    }

public:
    static OptimizationResult SolveExtrinsics(
        const std::vector<Correspondence>& correspondences,
        const std::string& gt_path,
        const Eigen::Vector4d& camera_params,
        const std::string& loss_type="L2",
        bool use_gt_init = false)
    {
        OptimizationResult result;
        std::random_device rd;
        std::mt19937 gen(rd());

        // Compute mean depth
        double mean_z = 0.0;
        for (const auto &c : correspondences) mean_z += c.point3d.z();
        mean_z /= double(correspondences.size());

        Eigen::Matrix4d T_gt = LoadGT(gt_path);
        result.T_ground_truth = T_gt;
        Eigen::Vector3d t_gt = T_gt.block<3,1>(0,3);
        Eigen::Vector3d axis_gt = RotMatToAxisAngle(T_gt.block<3,3>(0,0));

        double axis_angle[3];
        double translation[3];

        if (use_gt_init) {
            std::normal_distribution<double> rot_noise(0.0, 0.02);
            std::normal_distribution<double> trans_noise(0.0, 0.05);
            for (int i = 0; i < 3; ++i) axis_angle[i] = axis_gt[i] + rot_noise(gen);
            for (int i = 0; i < 3; ++i) translation[i] = t_gt[i] + trans_noise(gen);
        } else {
            std::uniform_real_distribution<double> rot_unif(-M_PI, M_PI);
            std::uniform_real_distribution<double> tx_unif(-5.0, 5.0);
            std::uniform_real_distribution<double> ty_unif(-5.0, 5.0);

            for (int i = 0; i < 3; ++i) axis_angle[i] = rot_unif(gen);
            translation[0] = tx_unif(gen);
            translation[1] = ty_unif(gen);

            double target_depth = std::max(mean_z * 1.2, 50.0);
            translation[2] = target_depth - mean_z;
            std::normal_distribution<double> z_jit(0.0, std::max(1.0, 0.05 * std::abs(translation[2])));
            translation[2] += z_jit(gen);
        }

        // Compute initial RMSE
        Eigen::Matrix4d T_init = Eigen::Matrix4d::Identity();
        T_init.block<3,3>(0,0) = AxisAngleToRotMat(Eigen::Vector3d(axis_angle[0], axis_angle[1], axis_angle[2]));
        T_init.block<3,1>(0,3) = Eigen::Map<Eigen::Vector3d>(translation);
        result.initial_rmse = ComputeReprojectionRMSE(T_init, correspondences, camera_params);

        // Set loss function
        ceres::LossFunction* loss_function = nullptr;
        if (loss_type == "Huber") {
            loss_function = new ceres::HuberLoss(1.0);
        } else if (loss_type == "Cauchy") {
            loss_function = new ceres::CauchyLoss(1.0);
        }

        // Build problem
        ceres::Problem problem;
        for (const auto& c : correspondences) {
            ceres::CostFunction* cost_function =
                new ceres::AutoDiffCostFunction<ReprojectionError, 2, 3, 3>(
                    new ReprojectionError(c.pixel, c.point3d, camera_params));
            problem.AddResidualBlock(cost_function, loss_function, axis_angle, translation);
        }

        // Solver options with callback
        ceres::Solver::Options options;
        options.linear_solver_type = ceres::DENSE_SCHUR;
        options.max_num_iterations = 100;
        options.minimizer_progress_to_stdout = false;
        options.num_threads = 4;
        options.function_tolerance = 1e-9;
        options.parameter_tolerance = 1e-8;
        
        // Add callback to track cost history
        CostCallback callback(&result.cost_history);
        options.callbacks.push_back(&callback);
        options.update_state_every_iteration = true;

        ceres::Solver::Summary summary;
        ceres::Solve(options, &problem, &summary);

        // Store results
        result.num_iterations = summary.num_successful_steps + summary.num_unsuccessful_steps;
        result.converged = (summary.termination_type == ceres::CONVERGENCE);
        result.final_cost = summary.final_cost;

        // Form estimated transformation
        Eigen::Vector3d axis_angle_est(axis_angle[0], axis_angle[1], axis_angle[2]);
        result.T_estimated = Eigen::Matrix4d::Identity();
        result.T_estimated.block<3,3>(0,0) = AxisAngleToRotMat(axis_angle_est);
        result.T_estimated.block<3,1>(0,3) = Eigen::Map<Eigen::Vector3d>(translation);

        result.final_rmse = ComputeReprojectionRMSE(result.T_estimated, correspondences, camera_params);

        // Compute pose errors
        result.rotation_error_deg = ComputeRotationError(
            result.T_estimated.block<3,3>(0,0), 
            T_gt.block<3,3>(0,0)
        );
        result.translation_error = ComputeTranslationError(
            result.T_estimated.block<3,1>(0,3), 
            T_gt.block<3,1>(0,3)
        );

        // Extract residuals and effective weights
        ExtractResidualsAndWeights(
            problem, correspondences, axis_angle, translation, 
            camera_params, loss_function, 
            result.residuals, result.effective_weights
        );

        return result;
    }

    // Print detailed results
    static void PrintDetailedResults(
        const OptimizationResult& result,
        const std::string& loss_type,
        double outlier_fraction,
        bool use_gt_init)
    {
        std::cout << "\n" << std::string(70, '=') << "\n";
        std::cout << "Loss Type: " << loss_type 
                  << " | Outliers: " << (outlier_fraction * 100.0) << "%"
                  << " | Init: " << (use_gt_init ? "GT-perturbed" : "Random") << "\n";
        std::cout << std::string(70, '=') << "\n";

        std::cout << std::fixed << std::setprecision(6);
        
        // Reprojection errors
        std::cout << "\nReprojection Errors:\n";
        std::cout << "  Initial RMSE:  " << result.initial_rmse << " px\n";
        std::cout << "  Final RMSE:    " << result.final_rmse << " px\n";
        std::cout << "  Improvement:   " << (result.initial_rmse - result.final_rmse) << " px\n";

        // Convergence behavior
        std::cout << "\nConvergence Behavior:\n";
        std::cout << "  Iterations:    " << result.num_iterations << "\n";
        std::cout << "  Converged:     " << (result.converged ? "Yes" : "No") << "\n";
        std::cout << "  Final Cost:    " << result.final_cost << "\n";

        // Pose errors
        std::cout << "\n Pose Errors (w.r.t. Ground Truth):\n";
        std::cout << "  Rotation Error:    " << result.rotation_error_deg << " degrees\n";
        std::cout << "  Translation Error: " << result.translation_error << " units\n";

        // Effective weights statistics
        if (!result.effective_weights.empty()) {
            double min_weight = *std::min_element(result.effective_weights.begin(), result.effective_weights.end());
            double max_weight = *std::max_element(result.effective_weights.begin(), result.effective_weights.end());
            double mean_weight = std::accumulate(result.effective_weights.begin(), result.effective_weights.end(), 0.0) / result.effective_weights.size();
            
            std::cout << "\n Effective Weights (Per-Residual):\n";
            std::cout << "  Min Weight:  " << min_weight << "\n";
            std::cout << "  Max Weight:  " << max_weight << "\n";
            std::cout << "  Mean Weight: " << mean_weight << "\n";
            std::cout << "  Weights < 0.1 (potential outliers): " 
                      << std::count_if(result.effective_weights.begin(), result.effective_weights.end(), 
                                      [](double w){ return w < 0.1; })
                      << " / " << result.effective_weights.size() << "\n";
        }

        // Cost history (first few and last few iterations)
        if (!result.cost_history.empty()) {
            std::cout << "\nCost History:\n";
            std::cout << "  Iteration    Cost\n";
            int n_show = std::min(5, (int)result.cost_history.size());
            for (int i = 0; i < n_show; ++i) {
                std::cout << "  " << std::setw(9) << i << "    " << result.cost_history[i] << "\n";
            }
            if (result.cost_history.size() > 10) {
                std::cout << "  ...\n";
                for (size_t i = result.cost_history.size() - 3; i < result.cost_history.size(); ++i) {
                    std::cout << "  " << std::setw(9) << i << "    " << result.cost_history[i] << "\n";
                }
            }
        }

        std::cout << std::string(70, '=') << "\n";
    }

    // Save cost history to CSV for plotting
    static void SaveCostHistory(
        const std::vector<double>& cost_history,
        const std::string& filename)
    {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Failed to open " << filename << " for writing.\n";
            return;
        }
        file << "Iteration,Cost\n";
        for (size_t i = 0; i < cost_history.size(); ++i) {
            file << i << "," << std::setprecision(12) << cost_history[i] << "\n";
        }
        file.close();
    }

    // Save per-residual weights to CSV
    static void SaveWeights(
        const std::vector<double>& residuals,
        const std::vector<double>& weights,
        const std::string& filename)
    {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Failed to open " << filename << " for writing.\n";
            return;
        }
        file << "Residual_Index,Residual_Magnitude,Effective_Weight\n";
        for (size_t i = 0; i < residuals.size(); ++i) {
            file << i << "," << std::setprecision(12) << residuals[i] 
                 << "," << weights[i] << "\n";
        }
        file.close();
    }
};

// ----------------------------
// Main
// ----------------------------
int main() {
    // Intrinsics
    double fx = 800.0, fy = 800.0;
    double cx = 320.0, cy = 240.0;
    const Eigen::Vector4d camera_params(fx, fy, cx, cy);

    std::random_device rd;
    std::mt19937 gen(rd());

    const std::vector<double> outlier_fractions = {0.0, 0.1, 0.2, 0.3, 0.4};
    const std::vector<std::string> loss_types = {"L2", "Huber", "Cauchy"};

    int image_idx = 0;

    std::string corr_file = "data/Correspondences/pose_" + std::to_string(image_idx) + ".txt";
    std::string gt_file   = "data/Extrinsics/pose" + std::to_string(image_idx) + ".txt";

    std::cout << "Loading original correspondences from: " << corr_file << "\n";
    auto original_corrs = ExtrinsicEstimator::LoadCorr(corr_file);
    if (original_corrs.empty()) {
        std::cerr << "No correspondences found. Exiting.\n";
        return -1;
    }
    std::cout << "Loaded " << original_corrs.size() << " correspondences.\n";

    // Summary CSV file
    std::ofstream summary_file("results/optimization_summary.csv");
    summary_file << "LossType,OutlierFraction,InitialRMSE,FinalRMSE,Iterations,Converged,"
                 << "FinalCost,RotationError_deg,TranslationError\n";

    for (const auto& loss_type : loss_types) {
        std::cout << "\n\n" << std::string(80, '#') << "\n";
        std::cout << "### Testing Loss Function: " << loss_type << " ###\n";
        std::cout << std::string(80, '#') << "\n";

        for (double fraction : outlier_fractions) {
            std::cout << "\n>>> Injecting " << (fraction * 100.0) << "% outliers...\n";
            
            auto corrupted_corrs = ExtrinsicEstimator::InjectOutliers(original_corrs, fraction, gen);

            // Solve with GT-perturbed initialization
            auto result = ExtrinsicEstimator::SolveExtrinsics(
                corrupted_corrs, gt_file, camera_params, loss_type, true);

            // Print detailed results
            ExtrinsicEstimator::PrintDetailedResults(result, loss_type, fraction, true);

            // Save cost history
            std::string cost_file = "results/cost_history_" + loss_type + "_" + 
                                   std::to_string((int)(fraction * 100)) + "pct.csv";
            ExtrinsicEstimator::SaveCostHistory(result.cost_history, cost_file);

            // Save weights
            std::string weights_file = "results/weights_" + loss_type + "_" + 
                                      std::to_string((int)(fraction * 100)) + "pct.csv";
            ExtrinsicEstimator::SaveWeights(result.residuals, result.effective_weights, weights_file);

            // Write to summary
            summary_file << loss_type << "," << fraction << "," 
                        << result.initial_rmse << "," << result.final_rmse << ","
                        << result.num_iterations << "," << (result.converged ? 1 : 0) << ","
                        << result.final_cost << "," << result.rotation_error_deg << ","
                        << result.translation_error << "\n";
        }
    }

    summary_file.close();
    std::cout << "\n\n Analysis complete! Results saved to 'results/' directory.\n";
    std::cout << "   - optimization_summary.csv: Summary of all experiments\n";
    std::cout << "   - cost_history_*.csv: Cost vs iteration for each experiment\n";
    std::cout << "   - weights_*.csv: Per-residual weights for each experiment\n";

    return 0;
}