#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_map>
#include <vector>
#include <map>

using namespace std;

// ---------------------------------------------------------------------
// DATA STRUCTURES
// ---------------------------------------------------------------------
struct Observation {
    int cam_id;
    int pt_id;
    double px, py;
};

// ---------------------------------------------------------------------
// REPROJECTION COST
// ---------------------------------------------------------------------
struct ReprojectionError {
    ReprojectionError(double px, double py, double fx, double fy, double cx, double cy)
        : px_(px), py_(py), fx_(fx), fy_(fy), cx_(cx), cy_(cy) {}

    template <typename T>
    bool operator()(const T* const camera, const T* const point, T* residuals) const {
        // camera = [ax, ay, az, tx, ty, tz]
        T p[3];
        ceres::AngleAxisRotatePoint(camera, point, p);

        p[0] += camera[3];
        p[1] += camera[4];
        p[2] += camera[5];

        T xp = p[0] / p[2];
        T yp = p[1] / p[2];

        T u = T(fx_) * xp + T(cx_);
        T v = T(fy_) * yp + T(cy_);

        residuals[0] = u - T(px_);
        residuals[1] = v - T(py_);

        return true;
    }

    double px_, py_;
    double fx_, fy_, cx_, cy_;
};

// ---------------------------------------------------------------------
// HELPER FUNCTIONS
// ---------------------------------------------------------------------
vector<vector<double>> loadMatrix(const string& path) {
    ifstream f(path);
    vector<vector<double>> M(4, vector<double>(4));
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            f >> M[i][j];
    return M;
}

void ensure_output_dir() {
    filesystem::create_directory("../bundle_adjustment");
}

void save_poses(const vector<double*>& cameras) {
    ofstream f("../bundle_adjustment/optimized_poses.txt");

    for (int i = 0; i < cameras.size(); i++) {
        double R[9];
        ceres::AngleAxisToRotationMatrix(cameras[i], R);

        f << "Camera " << i << " (as T matrix)" << "\n";
        f << R[0] << " " << R[1] << " " << R[2] << " " << cameras[i][3] << "\n";
        f << R[3] << " " << R[4] << " " << R[5] << " " << cameras[i][4] << "\n";
        f << R[6] << " " << R[7] << " " << R[8] << " " << cameras[i][5] << "\n";
        f << "0 0 0 1\n\n";
    }

    f.close();
}

void save_points(const vector<int>& pt_ids, const vector<double*>& points) {
    ofstream f("../bundle_adjustment/optimized_points.xyz");

    for (int i = 0; i < pt_ids.size(); i++) {
        double* p = points[i];
        f << p[0] << " " << p[1] << " " << p[2] << "\n";
    }

    f.close();
}

void save_final_correspondences(
    const vector<Observation>& obs,
    const vector<double*>& cameras,
    const map<int, double*>& point_map,
    double fx, double fy, double cx, double cy)
{
    ofstream f("../bundle_adjustment/final_correspondences.txt");

    for (auto& o : obs) {
        double* cam = cameras[o.cam_id];
        double* pt  = point_map.at(o.pt_id);

        double p[3];
        ceres::AngleAxisRotatePoint(cam, pt, p);

        p[0] += cam[3];
        p[1] += cam[4];
        p[2] += cam[5];

        double u = fx * (p[0] / p[2]) + cx;
        double v = fy * (p[1] / p[2]) + cy;

        f << o.cam_id << " " << o.pt_id << " "
          << u << " " << v << "\n";
    }

    f.close();
}

// ---------------------------------------------------------------------
// MAIN
// ---------------------------------------------------------------------
int main() {
    const double fx = 800, fy = 800;
    const double cx = 640, cy = 480;

    int num_cams = 5;

    ensure_output_dir();

    // ----------------------------
    // Load correspondences
    // ----------------------------
    vector<Observation> obs;
    map<int, double*> point_map; // Using map to preserve order

    for (int cam = 0; cam < num_cams; cam++) {
        string file = "../data_noisy/Correspondences/pose_" + to_string(cam) + ".txt";
        ifstream f(file);

        double px, py, X, Y, Z;
        int idx;
        while (f >> px >> py >> X >> Y >> Z >> idx) {
            obs.push_back({cam, idx, px, py});
            
            // Only initialize point once (first time we see it)
            if (point_map.find(idx) == point_map.end()) {
                double* p = new double[3];
                p[0] = X; p[1] = Y; p[2] = Z;
                point_map[idx] = p;
            }
        }
    }

    cout << "Loaded " << obs.size() << " observations\n";
    cout << "Loaded " << point_map.size() << " 3D points\n";

    // ----------------------------
    // Load poses
    // ----------------------------
    vector<double*> cameras(num_cams);

    for (int i = 0; i < num_cams; i++) {
        string file = "../data_noisy/Extrinsics/pose" + to_string(i) + ".txt";
        auto T = loadMatrix(file);

        double R[9], t[3];
        R[0]=T[0][0]; R[1]=T[0][1]; R[2]=T[0][2];
        R[3]=T[1][0]; R[4]=T[1][1]; R[5]=T[1][2];
        R[6]=T[2][0]; R[7]=T[2][1]; R[8]=T[2][2];

        t[0]=T[0][3]; t[1]=T[1][3]; t[2]=T[2][3];

        cameras[i] = new double[6];

        ceres::RotationMatrixToAngleAxis(R, cameras[i]);
        cameras[i][3] = t[0];
        cameras[i][4] = t[1];
        cameras[i][5] = t[2];

        cout << "Camera " << i << " initial translation: " 
             << t[0] << ", " << t[1] << ", " << t[2] << "\n";
    }

    // ----------------------------
    // Build Ceres problem
    // ----------------------------
    ceres::Problem problem;

    // Fix camera 0 to remove gauge freedom
    problem.AddParameterBlock(cameras[0], 6);
    problem.SetParameterBlockConstant(cameras[0]);

    for (auto& o : obs) {
        ceres::CostFunction* cost = new ceres::AutoDiffCostFunction<
            ReprojectionError, 2, 6, 3>(
            new ReprojectionError(o.px, o.py, fx, fy, cx, cy));

        // Use Huber loss to handle noisy points
        ceres::LossFunction* loss = new ceres::HuberLoss(1.0);
        problem.AddResidualBlock(cost, loss, cameras[o.cam_id], point_map[o.pt_id]);
    }

    // ----------------------------
    // Solve
    // ----------------------------
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_SCHUR;
    options.minimizer_progress_to_stdout = true;
    options.max_num_iterations = 500;           // increase iterations
    options.function_tolerance = 1e-10;
    options.gradient_tolerance = 1e-10;
    options.parameter_tolerance = 1e-8;

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    cout << summary.BriefReport() << endl;
    cout << "\nFinal cost: " << summary.final_cost << endl;

    // ----------------------------
    // Save outputs
    // ----------------------------
    save_poses(cameras);
    
    vector<int> pt_ids;
    vector<double*> points;
    for (auto& kv : point_map) {
        pt_ids.push_back(kv.first);
        points.push_back(kv.second);
    }
    save_points(pt_ids, points);
    
    save_final_correspondences(obs, cameras, point_map, fx, fy, cx, cy);

    cout << "\n[BA] Results saved in bundle_adjustment/\n";

    return 0;
}
