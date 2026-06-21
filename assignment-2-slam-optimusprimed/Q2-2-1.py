import os
import numpy as np
from lietorch import SE3
import torch
import open3d as o3d
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)

os.environ["XDG_SESSION_TYPE"] = "x11"

class Transformations:
    @staticmethod
    def euler2RM(alpha, beta, gamma):
        Rx = np.array([[1, 0, 0],
                    [0, np.cos(alpha), -np.sin(alpha)],
                    [0, np.sin(alpha), np.cos(alpha)]])
        
        Ry = np.array([[np.cos(beta), 0, np.sin(beta)],
                    [0, 1, 0],
                    [-np.sin(beta), 0, np.cos(beta)]])
        
        Rz = np.array([[np.cos(gamma), -np.sin(gamma), 0],
                    [np.sin(gamma), np.cos(gamma), 0],
                    [0, 0, 1]])
        
        return Rz @ Ry @ Rx

def getTransform():
    angles = np.random.uniform(-np.pi, np.pi, size=3)

    R = Transformations.euler2RM(angles[0], angles[1], angles[2])
    t = np.random.uniform(-5, 5, size=3)

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def transform_pcd(pcd, transformation_matrix, downsample = 1):
    
    if downsample < 1:
        indices = np.arange(0, pcd.shape[0], int(1.0 / downsample))
        pcd = pcd[indices]
        
    rotated_points = np.dot(pcd, transformation_matrix[:3, :3].T)
    transformed_points = rotated_points + transformation_matrix[:3, 3]

    return transformed_points

def rsme(A, B, T):
    B_pred = transform_pcd(A, T)
    return np.sqrt(np.mean(np.sum((B - B_pred) ** 2, axis=1)))

def find_closest_correspondences(src_pts, tgt_pts_kdtree, tgt_pts_array):
    """
    Returns the closest points in target_points_array to source_points.
    Only gradients for source_points flow (target_points_array is fixed).
    """
    src_corr_list, tgt_corr_list = [], []

    source_np = src_pts.detach().numpy()  # numpy for KD-tree search
    for p_i in source_np:
        _, idx, _ = tgt_pts_kdtree.search_knn_vector_3d(p_i, 1)
        j = idx[0]
        src_corr_list.append(p_i)
        tgt_corr_list.append(tgt_pts_array[j])  # pick fixed target points

    # Convert back to tensors
    src_corr = torch.tensor(np.array(src_corr_list), dtype=torch.float64)  # no grad
    tgt_corr = torch.tensor(np.array(tgt_corr_list), dtype=torch.float64)  # no grad
    return src_corr, tgt_corr



def icp_with_lietorch(A, B, num_iters=500, lr=0.01, tolerance=1e-3):
    """
    ICP with known correspondences using LieTorch.
    A ↔ B are known-corresponding points (same indices).
    """
    A_tensor = torch.tensor(A, dtype=torch.float64)
    B_tensor = torch.tensor(B, dtype=torch.float64)

    # Initialize SE3 parameter (6D Lie algebra vector)
    vec = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([vec], lr=lr)

    # Visualization setup
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="ICP with LieTorch", width=800, height=600)
    A_geom = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(A))
    A_geom.paint_uniform_color([0, 1, 0])
    B_geom = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(B))
    B_geom.paint_uniform_color([1, 0, 0])
    vis.add_geometry(A_geom)
    vis.add_geometry(B_geom)

    rmse_errors = []
    prev_rmse = float('inf')

    for i in range(num_iters):
        optimizer.zero_grad()

        # Current transformation estimate
        T_estimated = SE3.exp(vec)
        T_mat = T_estimated.matrix()
        R_estimated = T_mat[:3, :3]
        t_estimated = T_mat[:3, 3]

        # Transform B → A
        B_transformed = (R_estimated @ B_tensor.T).T + t_estimated

        # Known correspondences: A and B indices already aligned
        residuals = A_tensor - B_transformed
        loss = torch.mean(torch.sum(residuals ** 2, dim=1))
        loss.backward()
        optimizer.step()

        rmse = torch.sqrt(loss).item()
        rmse_errors.append(rmse)

        # Update visualization
        if i % 2 == 0:
            B_geom.points = o3d.utility.Vector3dVector(B_transformed.detach().numpy())
            vis.update_geometry(B_geom)
            vis.poll_events()
            vis.update_renderer()

        if abs(prev_rmse - rmse) < tolerance:
            print(f"Converged at iteration {i+1}")
            break

        prev_rmse = rmse

    vis.destroy_window()

    # Final transformation
    T_final = SE3.exp(vec).matrix().detach().numpy()
    points_B_aligned = (T_final[:3, :3] @ B.T).T + T_final[:3, 3]
    final_rmse = np.sqrt(np.mean(np.sum((A - points_B_aligned)**2, axis=1)))

    # RMSE curve
    plt.figure(figsize=(6, 4))
    plt.plot(rmse_errors, label="RMSE")
    plt.xlabel("Iteration")
    plt.ylabel("RMSE")
    plt.title("ICP Loss Curve (Known Correspondences)")
    plt.grid(True)
    plt.legend()
    plt.show()

    return T_final, final_rmse


pcd_path = os.path.join("data", "toothless.ply")
pcd = o3d.io.read_point_cloud(pcd_path)

A = np.asarray(pcd.points)

Q = getTransform()
B = transform_pcd(A, Q)


noise = 0.1
A += rng.normal(0, noise, A.shape)
B += rng.normal(0, noise, B.shape)

estimated_transform, final_rmse = icp_with_lietorch(A, B, num_iters=500, lr=0.02, tolerance=1e-5)


#Print Expected vs Estimated
print("Expected Transformation:\n", np.linalg.inv(Q))
print("Estimated Transformation:\n", estimated_transform)

print("Final RMSE:", final_rmse)









