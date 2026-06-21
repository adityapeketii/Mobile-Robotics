import os
import numpy as np
import open3d as o3d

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
    t = np.random.uniform(-50, 50, size=3)

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_transform(matrix):
    return np.linalg.inv(matrix)

def transform_pcd(pcd, transformation_matrix, downsample = 1):
    
    if downsample < 1:
        indices = np.arange(0, pcd.shape[0], int(1.0 / downsample))
        pcd = pcd[indices]
        
    rotated_points = np.dot(pcd, transformation_matrix[:3, :3].T)
    transformed_points = rotated_points + transformation_matrix[:3, 3]

    return transformed_points

def rmse(A, B):
    return np.sqrt(np.mean(np.sum((B - A) ** 2, axis=1)))


def icp_known_correspondences(A, B):

    #B_transformed = transform_pcd(B, transformation_matrix)

    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    A_centered = A - centroid_A
    B_centered = B - centroid_B

    H = A_centered.T @ B_centered

    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    t = centroid_B - R @ centroid_A

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    A_aligned = transform_pcd(A, T)
    diffs = B - A_aligned
    rmse = np.sqrt(np.mean(np.sum(diffs**2, axis=1)))

    return T, A_aligned, rmse


pcd_path = os.path.join("data", "toothless.ply")
pcd = o3d.io.read_point_cloud(pcd_path)
A = np.asarray(pcd.points)

T_true = getTransform()
B = transform_pcd(A, T_true)

# Recovering transformation using Procustus
T_est, A_aligned, rmse = icp_known_correspondences(A, B)

print("\nICP with Known Correspondences: ")
print("True Transformation:\n", T_true)
print("\nEstimated Transformation:\n", T_est)
print(f"\nAlignment RMSE: {rmse:}")

# Convert numpy arrays back to Open3D point clouds
pcd_A = o3d.geometry.PointCloud()
pcd_A.points = o3d.utility.Vector3dVector(A)
pcd_A.paint_uniform_color([0, 1, 0])  # Green - Original

pcd_B = o3d.geometry.PointCloud()
pcd_B.points = o3d.utility.Vector3dVector(B)
pcd_B.paint_uniform_color([1, 0, 0])  # Red - Target

pcd_A_aligned = o3d.geometry.PointCloud()
pcd_A_aligned.points = o3d.utility.Vector3dVector(A_aligned)
pcd_A_aligned.paint_uniform_color([0, 0, 1])  # Blue - After ICP alignment

A_shifted = A_aligned + np.array([0.5, 0, 0])  # small shift along x to viz
pcd_shifted = o3d.geometry.PointCloud()
pcd_shifted.points = o3d.utility.Vector3dVector(A_shifted)
pcd_shifted.paint_uniform_color([0, 1, 0])

# Viz Before ICP 
print("\nVisualizing before ICP alignment (Green = source, Red = target)")
o3d.visualization.draw_geometries([pcd_A, pcd_B],
                                  window_name="Before ICP",
                                  width=800,
                                  height=600,
                                  point_show_normal=False)

# Viz After ICP
print("\nVisualizing after ICP alignment (Blue = aligned source, Red = target)")
o3d.visualization.draw_geometries([pcd_A_aligned, pcd_B],
                                  window_name="After ICP",
                                  width=800,
                                  height=600,
                                  point_show_normal=False)


o3d.visualization.draw_geometries([pcd_shifted, pcd_B],
                                  window_name="After ICP (Slight Offset)", #just added for better visualization :P (not asked)
                                  width=800, height=600)