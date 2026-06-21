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

def best_fit_transform(A, B):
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
    return T

def compute_rmse(A, B):
    diffs = B - A
    rmse = np.sqrt(np.mean(np.sum(diffs**2, axis=1)))
    return rmse

def icp_unknown_correspondences(A, B, max_iter=100, tol=1e-6):
    src, tgt = A.copy(), B.copy()
    pcd_tgt = o3d.geometry.PointCloud()
    pcd_tgt.points = o3d.utility.Vector3dVector(tgt)
    kdtree = o3d.geometry.KDTreeFlann(pcd_tgt)
    T_total = np.eye(4)
    prev_err = np.inf
    rmse_hist = []

    for itr in range(max_iter):
        pairs_src, pairs_tgt = [], []
        for p in src:
            _, idx, _ = kdtree.search_knn_vector_3d(p, 1)
            pairs_src.append(p)
            pairs_tgt.append(tgt[idx[0]])
        A_corr = np.asarray(pairs_src)
        B_corr = np.asarray(pairs_tgt)

        cA, cB = A_corr.mean(0), B_corr.mean(0)
        H = (A_corr - cA).T @ (B_corr - cB)
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[2, :] *= -1
            R = Vt.T @ U.T
        t = cB - R @ cA

        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        src = transform_pcd(src, T)
        T_total = T @ T_total

        err = np.sqrt(np.mean(np.sum((src - B_corr)**2, 1)))
        print("RMSE at iteration", itr, ":", err)
        rmse_hist.append(err)
        if abs(prev_err - err) < tol: break
        prev_err = err

    return T_total, src, rmse_hist


import matplotlib.pyplot as plt
pcd_path = os.path.join("data", "toothless.ply")
pcd = o3d.io.read_point_cloud(pcd_path)
A1 = np.asarray(pcd.points)
P = getTransform()
A = transform_pcd(A1, P)


Q = getTransform()
B = transform_pcd(A1, Q)

T_est, A_aligned, rmse_hist = icp_unknown_correspondences(A, B)

print("True Transform:\n", np.linalg.inv(Q) @ P)
print("Estimated Transform:\n", T_est)
print("Final RMSE:", rmse_hist[-1])

pcd_A = o3d.geometry.PointCloud()
pcd_B = o3d.geometry.PointCloud()
pcd_A_aligned = o3d.geometry.PointCloud()
pcd_A.points = o3d.utility.Vector3dVector(A)
pcd_B.points = o3d.utility.Vector3dVector(B)
pcd_A_aligned.points = o3d.utility.Vector3dVector(A_aligned)
pcd_A.paint_uniform_color([0, 1, 0])      # Green = Source
pcd_B.paint_uniform_color([1, 0, 0])      # Red = Target
pcd_A_aligned.paint_uniform_color([0, 0, 1])  # Blue = Aligned

print("\nBefore ICP (Green=Source, Red=Target)")
o3d.visualization.draw_geometries([pcd_A, pcd_B])

print("\nAfter ICP (Blue=Aligned Source, Red=Target)")
o3d.visualization.draw_geometries([pcd_A_aligned, pcd_B])

plt.plot(rmse_hist, marker='o')
plt.title("ICP RMSE Convergence")
plt.xlabel("Iteration")
plt.ylabel("RMSE")
plt.grid(True)
plt.show()
