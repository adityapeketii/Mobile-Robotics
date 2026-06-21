import os
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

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
    diffs = B - A
    rmse = np.sqrt(np.mean(np.sum(diffs**2, axis=1)))
    return rmse


def skew(vector):
    x, y, z = vector.ravel()
    
    return np.array([
        [ 0, -z,  y],
        [ z,  0, -x],
        [-y,  x,  0]
    ])

def exp_map(vector):
    rho = vector[:3].reshape(3, 1)
    phi = vector[3:].reshape(3, 1)

    angle = np.linalg.norm(phi)
    if angle < 1e-6:
        R = np.eye(3)
        V = np.eye(3)
    else:
        axis = phi / angle
        K = skew(axis)
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        V = (np.eye(3) + ((1 - np.cos(angle)) / angle**2) * K +
             ((angle - np.sin(angle)) / angle**3) * (K @ K))

    t = V @ rho

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.ravel()
    return T

def icp_with_lie(A, B, pred_transform):
    B_transformed = transform_pcd(B, pred_transform)

    residuals = (B_transformed - A).reshape(-1, 1)

    jacobian = np.zeros((B.shape[0]*3, 6))

    for j in range(B_transformed.shape[0]):
        jacobian[3 * j: 3 * j + 3, 0:3] = np.eye(3)
        jacobian[3 * j: 3 * j + 3, 3:6] = -skew(B_transformed[j])

    # del_x = -(np.linalg.pinv(jacobian.T @ jacobian) @ jacobian.T @ residuals)
    del_x, *_ = np.linalg.lstsq(jacobian, -residuals, rcond=None)
    return del_x


pcd_path = os.path.join("data", "toothless.ply")
pcd = o3d.io.read_point_cloud(pcd_path)
downsample = 0.5
A1 = np.asarray(pcd.points)

P = getTransform()
A = transform_pcd(A1, P, downsample)

Q = getTransform()
B = transform_pcd(A1, Q, downsample)

A_geom =  o3d.geometry.PointCloud(o3d.utility.Vector3dVector(A))
A_geom.paint_uniform_color([0, 1, 0])  # Green

B_geom =  o3d.geometry.PointCloud(o3d.utility.Vector3dVector(B))
B_geom.paint_uniform_color([1, 0, 0])  # Red

vis = o3d.visualization.Visualizer()
vis.create_window(window_name="ICP with lie groups", width=800, height=600)

vis.add_geometry(A_geom)
vis.add_geometry(B_geom)

vis.poll_events()
vis.update_renderer()

optimal_transform = getTransform()

errors = []

for itr in range(20):
    del_eps = icp_with_lie(A, B, optimal_transform)
    optimal_transform = exp_map(del_eps.ravel()) @ optimal_transform
    B_geom.points = o3d.utility.Vector3dVector(transform_pcd(B, optimal_transform))
    vis.update_geometry(B_geom)
    vis.poll_events()
    vis.update_renderer()

    B_pred = transform_pcd(B, optimal_transform)
    error = rmse(A, B_pred)

    errors.append(error)
    print(f"Iteration {itr+1}, RSME: {error:.6f}")

    if error < 1e-2:
        A_geom.paint_uniform_color([0, 0, 1])  # Blue
        B_geom.paint_uniform_color([0, 0, 1])  # Blue
        vis.update_geometry(A_geom)
        vis.update_geometry(B_geom) 
        vis.poll_events()
        vis.update_renderer()
        print("\nConverged in", itr+1, "iterations with RSME:", error)
        print("Expected Transformation:")
        print(P@inv_transform(Q))
        print("Estimated Transformation:")
        print(optimal_transform)   
        break

if error >= 1e-2:
    print("\nDid not converge. Final RSME:", error)
    print("Expected Transformation:")
    print(P@inv_transform(Q))
    print("Estimated Transformation:")
    print(optimal_transform)

plt.plot(errors, marker='o')
plt.title("ICP with Lie Algebra RSME Convergence")
plt.xlabel("Iteration")
plt.ylabel("RSME")
plt.grid(True)
plt.show()

