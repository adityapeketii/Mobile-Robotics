import os
import numpy as np
from lietorch import SE3
import torch
import open3d as o3d
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from tqdm import tqdm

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
    t = np.random.uniform(-10, 10, size=3)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return torch.tensor(T, dtype=torch.float64)

def getTransforms(N=5):
    Ts = []
    for _ in range(N):
        T = getTransform()
        Ts.append(T)
    return torch.stack(Ts, axis=0).to(torch.float64)

def transform_pcd(pcd, transformation_matrix, downsample=1):
    if downsample < 1:
        indices = np.arange(0, pcd.shape[0], int(1.0 / downsample))
        pcd = pcd[indices]
    rotated_points = np.dot(pcd, transformation_matrix[:3, :3].T)
    transformed_points = rotated_points + transformation_matrix[:3, 3]
    return transformed_points

def rsme(A, B, T):
    B_pred = transform_pcd(A, T)
    return np.sqrt(np.mean(np.sum((B - B_pred) ** 2, axis=1)))

def matrix_to_se3(transformation_matrix):
    rotation_matrices = transformation_matrix[:3, :3]
    translations = transformation_matrix[:3, 3]
    quaternions = Rotation.from_matrix(rotation_matrices).as_quat()
    pose_data = np.concatenate((translations, quaternions), axis=-1)
    pose_tensor = torch.tensor(pose_data, dtype=torch.float32)
    se3_obj = SE3.InitFromVec(pose_tensor)
    return se3_obj

def icp_with_svd(src, tgt):
    src_centroid = torch.mean(src, dim=0)
    tgt_centroid = torch.mean(tgt, dim=0)
    src_centered = src - src_centroid
    tgt_centered = tgt - tgt_centroid
    H = torch.matmul(src_centered.T, tgt_centered)
    U, S, Vt = torch.linalg.svd(H)
    R = torch.matmul(Vt.T, U.T)
    if torch.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = torch.matmul(Vt.T, U.T)
    t = tgt_centroid - torch.matmul(R, src_centroid)
    T = torch.eye(4, dtype=torch.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def transform_point_cloud(point_cloud, SE3_transform, downsample=1.0):
    if downsample < 1.0:
        indices = torch.arange(0, point_cloud.shape[0], int(1.0 / downsample))
        point_cloud = point_cloud[indices]
    transformation_matrix = SE3_transform.matrix()
    rotated_points = torch.matmul(point_cloud, transformation_matrix[:3, :3].T)
    transformed_points = rotated_points + transformation_matrix[:3, 3]
    return transformed_points

def compute_loss(frame0_pcl, frame1_pcl, transform01):
    residual = frame0_pcl - transform_point_cloud(frame1_pcl, transform01)
    loss = torch.norm(residual, dim=1).pow(2).mean()
    return loss

class Viz(object):
    def __init__(self, vis, initial_points, color=[0.0, 0.0, 1.0]):
        self.vis = vis
        self.pcl_geom = o3d.geometry.PointCloud()
        self.pcl_geom.points = o3d.utility.Vector3dVector(initial_points.detach().cpu().numpy())
        self.pcl_geom.paint_uniform_color(color)
        self.vis.add_geometry(self.pcl_geom)
        self.vis.poll_events()
        self.vis.update_renderer()
        
    def update_geom(self, points):
        self.pcl_geom.points = o3d.utility.Vector3dVector(points.detach().cpu().numpy())
        self.vis.update_geometry(self.pcl_geom)
        self.vis.poll_events()
        self.vis.update_renderer()
        
    def remove_pcl(self):
        self.pcl_geom.points = o3d.utility.Vector3dVector(np.empty((0, 3)))
        self.vis.update_geometry(self.pcl_geom)
        self.vis.poll_events()
        self.vis.update_renderer()

    def update_color(self, color):
        self.pcl_geom.paint_uniform_color(color)
        self.vis.update_geometry(self.pcl_geom)
        self.vis.poll_events()
        self.vis.update_renderer()

class Frame(object):
    def __init__(self, id, home_pcl_tensor, downsample):
        self.frame_num = id
        self.home_pcl_tensor = home_pcl_tensor
        self.point_transform = matrix_to_se3(transforms[id].numpy())
        self.pcl = transform_point_cloud(home_pcl_tensor + torch.randn_like(home_pcl_tensor) * 0.1, self.point_transform, downsample)
        # self.pcl_tensor = self.pcl.requires_grad_(True)
        self.pcl_tensor = self.pcl.detach()     
        self.frame_transform = matrix_to_se3(np.eye(4))

class Model(torch.nn.Module):
    def __init__(self, num, home_pcl_tensor):
        super(Model, self).__init__()
        self.num = num
        epsilon_list = []
        for frame_num in range(1, len(frames)):
            se3_log = SE3.log(frames[frame_num].frame_transform).view(-1)
            epsilon_list.append(se3_log)
        self.epsilon = torch.nn.Parameter(torch.cat(epsilon_list, dim=0))
        self.points = torch.nn.Parameter(home_pcl_tensor.clone())

    def forward(self):
        epsilon_reshaped = self.epsilon.view(self.num, 6)
        self.se3transforms = SE3.exp(epsilon_reshaped)
        return self.se3transforms, self.points
    
N = 5
transforms = getTransforms(N)

def icp_slam():
    pcl = o3d.io.read_point_cloud('data/toothless.ply')
    home_pcl_tensor = torch.tensor(np.array(pcl.points), dtype=torch.float32)
    
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.get_render_option().point_size = 1.5
    
    global frames
    frames = []
    vizs = []
    colors = [
        [1.0, 0.0, 0.0],  # red
        [0.0, 0.0, 1.0],  # blue
        [1.0, 1.0, 0.0],  # yellow
        [1.0, 0.0, 1.0],  # magenta
        [1.0, 0.5, 0.0]   # orange
    ]


    for frame_num in range(N):
        frames.append(Frame(frame_num, home_pcl_tensor, 0.2))
        color = colors[frame_num % len(colors)]
        vizs.append(Viz(vis, frames[frame_num].pcl, color=color))

    
    for frame in frames:
        frame.frame_transform = matrix_to_se3(icp_with_svd(frames[0].pcl, frame.pcl).detach().numpy())
        
    model = Model(N-1, frames[0].pcl_tensor)
    optimizer = torch.optim.Adam([
        {'params': model.epsilon, 'lr': 9e-3},
        {'params': model.points, 'lr': 5e-1},
    ])
    errors = []
    
    for iteration in tqdm(range(400)):
        optimizer.zero_grad()
        se3transforms, home_pcl_opti = model.forward()
        frames[0].pcl_tensor = home_pcl_opti
        temp_loss = 0
        for frame_num in range(1, N):
            frames[frame_num].frame_transform = se3transforms[frame_num-1]
            temp_loss += compute_loss(home_pcl_opti, frames[frame_num].pcl_tensor, frames[frame_num].frame_transform)
        loss = temp_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        
        for frame_num in range(N):
            if frame_num == 0:
                vizs[frame_num].update_geom(frames[frame_num].pcl_tensor)
            else:
                vizs[frame_num].update_geom(transform_point_cloud(frames[frame_num].pcl_tensor, frames[frame_num].frame_transform))
        error = loss.item()/(N-1)
        #print(error)
        errors.append(error)
        
        if error < 5e0:
            vizs[0].update_color([0.0, 1.0, 0.0])
            for frame_iteration in range(1, N):
                vizs[frame_iteration].remove_pcl()
            print(f"Converged in {iteration} iterations with {error:.4f} error.")
            break
    
    if error > 5e0:
        #print("Failed to converge")
        print(f"Final error: {error:.4f}")
    
    vis.run()
    vis.destroy_window()
    
    plt.plot(errors)
    plt.xlabel('Iteration')
    plt.ylabel('RSME Error')
    plt.title('RSME Error over Iterations')
    plt.grid()
    plt.show()

icp_slam()

