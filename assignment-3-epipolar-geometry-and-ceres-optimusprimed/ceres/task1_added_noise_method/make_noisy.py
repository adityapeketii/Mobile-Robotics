import os

import numpy as np
from scipy.spatial.transform import Rotation


def read_transformation_matrix(filename):
    """read the 4x4 transformation matrix"""
    return np.loadtxt(filename, dtype=np.float64)


def transform_to_xyz_quat(T):
    """convert 4x4 transformation matrix to xyz + quaternion format"""
    # Extract translation
    xyz = T[:3, 3]

    # Extract rotation matrix and convert to quaternion
    R = T[:3, :3]
    quat = Rotation.from_matrix(R).as_quat(scalar_first=False, canonical=True)
    # x, y, z, w
    # canonical=True for consistency

    return xyz, quat


def write_xyz_quat(xyz, quat, filename):
    """write pose as [x, y, z, qw, qx, qy, qz] to file"""
    pose = np.concatenate([xyz, quat])
    np.savetxt(filename, [pose])


def add_noise_to_pose(xyz, quat, position_noise_std=20, rotation_noise_std=0.5):
    """add Gaussian noise to position and rotation while maintaining valid quaternion."""
    noisy_xyz = xyz + np.random.normal(0, position_noise_std, 3)

    # add noise in axis angle representation to ensure valid quaternion
    rot = Rotation.from_quat(quat, scalar_first=False)
    rotvec = rot.as_rotvec()
    noisy_rotvec = rotvec + np.random.normal(0, rotation_noise_std, 3)
    noisy_rot = Rotation.from_rotvec(noisy_rotvec)

    noisy_quat = noisy_rot.as_quat(scalar_first=False, canonical=True)  # x, y, z, w
    noisy_quat = noisy_quat / np.linalg.norm(noisy_quat)

    return noisy_xyz, noisy_quat


def main():
    np.random.seed(42)

    for i in range(5):  # 0 to 4
        input_file = os.path.join("data", "Extrinsics", f"pose{i}.txt")
        output_init_file = os.path.join("data", "init", f"pose_noisy{i}.txt")
        output_gt_file = os.path.join("data", "init", f"pose_gt{i}.txt")

        try:
            T = read_transformation_matrix(input_file)
            # convert quats to (x, y, z, w) for ceres
            xyz, quat = transform_to_xyz_quat(T)
            gt_quat = [quat[3], quat[0], quat[1], quat[2]]

            noisy_xyz, noisy_quat = add_noise_to_pose(xyz, quat)
            noisy_quat = [noisy_quat[3], noisy_quat[0], noisy_quat[1], noisy_quat[2]]

            write_xyz_quat(noisy_xyz, noisy_quat, output_init_file)
            write_xyz_quat(xyz, gt_quat, output_gt_file)

        except Exception as e:
            print(f"Error processing pose {i}: {str(e)}")

    print("\nNOTE: quats are outputed in format [w, x, y, z]")


if __name__ == "__main__":
    main()
