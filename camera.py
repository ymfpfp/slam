import cv2 as cv
import numpy as np
import yaml

class Camera:
    width: int
    height: int

    # Focal length
    fx: float
    fy: float
    # 
    cx: float
    cy: float

    """Describe distortion of camera with k1 k2 (radial), p1 p2 (tangential)."""
    D: np.ndarray

    """Rig -> camera transform. In stereo, left usually is identity, to describe the canonical camera setup."""
    rig_to_camera: np.ndarray

    @property
    def K(self) -> np.ndarray:
        """Return K, camera matrix. If a ray hits this camera, what pixel does it land on?"""
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]], dtype=np.float32)

    def __init__(self, sensor: str):
        with open(sensor) as f:
            data = yaml.safe_load(f)
            
            self.width, self.height = data["resolution"]
            self.fx, self.fy, self.cx, self.cy = data["intrinsics"]
            
            self.D = np.array(data["distortion_coefficients"], dtype=np.float32)

            self.rig_to_camera = np.array(data["T_Cam0"]["data"], dtype=np.float32).reshape(4, 4)

class StereoCamera:
    width: int
    height: int
    
    left: Camera
    right: Camera

    ltr_transform: np.ndarray

    @property
    def R(self) -> np.ndarray:
        """Rotational matrix from left -> right."""
        return self.ltr_transform[:3, :3]

    @property
    def t(self) -> np.ndarray:
        """Translation vector from left -> right."""
        return self.ltr_transform[:3, 3].reshape(3, 1)

    def __init__(self, left_sensor: str, right_sensor: str):
        # If a point is expressed in the robot, where is it in the camera's coordinate frame?
        self.left = Camera(left_sensor)
        self.right = Camera(right_sensor)

        self.width, self.height = self.left.width, self.left.height

        # Left -> right camera transform. If left rig_to_camera is identity, this
        # will equal right rig_to_camera.
        self.ltr_transform = self.right.rig_to_camera @ np.linalg.inv(self.left.rig_to_camera)

        # stereoRectify creates two fake cameras by representing them via matrices.
        # left_R = rotate the left camera into alignment with the right camera
        # right_R = rotate the right camera into alignment with the left camera
        # p1 = K of aligned left camera
        # p2 = K of aligned right camera
        self.left_R, self.right_R, self.left_P, self.right_P, _, _, _ = cv.stereoRectify(
            self.left.K, self.left.D,
            self.right.K, self.right.D,
            (self.width, self.height),
            self.R, self.t,
            alpha=0.0
        )

    def rectify_points(self, l_pts, r_pts):
        """Rectify points = vertically align features."""
        def rectify(old_pts, camera: Camera, R, P):
            # Reshape into (number of points, one set, (x, y))
            pts = np.asarray(old_pts, np.float32).reshape(-1, 1, 2)
            # Take pts -> remove lens distortion with K and D -> 
            # rotate with R -> project with P onto the perfect frame
            pts_rect = cv.undistortPoints(pts, camera.K, camera.D, R=R, P=P)
            # Reshape back to (...(x, y))
            return pts_rect.reshape(-1, 2)
    
        return rectify(l_pts, self.left, self.left_R, self.left_P), \
               rectify(r_pts, self.right, self.right_R, self.right_P)

    def triangulate_points(self, l_pts: np.ndarray, r_pts: np.ndarray):
        """Triangulate points to return (x, y, z) vectors in 3D space along with their matching 2D vector."""
        # Convert from (N, 2) -> (2, N) to get (x, y).
        l_transposed = l_pts.transpose()
        r_transposed = r_pts.transpose()
        # I assume OpenCV uses epipolar geometry to calculate the z value.
        triangulated = cv.triangulatePoints(self.left_P, self.right_P, l_transposed, r_transposed)

        # Convert to (x, y, z) by slicing and dividing by w.
        pts = triangulated[:3] / triangulated[3]

        # Filter by z > 0.
        mask = pts[:, 2] > 0

        # Tranpose to get (N, 3) vs. (3, N)
        return pts.transpose()

