import numpy as np
import cv2 as cv

from camera import StereoCamera
from features import Features


class VisualOdometry:
    poses: list[np.ndarray]
    # Running pose 
    running_R: np.ndarray
    running_t: np.ndarray

    prev_left_frame: np.ndarray | None
    prev_left_pts: np.ndarray
    prev_landmarks: np.ndarray

    def __init__(self):
        self.poses = []
        self.running_R = np.eye(3, dtype=np.float32)
        self.running_t = np.zeros(3, dtype=np.float32)

        self.prev_left_frame = None

    def track(self, camera: StereoCamera, left_frame: np.ndarray, right_frame: np.ndarray):
        left_features = Features(left_frame)
        right_features = Features(right_frame)

        left_pts, right_pts, _ = left_features.match(right_features)
        
        landmarks = camera.triangulate_points(left_pts, right_pts)

        if self.prev_left_frame is None:
            self.prev_left_frame = left_frame
            self.prev_left_pts = left_pts
            self.prev_landmarks = landmarks
            
            return left_pts, right_pts, None

        """
        Compare to t - 1 and calculate optical flow, or motion of features based on this frame and the previous.

            moved_pts: Where the optical flow algorithm thinks each point moved.

        So this optical flow algorithm doesn't make use of the features in this frame. LK takes two frames, 
        a set of features in the first frame in terms of their undistorted pixel locations, and tries to find
        pixels nearby that indicate that this pixel has moved. I thought this was silly - but apparently
        comparing features frame by frame is worse ("identity instability").
        """
        # calcOpticalFlowPyrLK requires float32 points with shape (N, 1, 2)
        prev_pts = self.prev_left_pts.astype(np.float32).reshape(-1, 1, 2)
        moved_pts, status_mask, _ = cv.calcOpticalFlowPyrLK(
            self.prev_left_frame,
            left_frame,
            prev_pts,
            None
        ) # type: ignore

        # Mask out points where there was an error calculating.
        # Filter prev_landmarks (not current landmarks) since those are the 3D points
        # corresponding to prev_pts that we tracked with optical flow
        status_mask = status_mask.reshape(-1).astype(bool)
        moved_pts = moved_pts[status_mask]
        tracked_landmarks = self.prev_landmarks[status_mask]

        self.calculate(camera, tracked_landmarks, moved_pts)

        self.prev_left_frame = left_frame
        self.prev_left_pts = left_pts
        self.prev_landmarks = landmarks

        return left_pts, right_pts, moved_pts

    def calculate(
        self,
        camera: StereoCamera,
        object_points: np.ndarray,
        image_points: np.ndarray
    ):
        """
        Calculate pose estimate with PnP: what camera motion causes the shift from prev_left_pts to moved_pts?

        RANSAC helps make 
        """
        # rvec and tvec are our rotation and translation vectors
        ok, rvec, tvec, inliers = cv.solvePnPRansac(
            objectPoints=object_points,
            imagePoints=image_points,
            cameraMatrix=camera.left.K,
            distCoeffs=None,
            flags=cv.SOLVEPNP_ITERATIVE
        )

        R, _ = cv.Rodrigues(rvec)
        t = tvec.reshape(3)

        self.running_R = self.running_R @ R
        self.running_t = self.running_t + self.running_R @ t
        self.poses.append(self.running_t.copy())

