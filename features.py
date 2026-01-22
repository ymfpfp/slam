
"""Extract features from a frame.

Unnecessary English, a feature is just a pixel that an algorithm thinks is 
distinctive and repeatable. Algorithm is your choice, each feature is marked with a
unique "description".
"""

from __future__ import annotations
import numpy as np
import cv2 as cv

orb = cv.ORB_create() # type: ignore
bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)

class Features:
    # TODO: x stride, y stride
    def __init__(self, frame: np.ndarray):
        self.kp, self.des = orb.detectAndCompute(frame, None)

    def match(self, other: Features, ratio: float=0.75, ransac_threshold: float=1.0):
        """Match with other set of features. We use this to match left/right features."""
        knn = bf.knnMatch(self.des, other.des, k=2)

        good = []
        # Filter for good, distintive matches. KNN gives you the two nearest neighbors,
        # check if the distance from the first one is beter than the second one by a ratio.
        for m, n in knn:
            if m.distance < ratio * n.distance:
                good.append(m)

        self_pts = np.array([self.kp[m.queryIdx].pt for m in good])
        other_pts = np.array([other.kp[m.trainIdx].pt for m in good])

        # RANSAC: filter for geometrically inconsistent matches.
        # Eight-Point Algorithm
        if len(self_pts) >= 8:
            F, mask = cv.findFundamentalMat(
                self_pts, other_pts,
                method=cv.FM_RANSAC,
                ransacReprojThreshold=ransac_threshold,
                confidence=0.99
            )
            if mask is None:
                inliers = np.zeros(len(self_pts), dtype=bool)
            else:
                # Have a mask of which points fit into the
                inliers = mask.ravel().astype(bool)
        else:
            inliers = np.zeros(len(self_pts), dtype=bool)

        return self_pts[inliers], other_pts[inliers], inliers
