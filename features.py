
"""Extract features from a frame.

Unnecessary English imo, a feature is just a pixel that an algorithm thinks is 
distinctive and repeatable. Algorithm is your choice, each feature is marked with a
unique "description".
"""

from __future__ import annotations
import numpy as np
import cv2 as cv

orb = cv.ORB_create() # type: ignore
# ChatGPT says that ratio test is better than cross-checking.
bf = cv.BFMatcher(cv.NORM_HAMMING, crossCheck=False)

class Features:
    # TODO: x stride, y stride
    def __init__(self, frame: np.ndarray):
        self.kp, self.des = orb.detectAndCompute(frame, None)

    def compare(self, other: Features):
        """Compare with other set of features."""
        matches = bf.match(self.des, other.des)
        return matches
