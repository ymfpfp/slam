
"""Extract features from a frame.

Unnecessary English imo, a feature is just a pixel that an algorithm thinks is 
distinctive and repeatable. Algorithm is your choice, each feature is marked with a
unique "description".
"""

import numpy as np
import cv2 as cv

orb = cv.ORB_create()

class Features:
    # TODO: x stride, y stride
    def __init__(self, frame: np.ndarray):
        self.kp = orb.detect(frame, None)

    def describe(self):
        pass
