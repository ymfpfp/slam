from pathlib import Path
import cv2 as cv
import numpy as np
import pygame

class Viewer:
    """Handle our data being separated by frames."""
    def __init__(self, path: str):
        as_path = Path(path)

        self.as_nparray: list[np.ndarray] = []

        for frame in sorted(as_path.iterdir()):
            img = cv.imread(frame)
            if img is None:
                continue

            self.as_nparray.append(img)

        self.idx: int = 0

    def next(self):
        if self.idx >= len(self.as_nparray):
            return self.as_nparray[-1]

        idx = self.idx
        self.idx += 1
        return self.as_nparray[idx]


class PoseViewer:
    """Render pose."""
    def __init__(self):
        pass


if __name__ == "__main__":
    """Convert frames to video."""
    import argparse
