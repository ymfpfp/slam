from pathlib import Path
import cv2 as cv
import numpy as np

class Viewer:
    timestamps: list[int]
    as_nparray: list[np.ndarray]
    idx: int

    """Handle our data being separated by frames."""
    def __init__(self, path: str):
        as_path = Path(path)

        self.timestamps = []
        self.as_nparray = []

        for frame in sorted(as_path.iterdir()):
            img = cv.imread(frame)
            if img is None:
                continue

            timestamp = frame.stem
            self.timestamps.append(int(timestamp))
            self.as_nparray.append(img)

        self.idx = 0

    def next(self):
        if self.idx >= len(self.as_nparray):
            return None, None

        idx = self.idx
        self.idx += 1
        return self.as_nparray[idx], self.timestamps[idx]

if __name__ == "__main__":
    """Convert frames to video."""
    import argparse
