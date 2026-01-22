from features import Features
from pathlib import Path
import cv2 as cv
import numpy as np
import pygame

PATH = "/Users/jc/Programming/bbos.slam/datasets/640x480_15hz_20251002_144907/"
FPS = 15

W = 640
H = 480

pygame.init()
display = pygame.display.set_mode((W, H))
clock = pygame.time.Clock()

class Viewer:
    """View frames at frequency or by key."""
    def __init__(self, path: str):
        as_path = Path(path)

        self.frames: list[pygame.Surface] = []
        self.as_nparray: list[np.ndarray] = []

        for frame in sorted(as_path.iterdir()):
            img = cv.imread(frame)
            if img is None:
                continue

            self.as_nparray.append(img)
            
            surface = pygame.surfarray.make_surface(img.swapaxes(0, 1))
            self.frames.append(surface)

        self.idx: int = 0

    def next(self):
        if self.idx >= len(self.frames):
            return self.frames[-1]

        idx = self.idx
        self.idx += 1
        return self.frames[idx], self.as_nparray[idx]

def main():
    cam0 = PATH + "cam0/data"
    cam1 = PATH + "cam1/data"

    left = Viewer(cam0)
    right = Viewer(cam1)

    print("Done loading frames for viewer")

    done = False
    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True

        left_frame, left_array = left.next()
        right_frame, right_array = right.next()

        # Use left frame for display.
        display.blit(left_frame, (0, 0))

        # Identify features in left and right, and then merge them together.
        left_features = Features(left_array)
        right_features = Features(right_array)

        for p in left_features.kp:
            pygame.draw.circle(display, (0, 255, 0), p.pt, 1)
    
        pygame.display.update()
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    main()
