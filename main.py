from re import A
from collections import deque
from pathlib import Path
from typing import Optional
import cv2 as cv
import numpy as np
import pygame

from camera import StereoCamera
from features import Features
from viewer import Viewer

PATH = Path("/Users/jc/Programming/bbos.slam/datasets/gt/")
FPS = 15

pygame.init()
clock = pygame.time.Clock()

def refactor():
    # Load camera
    pass

def to_surface(frame: np.ndarray, scaled: tuple[int, int]):
    surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
    return pygame.transform.scale(surface, scaled)

def main():
    cam0_path = PATH / "cam0"
    cam1_path = PATH / "cam1"

    cam0 = cam0_path / "data"
    cam1 = cam1_path / "data"

    # We're going to use this to join together the images
    stereo_camera = StereoCamera(str(cam0_path / "sensor.yaml"), str(cam1_path / "sensor.yaml"))
    W, H = stereo_camera.width, stereo_camera.height

    FRAMES = 2
    # Purely for purposes of rendering.
    scaled = (int(W / 2), int(H / 2))

    display = pygame.display.set_mode((scaled[0] * FRAMES, scaled[1]))

    left = Viewer(str(cam0))
    right = Viewer(str(cam1))

    print("Done loading frames for viewer")
    
    prev_features: Optional[Features] = None
    # Let's store the last ten trajectories.
    trajectory = deque(maxlen=10)

    # Matrices to create rect
    lr_x, lr_y = cv.initUndistortRectifyMap(
        stereo_camera.left.K, stereo_camera.left.D,
        stereo_camera.left_R, stereo_camera.left_P,
        (W, H), cv.CV_32FC1
    )

    rr_x, rr_y = cv.initUndistortRectifyMap(
        stereo_camera.right.K, stereo_camera.right.D,
        stereo_camera.right_R, stereo_camera.right_P,
        (W, H), cv.CV_32FC1
    )

    done = False
    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True

        left_array = left.next()
        right_array = right.next()

        left_as_gray = cv.cvtColor(left_array, cv.COLOR_BGR2GRAY)
        right_as_gray = cv.cvtColor(right_array, cv.COLOR_BGR2GRAY)

        # Identify features in left and right, and then merge them together.
        left_features = Features(left_as_gray)
        right_features = Features(right_as_gray)
        left_matched, right_matched, _ = left_features.match(right_features)
        left_pts, right_pts = stereo_camera.rectify_points(left_matched, right_matched)

        # --- DRAWING, just for debugging.
        lr_frame = to_surface(cv.remap(left_array, lr_x, lr_y, cv.INTER_LINEAR), scaled)
        rr_frame = to_surface(cv.remap(right_array, rr_x, rr_y, cv.INTER_LINEAR), scaled)

        # Use left frame for display.
        display.blit(lr_frame, (0, 0))
        display.blit(rr_frame, (scaled[0], 0))

        for lp, rp in zip(left_pts, right_pts):
            lx, ly = [int(p / 2) for i, p in enumerate(lp)]
            rx, ry = [int(p / 2) for i, p in enumerate(rp)]
            pygame.draw.circle(display, (0, 255, 0), (lx, ly), 1)
            pygame.draw.circle(display, (0, 255, 0), (rx + scaled[0], ry), 1)
            pygame.draw.aaline(display, (0, 255, 0), (lx, ly), (rx + scaled[0], ry))

        # if prev_features is not None:
        #     prev_features.compare(left_features)
        
        prev_features = left_features
    
        pygame.display.update()
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    main()
