from collections import deque
from pathlib import Path
from typing import Optional
import cv2 as cv
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import time

from camera import StereoCamera
from features import Features
from viewer import Viewer
from vo import VisualOdometry

PATH = Path("datasets/gt/").absolute()
FPS = 15
FREQ = 1 / FPS

def refactor():
    # Load camera
    pass

def main():
    cam0_path = PATH / "cam0"
    cam1_path = PATH / "cam1"

    cam0 = cam0_path / "data"
    cam1 = cam1_path / "data"

    # We're going to use this to join together the images
    stereo_camera = StereoCamera(str(cam0_path / "sensor.yaml"), str(cam1_path / "sensor.yaml"))
    W, H = stereo_camera.width, stereo_camera.height

    vo = VisualOdometry()

    FRAMES = 2
    # Purely for purposes of rendering.
    scale = 0.5
    scaled = (int(W * scale), int(H * scale))

    # In the bottom half, we're going to render zoom in/out
    zoom = 0.5

    rr.init("vio", spawn=True)
    rr.send_blueprint(
        rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="camera", name="camera"),
                rrb.Spatial3DView(origin="world", name="world")
            )
        )
    )

    left = Viewer(str(cam0))
    right = Viewer(str(cam1))

    print("Done loading frames for viewer")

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

    while True:
        t = time.monotonic()

        left_array, _ = left.next()
        right_array, _ = right.next()

        left_as_gray = cv.cvtColor(left_array, cv.COLOR_BGR2GRAY)
        right_as_gray = cv.cvtColor(right_array, cv.COLOR_BGR2GRAY)

        left_pts, right_pts, moved_pts = vo.track(
            stereo_camera, 
            left_as_gray, 
            right_as_gray
        )

        lr_frame = cv.remap(left_array, lr_x, lr_y, cv.INTER_LINEAR)
        rr_frame = cv.remap(right_array, rr_x, rr_y, cv.INTER_LINEAR)
    
        stitched = np.concatenate([lr_frame, rr_frame], axis=1)
        rr.log("camera", rr.Image(stitched))
      
        rr.log("camera/left_pts", rr.Points2D(left_pts, radii=5, colors=(0, 255, 0)))
        right_pts[:, 0] += W
        rr.log(
            "camera/right_pts", 
            rr.Points2D(right_pts, radii=5, colors=(0, 255, 0))
        )
        rr.log("camera/moved_pts", rr.Points2D(moved_pts, radii=6, colors=(255, 0, 0)))

        segments = np.stack([left_pts, right_pts], axis=1)
        rr.log("camera/segments", rr.LineStrips2D(segments, radii=1, colors=(0, 255, 0)))

        rr.log("world/pose", rr.LineStrips3D([vo.poses]))

        dt = time.monotonic() - t
        sleep = FREQ - dt
        if sleep > 0:
            time.sleep(sleep)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    main()
