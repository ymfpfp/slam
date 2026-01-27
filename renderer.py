from pathlib import Path
import csv
import rerun as rr
import rerun.blueprint as rrb
import time

from viewer import Viewer

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=str, required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--poses", type=str, required=True)

    args = parser.parse_args()

    freq = 1 / args.fps
    
    frames = Viewer(args.frames)
    poses = {}
    
    rr.init("render", spawn=True)
    rr.send_blueprint(
        rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="camera", name="camera"),
                rrb.Spatial3DView(origin="world", name="world")
            )
        )
    )

    poses = []
    with open(args.poses) as f:
        reader = csv.reader(f)
        for row in reader:
            timestamp, x, y, z = row
            pose = [float(x[1:]), float(y), float(z[:-1])]
            poses.append((int(timestamp), pose))

    pose_idx = 0
    pose_stream = []

    while True:
        t = time.monotonic()

        frame, timestamp = frames.next()
        while poses[pose_idx][0] < timestamp:
            _, pose = poses[pose_idx]
            pose_stream.append(pose)
            pose_idx += 1

        rr.log("camera", rr.Image(frame))
        rr.log("world/pose", rr.LineStrips3D(pose_stream))

        dt = time.monotonic() - t
        sleep = freq - dt
        if sleep > 0:
            time.sleep(sleep)
