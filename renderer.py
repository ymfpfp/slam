from pathlib import Path
import csv

from viewer import Viewer

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=str, required=True)
    parser.add_argument("--poses", type=str, required=True)

    args = parser.parse_args()
    
    frames = Viewer(args.frames)
    poses = {}

    with open(args.poses, "r") as f:
        reader = csv.reader(f)
        print(dir(reader))

    print(frames)
