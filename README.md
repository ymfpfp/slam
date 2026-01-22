Ground truth (RealSense with `pycuvslam` is pretty decent):

With stereo (rectification):

1. Preprocess frame
2. Track features and their descriptors in each frame with ORB
3. Can grab depth since it's a stereo camera, use Point-aNd-Perspective approach to get R
4. Integrate poses over time

With inertial odometry, fused with EKP:
