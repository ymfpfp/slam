Ground truth (RealSense with `pycuvslam` is pretty decent):

https://github.com/user-attachments/assets/0f2a9398-2b02-4797-ae00-8ca0ea85e815

With stereo (rectification):

1. Preprocess frame, i.e. grayscale
2. Track features and their descriptors in each frame with ORB. Match left and right to get one set of matched features and their descriptors. Rectify matched features and descriptors so that matching features lie on the same horizontal line, making geometry easier.
3. Triangulate to get points in 3D. 
4. Use triangulated points to perform Point-aNd-Perspective approach to get pose estimate.
5. Integrate poses over time. Write file and visualize

https://github.com/user-attachments/assets/d9596ee9-d54a-4aa8-9dd9-d46dc827ee0d

With inertial odometry, fused with EKP:

## Notes

I don't understand this stuff very well.

Compare visual-inertial odometry performed by `pycuvslam` with custom visual-inertial odometry using OpenCV + filters.

* Features are matched with ORB. It's a black box to me, I know it just highlights features given an image and describes them with a string.
* Matching features is with `match`, find K=2 closest neighbors based on descriptors, filter by distinct points, and then perform RANSAC to derive a fundamental matrix using Eight-Point Algorithm.

RANSAC = RANdom SAmpling Consensus. Take a subset of data points and treat them as inliers, then use the selected inliers to 

Good walkthrough on epipolar geometry that I haven't really read: [https://web.stanford.edu/class/cs231a/course_notes/03-epipolar-geometry.pdf](https://web.stanford.edu/class/cs231a/course_notes/03-epipolar-geometry.pdf?curius=3118). See page 2

* Canonical cameras are cameras where one is origin and the other is based on rotation and translation applied to other camera.
* Essential Matrix is 3x3 matrix that describes the transformations and rotations needed to get from one camera to the other. Take a point in one camera, get epipolar vector on which point lies along in other camera.
* Fundamental Matrix builds on top of Essential Matrix to include the intrinsics of the cameras.

$$p^T F p' = 0$$

$F$ is big matrix. $p'$ is the pixel point in the left camera. Dotting $F$ and $p'$ gives a vector that represents the epipolar line in the right camera. Dotting that with $p^T$ gives 0 because there's no angle difference, i.e. point lies on line.

Inside $F$ is

$$F = K^{-T} [T_x] R K^{-1}_0$$

From the right:

* $K^{-1}_0$: Remove intrinsics by inverse of left camera intrinsics -> normalized camera ray
* $[T_x] R$: Apply rotation and translation to get to other camera -> rotate and translate into other camera -> build epipolar plane by crossing with translation vector -> perpendicular vector to the ray pointing out plus the translation vector = normal describing tilt of epipolar plane
* $K^{-T}$: Remove intrinsics by inverse of right camera intrinsics -> 

Afterwards:

* Triangulate: how does it work?
* Calculate optical flow, or movement of features in scene to determine: how does it work?
* Use PnP to determine the camera motion that explains these movements. Solves and returns $R$ and $t$, which are the variables we might expect.

For inertial odometry:

Other thoughts:

* Take a look at graph SLAM which is modern
* Offline video, get it working online which involves dealing with annoying sync and threading etc. Also ideally this sorta stuff should end up running on the Jetson Nano. Of course OpenCV already is optimized for that
