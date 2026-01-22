Ground truth (RealSense with `pycuvslam` is pretty decent):

With stereo (rectification):

1. Preprocess frame
2. Track features and their descriptors in each frame with ORB. Match left and right to get one set of matched features and their descriptors
3. Can grab depth since it's a stereo camera, use Point-aNd-Perspective approach compare 2) to 2) of the previous frame
4. Integrate poses over time. Write to file and map with

With inertial odometry, fused with EKP:

## Notes

I don't understand this stuff very well.

Compare visual-inertial odometry performed by `pycuvslam` with custom visual-inertial odometry using OpenCV + filters.

* Features are matched with ORB. It's a black box to me, I know it just highlights features given an image and describes them with a string.
* Matching features is with `match`, find K=2 closest neighbors based on descriptors, filter by distinct points, and then perform RANSAC to derive a fundamental matrix using Eight-Point Algorithm.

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

* Take a look at graph SLAM which is most modern
* Offline video, get it working online which involves dealing with annoying sync and threading etc.
