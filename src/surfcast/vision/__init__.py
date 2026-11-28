"""Computer vision: turn surf-cam footage into wave-height labels.

camera     pinhole camera model + calibration from ground control points
render     synthetic surf-cam with exact ground truth (for testing and CNN training)
timestack  cross-shore pixel transect stacked over time
estimate   classical photogrammetric breaker-height / period estimator
cnn        PyTorch CNN regressor on timestacks
stream     webcam / video / RTSP pipeline with quality gates -> label CSV
"""
