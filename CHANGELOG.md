# Changelog

## Version 3.1.0 - Enhancement release - 2026-12-30

- Added supported Python version: 3.14
- Makefile cleanup: release_info.json lines removed
- Updated tables and tensorflow packages
- Added setuptools<82.0.0 to requirements
- Added tensorboard package for Python 3.14

## Version 3.0.0 - Python versions supported update - Breaking change - 2025-02
- ⚠️ Drop python3.6 support
- ⚠️ Base model weights needs redownloading to get weights in keras 3 format.
- Supports Python3.9, 3.10, 3.11, 3.12, 3.13

## Version 2.0.3 - Update regarding partial supersession - 2022-08
- ⚠️ The plugin is now partially superseded by native capabilities

## Version 2.0.2 - Patch release - 2021-08-24
- Fixed problem for NaN labels
- Fixed problem for unexisting files in label dataset
- Added custom error messages

## Version 2.0.1 - Patch release - 2021-08-13
- Fixed problem for integer labels

## Version 2.0.0 - Feature release - 2021-06-01
- Made plugin compatible with:
    - User Isolation Framework implementation
    - Container execution
    - Cloud storage (Amazon s3, GCP, Azure)
- Improved efficiency and speed of retrain algorithm
- Added the following pre-trained models:
    - DenseNet201
    - NasNet Large
    - NasNet Mobile
    - InceptionResnetV2
    - MobileNet
- Fixed minor bugs
- Merged CPU and GPU versions
- Bumped Tensorflow to 2.2.2
- Rethink GPU handling
- Improved error catching and logging
- Improved overall UX
- Fixed Tensorboard webapp bugs
