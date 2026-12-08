# Third-party notices

This archive bundles third-party reconstruction components so that reviewers can assess and run the submitted pipeline without following an external code repository link. The authorship and copyright notices listed here refer to upstream third-party software and do not identify the authors of the anonymous submission.

## X2-Gaussian

- Location: `x2_gaussian/`
- Related adaptation: `train.py`
- Upstream work: X2-Gaussian: 4D Radiative Gaussian Splatting for Continuous-time Tomographic Reconstruction, ICCV 2025
- Upstream copyright: Copyright (c) 2025 yuyouxixi
- Upstream license: MIT License, reproduced in `x2_gaussian/LICENSE`

The top-level `train.py` contains GaussMVI adaptations of the X2-Gaussian training structure. Upstream terms continue to apply to inherited portions, while the top-level MIT license covers original GaussMVI contributions only.

Files within `x2_gaussian/` that retain Inria or MPII copyright headers remain subject to the Gaussian-Splatting License reproduced in `x2_gaussian/LICENSE.md`. That license limits use to non-commercial research and evaluation and requires its notices to remain intact.

## simple-knn

- Location: `x2_gaussian/submodules/simple-knn/`
- License: `x2_gaussian/submodules/simple-knn/LICENSE.md`

This component retains its original Inria copyright and attribution notices.

## X-ray Gaussian rasterization and voxelization

- Location: `x2_gaussian/submodules/xray-gaussian-rasterization-voxelization/`
- License: `x2_gaussian/submodules/xray-gaussian-rasterization-voxelization/LICENSE.md`

This component retains its original copyright and attribution notices.

## OpenGL Mathematics (GLM)

- Location: `x2_gaussian/submodules/xray-gaussian-rasterization-voxelization/third_party/glm/`
- License: `x2_gaussian/submodules/xray-gaussian-rasterization-voxelization/third_party/glm/copying.txt`

GLM is distributed under the Happy Bunny License or the MIT License, as stated in its included license file.

## License precedence

The top-level GaussMVI `LICENSE` applies only to original GaussMVI contributions. For third-party files and inherited portions, the license and attribution included with the corresponding component control. File-level notices take precedence where they specify additional or different terms.
