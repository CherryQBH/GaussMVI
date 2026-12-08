#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os
import sys
import random
import numpy as np
import os.path as osp
import torch
import math

sys.path.append("./")
from x2_gaussian.gaussian import GaussianModel
from x2_gaussian.arguments import ModelParams
from x2_gaussian.dataset.dataset_readers import sceneLoadTypeCallbacks
from x2_gaussian.utils.camera_utils import cameraList_from_camInfos
from x2_gaussian.utils.general_utils import t2a


class Scene:
    gaussians: GaussianModel

    def __init__(
        self,
        args: ModelParams,
        shuffle=True,
    ):
        """
        初始化 Scene，支持将单相位相机列表随机分配到 4 个 phase。
        """
        self.model_path = args.model_path
  

        # 加载场景信息
        if isinstance(args.source_path, str) or (isinstance(args.source_path, list) and len(args.source_path) == 1):
            source_path = args.source_path[0] if isinstance(args.source_path, list) else args.source_path
            # 单路径（兼容旧模式）
            if osp.exists(osp.join(source_path, "meta_data.json")):
                scene_info = sceneLoadTypeCallbacks["Blender"](source_path, args.eval)
                self.num_phases = 1
                self.vol_gt = scene_info.vol
            elif source_path.split(".")[-1] in ["pickle", "pkl"]:
                scene_info = sceneLoadTypeCallbacks["NAF"](source_path, args.eval)
                self.num_phases = 1
                self.vol_gt = scene_info.vol
            else:
                assert False, f"Unrecognized single-path scene type: {source_path}"
        elif isinstance(args.source_path, list) and len(args.source_path) == 4:
            # Check if paths are nrrd/nii/nii.gz
            if any(p.endswith((".nrrd", ".nii", ".nii.gz")) for p in args.source_path):
                scene_info = sceneLoadTypeCallbacks["MultiNRRD"](args.source_path, args.eval, args.mask_path, args.ref_path)
            else:
                # 多路径 → 使用 MultiNAF
                scene_info = sceneLoadTypeCallbacks["MultiNAF"](args.source_path, args.eval)
            self.num_phases = 4
            self.vol_gt = scene_info.vol
        else:
            assert False, f"Unsupported source_path format or length: {args.source_path}"

        # 获取原始的单列表相机
        self.all_train_cams = scene_info.train_cameras  # List[CameraInfo]
        self.all_test_cams = scene_info.test_cameras    # List[CameraInfo]

        if shuffle:
            random.shuffle(self.all_train_cams)
            random.shuffle(self.all_test_cams)

        # 划分到 4 个 phase

        self.train_cameras = self._split_into_phases(self.all_train_cams, num_phases=4)
        self.test_cameras = self._split_into_phases(self.all_test_cams, num_phases=4)

        # 转换为实际的 Camera 对象（每 phase 单独转换）
        print("Loading Training Cameras (Randomly Assigned to 4 Phases)")
        self.train_cameras = {
            phase_id: cameraList_from_camInfos(self.train_cameras[phase_id], args)
            for phase_id in range(4)
        }
        print("Loading Test Cameras (Randomly Assigned to 4 Phases)")
        self.test_cameras = {
            phase_id: cameraList_from_camInfos(self.test_cameras[phase_id], args)
            for phase_id in range(4)
        }

        # 其他必要属性（根据你的原始代码保留）
        self.scanner_cfg = scene_info.scanner_cfg
        self.scene_scale = scene_info.scene_scale
        offOrigin = torch.tensor(self.scanner_cfg["offOrigin"])
        sVoxel = torch.tensor(self.scanner_cfg["sVoxel"])
        self.bbox = torch.stack([offOrigin - sVoxel / 2, offOrigin + sVoxel / 2], dim=0)
        self.num_phases = 4

    def _split_into_phases(self, cam_list, num_phases):
        """将相机列表均匀划分为 num_phases 份（最后一份可能略少）"""
        n = len(cam_list)
        if n == 0:
            return [[] for _ in range(num_phases)]
        chunk_size = math.ceil(n / num_phases)
        phases = []
        for i in range(num_phases):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, n)
            phases.append(cam_list[start:end])
        # 补齐（理论上不会触发，但安全起见）
        while len(phases) < num_phases:
            phases.append([])
        return phases

    def getTrainCameras(self, phase_id=None):
        if phase_id is None:
            return self.train_cameras
        if not (0 <= phase_id < self.num_phases):
            raise ValueError(f"phase_id must be in [0, {self.num_phases - 1}]")
        return self.train_cameras[phase_id]

    def getTestCameras(self, phase_id=None):
        if phase_id is None:
            return self.test_cameras
        if not (0 <= phase_id < self.num_phases):
            raise ValueError(f"phase_id must be in [0, {self.num_phases - 1}]")
        return self.test_cameras[phase_id]
    
    def save(self, iteration, queryfunc, stage):
        point_cloud_path = osp.join(
            self.model_path, "point_cloud/iteration_{}".format(iteration)
        )
        print("Saving point cloud to: ", point_cloud_path)
        self.gaussians.save_ply(
            osp.join(point_cloud_path, "point_cloud.pickle")
        )  # Save pickle rather than ply

        self.gaussians.save_deformation(point_cloud_path)

        # if queryfunc is not None:
        #     for t in range(1):
        #         vol_pred = queryfunc(self.gaussians, t, stage)["vol"]
        #         vol_gt = self.vol_gt
        #         np.save(osp.join(point_cloud_path, "vol_gt_T" + str(t) + ".npy"), t2a(vol_gt))
        #         np.save(
        #             osp.join(point_cloud_path, "vol_pred_T" + str(t) + ".npy"),
        #             t2a(vol_pred),
        #         )


def to_cam(pt_world):
    v = np.array([*pt_world, 1.0], dtype=np.float32)
    cam = v @ WV.T
    return cam[:3] / cam[3]

def project_point(world_pt):
    X = torch.tensor([world_pt[0], world_pt[1], world_pt[2], 1.0], dtype=torch.float32, device=cam.world_view_transform.device)
    clip = X @ cam.world_view_transform.T @ cam.projection_matrix.T
    ndc = clip[:3] / torch.clamp(clip[3], min=1e-8)
    px = (ndc[0].item() * 0.5 + 0.5) * W
    py = (ndc[1].item() * 0.5 + 0.5) * H
    return px, py