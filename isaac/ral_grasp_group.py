"""Small GraspGroup interface for RAL inference, not the graspnetAPI package.

The shared collector uses only the 17-column grasp representation, official
grasp_nms.nms_grasp, score ordering, slicing, and the baseline collision
detector's geometry fields. Avoid importing the unrelated dataset/evaluation
stack whose PyPI release pins obsolete NumPy. NMS thresholds and collision
detection remain those of the pinned collector.
"""
import numpy as np
from grasp_nms import nms_grasp


class GraspGroup:
    def __init__(self, rows):
        arr = np.asarray(rows)
        if arr.ndim != 2 or arr.shape[1] != 17:
            raise ValueError("Expected (N,17) GraspNet rows")
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite GraspNet rows")
        self.grasp_group_array = np.ascontiguousarray(arr, dtype=np.float64).copy()

    def __len__(self):
        return len(self.grasp_group_array)

    def __getitem__(self, key):
        arr = self.grasp_group_array[key]
        return GraspGroup(arr.reshape(-1,17))

    @property
    def translations(self):
        return self.grasp_group_array[:,13:16]

    @property
    def rotation_matrices(self):
        return self.grasp_group_array[:,4:13].reshape(-1,3,3)

    @property
    def widths(self):
        return self.grasp_group_array[:,1]

    @property
    def heights(self):
        return self.grasp_group_array[:,2]

    @property
    def depths(self):
        return self.grasp_group_array[:,3]

    def nms(self, translation_thresh=.03, rotation_thresh=np.pi/6):
        if not len(self):
            return GraspGroup(self.grasp_group_array)
        return GraspGroup(nms_grasp(self.grasp_group_array, translation_thresh, rotation_thresh))

    def sort_by_score(self, reverse=False):
        order = np.argsort(self.grasp_group_array[:,0])
        if not reverse:
            order = order[::-1]
        self.grasp_group_array = self.grasp_group_array[order]
        return self
