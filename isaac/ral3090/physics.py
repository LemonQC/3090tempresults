"""SR5 PhysX validation without GOMP references, reward or terminations."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from srnew.io import atomic_json
from srnew.planner import BASE, ObservablePlanner
from srnew.sim import NonprehensileBudgetExpired, SR5Simulator


CAMERA_SIZE = (640, 480)


def camera_sizes(settings):
    return {f"{camera}_size": tuple(settings.get(f"{camera}_resolution", CAMERA_SIZE))
            for camera in ("wrist", "external")}


class PhysicalSR5(SR5Simulator):
    video_stride = 2
    video_frames = None

    def __init__(self, assets, out, seed=71, *, physics="cpu", wrist_size=CAMERA_SIZE, external_size=CAMERA_SIZE):
        from camera_synchronization import synchronize_cpu_cameras
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab.managers import EventTermCfg
        from kinematics import HOME
        from lib.tasks.gomp_rl_env import GOMPRLEnv
        from lib.tasks.sr5.sr5_gomp_env_cfg import SR5GOMPEnvCfg
        from render_publication import publish_only_before_render
        from visible_cloud import VisibleCloud

        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.n = len(assets)
        self.physics = physics
        if not self.n:
            raise ValueError("Supply at least one physical asset")
        self.time_s = 0.
        self.trace = []
        self.contact_events = []
        self.active_contacts = {}
        self.unsafe = np.zeros(self.n, bool)
        self.safety_logged = set()
        self.contact_logged = set()
        self.deadline = None
        self.control_calls = 0
        self.control_wall_s = 0.
        self.snapshot_restores = 0

        meta = self.out / "object_batch.json"
        atomic_json(meta, assets)
        cfg = SR5GOMPEnvCfg(object_file=str(meta), random_mass=False, random_scale=False,
                            camera_width=wrist_size[0],camera_height=wrist_size[1],
                            use_tiled_camera=True, external_camera_width=external_size[0],
                            external_camera_height=external_size[1])
        cfg.scene.num_envs = self.n
        cfg.scene.robot.init_state.joint_pos['ral_.*_jaw'] = .04
        cfg.sim.device = physics
        if physics=="cuda:0":
            from .gpu_audit import configure_gpu_anchors

            cfg.events.sr5_anchors.func = configure_gpu_anchors
            cfg.sim.use_fabric = True
            # The pinned GPU Fabric bridge can leave an articulated child
            # camera at its USD bind pose. Publish the calibrated wrist
            # optical frame explicitly on a camera prim outside the articulation.
            cfg.scene.wrist_camera.prim_path="{ENV_REGEX_NS}/WristCamera"
        cfg.seed = seed
        cfg.scene.wrist_camera.update_period = 0.
        cfg.scene.external_camera.update_period = 0.
        cfg.lazy_sensor_update = True
        cfg.events.sr5_contact_reports = EventTermCfg(func=self._enable_reports, mode='prestartup')

        cfg.auto_target = False
        cfg.events.reset_object_target_state = None
        cfg.scene.external_camera.data_types = ["rgb", "distance_to_image_plane"]
        cfg.mirror_grasps = False
        cfg.rewards = {}
        cfg.observations = {"robot_state": cfg.observations.robot_state}
        cfg.terminations = {}
        cfg.curriculum = {}
        cfg.random_object_friction = False
        cfg.random_table_friction = False

        class PhysicalScene(GOMPRLEnv):
            def __init__(inner):
                inner._load_task_buffer(cfg)
                # Reuse the IsaacLab and asset-loading interfaces, skipping
                # GOMP initialization of all grasp references and rewards.
                ManagerBasedRLEnv.__init__(inner, cfg, render_mode=None)
                inner._load_data(cfg)

        self.env = PhysicalScene()
        self.robot = self.env.scene['robot']
        self.obj = self.env.scene['object']
        if physics=="cpu":
            self.sync = synchronize_cpu_cameras(self.env)
            self.publication = publish_only_before_render(self.env)
        self.joint_ids = [self.robot.joint_names.index(f'joint{i}') for i in range(1,7)]
        self.jaw_ids = [self.robot.joint_names.index(k) for k in ('ral_left_jaw','ral_right_jaw')]
        self.planner = ObservablePlanner()
        self.cloud = VisibleCloud(device='cpu', pixel_center_offset=.5,
                                  num_points=2048 if wrist_size[0]>=256 else 512)
        self.fk = self.cloud.fk
        self.home = np.asarray(HOME, dtype=np.float32)
        self.down = self.planner.down

        # Original contact filter recognizes fixed and directly connected links.
        parents = {}
        def find(link):
            parents.setdefault(link, link)
            if parents[link] != link:
                parents[link] = find(parents[link])
            return parents[link]

        joints = self.planner.kin.joints
        for joint in joints:
            find(joint['parent'])
            find(joint['child'])
            if joint['kind'] == 'fixed':
                parents[find(joint['child'])] = find(joint['parent'])
        self.fixed_clusters = {link: find(link) for link in parents}
        self.adjacent_clusters = {
            frozenset((find(j['parent']), find(j['child']))) for j in joints
        }

        if physics=="cuda:0":
            from .gpu_contacts import CudaContacts

            self.contact_handle = None
            self.gpu_contacts = CudaContacts(self)
        else:
            self._subscribe()
        self.env.reset()
        self.settle(.8)
        self.trace.clear()
        self.contact_events.clear()
        self.unsafe[:] = False
        pos, quat = self.env.action_manager.get_term('arm_action')._compute_frame_pose()
        actual = self.tcp()
        p = float(np.linalg.norm(pos.cpu().numpy() - actual[:,:3,3], axis=-1).max())
        rot = Rotation.from_quat(quat.cpu().numpy()[:,[1,2,3,0]]).as_matrix()
        theta = float(Rotation.from_matrix(rot @ actual[:,:3,:3].transpose(0,2,1)).magnitude().max())
        if p >= .002 or theta >= .01:
            raise RuntimeError(f"SR5 native and URDF TCP disagree: {p} m, {theta} rad")
        self.fk_readback = {'max_position_error_m':p, 'max_rotation_error_rad':theta}
        self.home_snapshot=self.snapshot()
        atomic_json(self.out/"CAMERAS.json",{"wrist_resolution":wrist_size,"external_resolution":external_size,
                    "external_depth_is_simulation_only":True,"video_fps":self.video_fps,
                    "visual_material_source":"asset"})

    @property
    def video_fps(self):
        return 1./(self.env.step_dt*self.video_stride)

    def _capture_video(self):
        if self.video_with_wrist and self.physics=="cuda:0":
            self._publish_wrist_pose()
        self.env.sim.render()
        slots=list(self.video_frames)
        cameras=("external_camera","wrist_camera") if self.video_with_wrist else ("external_camera",)
        views=[]
        for name in cameras:
            sensor=self.env.scene[name]
            sensor.update(0.,force_recompute=True)
            views.append(sensor.data.output["rgb"][slots,:,:,:3].cpu().numpy())
        if self.video_with_wrist and self.physics=="cuda:0":
            self._check_wrist_pose({})
        images=np.concatenate(views,axis=2) if self.video_with_wrist else views[0]
        for frames,image in zip(self.video_frames.values(),images,strict=True):
            frames.append(image.copy())
        self.last_video_tick=len(self.trace)

    def start_video(self, slots, *, include_wrist=False):
        self.video_with_wrist=include_wrist
        self.video_frames={int(slot):[] for slot in slots}
        if self.video_frames:
            self._capture_video()

    def finish_video(self):
        frames=self.video_frames or {}
        if frames and self.last_video_tick!=len(self.trace):
            self._capture_video()
        self.video_frames=None
        return frames

    def wrist_optical_frame(self):
        frame=self.fk(torch.from_numpy(self.q()),torch.from_numpy(self.jaws()))["ral_optical"].numpy()
        return frame[:,:3,3]-BASE,frame[:,:3,:3]

    def observe(self):
        if self.physics=="cuda:0":
            self._publish_wrist_pose()
        observed=super().observe()
        external=self.env.scene["external_camera"]
        observed["external_depth_m"]=external.data.output["distance_to_image_plane"][...,0].cpu().numpy().copy()
        observed["external_intrinsics"]=external.data.intrinsic_matrices.cpu().numpy()
        observed["external_camera_position_scene_m"]=(external.data.pos_w-self.env.scene.env_origins).cpu().numpy()
        observed["external_camera_rotation_optical_to_scene"]=Rotation.from_quat(
            external.data.quat_w_ros.cpu().numpy(),scalar_first=True).as_matrix()
        if self.physics=="cuda:0":
            self._check_wrist_pose(observed)
        return observed

    def _publish_wrist_pose(self):
        from isaaclab.utils.math import convert_camera_frame_orientation_convention

        wrist=self.env.scene["wrist_camera"]
        position,rotation=self.wrist_optical_frame()
        world=torch.as_tensor(position+BASE,dtype=torch.float32,device=self.env.device)+self.env.scene.env_origins
        ros_q=torch.as_tensor(Rotation.from_matrix(rotation).as_quat(scalar_first=True),
                              dtype=torch.float32,device=self.env.device)
        gl_q=convert_camera_frame_orientation_convention(ros_q,origin="ros",target="opengl")
        wrist._view.set_world_poses(world,gl_q,usd=True)
        wrist._view.set_world_poses(world,gl_q,usd=False)

    def _check_wrist_pose(self, observed):
        wrist=self.env.scene["wrist_camera"]
        position,rotation=self.wrist_optical_frame()
        measured=wrist.data.pos_w.cpu().numpy()-self.env.scene.env_origins.cpu().numpy()-BASE
        q=wrist.data.quat_w_ros.cpu().numpy()
        retrieved=Rotation.from_quat(q,scalar_first=True).as_matrix()
        xyz_error=np.linalg.norm(measured-position,axis=1)
        angle_error=Rotation.from_matrix(retrieved@np.swapaxes(rotation,1,2)).magnitude()
        if xyz_error.max()>.002 or angle_error.max()>.01:
            raise RuntimeError(f"Wrist RGB-D render frame mismatch: {xyz_error.max():.5f} m, {angle_error.max():.5f} rad")
        observed["wrist_mount_xyz_error_m"]=xyz_error
        observed["wrist_mount_rotation_error_rad"]=angle_error

    def control(self,*args,**kwargs):
        row=(self.control_cuda(*args,**kwargs) if self.physics=="cuda:0"
             else super().control(*args,**kwargs))
        if self.video_frames and len(self.trace)%self.video_stride==0:
            self._capture_video()
        return row

    def control_cuda(self, actions=None, jaw_opening=None, phase="hold"):
        start=perf_counter()
        if self.deadline is not None and self.time_s+self.env.step_dt>self.deadline+1e-6:
            raise NonprehensileBudgetExpired("Frozen nonprehensile budget reached")
        if actions is None:
            actions=np.zeros((self.n,6),np.float32)
        actions=np.asarray(actions,dtype=np.float32)
        if actions.shape!=(self.n,6) or not np.isfinite(actions).all():
            raise ValueError("Expected finite six-dimensional actions for all GPU slots")
        if jaw_opening is not None:
            opening=np.broadcast_to(jaw_opening,(self.n,)).copy()
            if not ((opening>=0)&(opening<=.08)).all():
                raise ValueError("Jaw command is outside the calibrated PGIA opening")
            target=torch.as_tensor(np.repeat(opening[:,None]/2.,2,axis=1),device=self.env.device,dtype=torch.float32)
            self.robot.set_joint_position_target(target,joint_ids=self.jaw_ids)
        self.env.action_manager.process_action(torch.as_tensor(actions,device=self.env.device))
        self.env.action_manager.apply_action()
        self.env.scene.write_data_to_sim()
        self.gpu_contacts.begin()
        for _ in range(self.env.cfg.decimation):
            self.env._sim_step_counter+=1
            self.env.sim.step(render=False)
            self.gpu_contacts.capture()
        self.env.scene.update(self.env.step_dt)
        self.env.common_step_counter+=1
        self.env.episode_length_buf+=1
        self.time_s+=self.env.step_dt
        native=self.gpu_contacts.read(self)
        row={"time_s":self.time_s,"phase":phase,"q":self.q(),"jaws":self.jaws(),"action":actions.copy(),
             "tcp":self.tcp(),"object_state_LABEL_ONLY":self.labels_state(),"unsafe_LABEL_ONLY":self.unsafe.copy(),
             **native}
        self.trace.append(row)
        self.control_calls+=1
        self.control_wall_s+=perf_counter()-start
        if len(self.trace)%10==0:
            atomic_json(self.out/"live_control.json",{"phase":phase,"sim_time_s":self.time_s,
                        "control_rows":len(self.trace),"worlds":self.n,"physics":self.physics,
                        "unsafe":self.unsafe.tolist(),"contact_events":len(self.contact_events),
                        "mean_control_wall_s":self.control_wall_s/self.control_calls})
        return row

    def place(self, local_xy, rotations, max_ticks=80):
        """Reset fixtures above the table, then let PhysX settle them."""
        self.restore(self.home_snapshot)
        self.trace.clear()
        self.contact_events.clear(); self.contact_logged.clear()
        origin=self.env.scene.env_origins.cpu().numpy()
        bottom=np.array([r.apply(v.cpu().numpy())[:,2].min() for v,r in
                         zip(self.env.obj_verts_list,rotations,strict=True)])
        pos=origin+np.c_[local_xy,self.env.table_height-bottom+.018]
        self.obj.write_root_pose_to_sim(torch.as_tensor(np.c_[pos,rotations.as_quat(scalar_first=True)],
                                                       device=self.env.device,dtype=torch.float32))
        self.obj.write_root_velocity_to_sim(torch.zeros((self.n,6),device=self.env.device))
        self.env.obj_init_position.copy_(torch.as_tensor(local_xy,device=self.env.device,dtype=torch.float32))
        self.env.scene.write_data_to_sim()
        return self.settle_fixtures(max_ticks)

    def settle_fixtures(self,max_ticks=80):
        recent=np.zeros((5,self.n),bool)
        table_seen=np.zeros(self.n,bool)
        for tick in range(max_ticks):
            row=self.control(jaw_opening=.08,phase="physical_settle")
            if self.physics=="cuda:0":
                table_seen |= row["native_table_contact"]
            obj=self.labels_state()
            recent[tick%5]=(np.linalg.norm(obj[:,7:10],axis=1)<.01)&(np.linalg.norm(obj[:,10:13],axis=1)<.10)
            if tick>=9 and (recent.all(0)|self.unsafe).all():
                break
        stable=recent.all(0)&~self.unsafe
        if self.physics=="cuda:0":
            # A resting body may go to sleep during the last window. Require
            # witnessed table support during placement and a final tabletop pose.
            final=self.labels_state()
            final_rot=Rotation.from_quat(final[:,[4,5,6,3]])
            final_bottom=final[:,2]+np.array([rotation.apply(v.cpu().numpy())[:,2].min()
                                             for v,rotation in zip(self.env.obj_verts_list,final_rot,strict=True)])
            stable &= table_seen & (np.abs(final_bottom-self.env.table_height)<=.020)
        return stable
