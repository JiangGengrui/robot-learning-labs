# 微处理器与机器人 · 实验7：机器人模仿学习
# 实验效果：通过示范数据学习机械臂抓取与目标条件控制。

"""为连续人工接管片段记录控制目标及任务进度。"""
import numpy as np
from hw3.teleop_utils import ZarrEpisodeWriter

class DAggerWriter(ZarrEpisodeWriter):
    def __post_init__(self):
        super().__post_init__()
        self._extra_buffers={name:[] for name in ('state_mocap','action_mocap_delta','state_progress')}
        self._extra_arrays={}
        for name,dim in (('state_mocap',3),('action_mocap_delta',3),('state_progress',1)):
            self._extra_arrays[name]=self.root['data'].require_array(name,shape=(0,dim),chunks=(self.flush_every,dim),dtype='f4')

    def append_control(self, joints, ee, cube, gripper, action_gripper, obstacle, mocap, delta, progress):
        for name,value in zip(self._extra_buffers,(mocap,delta,progress)):
            self._extra_buffers[name].append(np.asarray(value,dtype=np.float32).copy())
        super().append(joints,ee,cube,gripper,action_gripper,obstacle)

    def flush(self):
        if not self._state_joints_buf:return
        expected=len(self._state_joints_buf)
        if any(len(buf)!=expected for buf in self._extra_buffers.values()):
            raise ValueError('DAgger 控制信息与状态记录数量不一致')
        for name,buf in self._extra_buffers.items():
            arr=self._extra_arrays[name];start=arr.shape[0];arr.resize((start+expected,arr.shape[1]));arr[start:]=np.stack(buf);buf.clear()
        super().flush()

    def discard_episode(self):
        for buf in self._extra_buffers.values():buf.clear()
        super().discard_episode()
        end=int(self.ep_ends_arr[-1]) if self.ep_ends_arr.shape[0] else 0
        for arr in self._extra_arrays.values():arr.resize((end,arr.shape[1]))
