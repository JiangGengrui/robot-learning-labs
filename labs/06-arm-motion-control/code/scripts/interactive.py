# 微处理器与机器人 · 实验6：机械臂运动规划与控制
# 实验效果：在仿真中实现机械臂轨迹跟踪、PID 控制和策略控制。

import mujoco
import mujoco.viewer

from __init__ import *


if __name__ == "__main__":
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    mujoco.viewer.launch(model, data)