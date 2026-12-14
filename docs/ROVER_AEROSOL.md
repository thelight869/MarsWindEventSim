# 可驾驶风沙实验与数据采集

## 第一次使用

新版使用单独的 **Mars Rover Controls** 面板。左边是车载 RGB，右边是随车载相机一起转动的事件画面。旧窗口仍可用 **Rover m/s**、**Turn deg/s** 和 **Stop rover**。

1. 切换到 **Isaac Sim**，找 **Mars Rover Controls**。状态行的秒数在走，就表示仿真正在运行；如果停着，点 **Start**。
2. 点 **Forward / Reverse** 开车。点 **Steer Left / Steer Right** 转动车身，**Straight** 把转向归零，**Stop rover** 同时停住车速和转向。用 **Chase** 可以在 Isaac 主视口看到车身移动。
3. 只转相机时，在左侧 RGB 画面里**按住鼠标左键拖动**，也可以点 **Look Left / Look Right**。点 **Look Center** 回到车头方向。转相机会同步改变 RGB 和事件画面，相机位姿也会随录制保存。
4. 键盘驾驶前点 **Drive keys**，确认显示 **Drive keys on**。按住 W/S 或 ↑/↓ 前后移动，A/D 或 ←/→ 转向，空格停车，Esc 退出驾驶键盘模式。
5. 建议先把 **Wind m/s** 设到 `6.8`、**Direction deg** 设到 `0`，从车载画面的左边等沙幕吹入。**Rover m/s** 控制车速，**Wind m/s** 控制风速。**EVIS threshold** 越大，越少像素变化能触发事件。
6. 按 **Record**，驾驶或调参，按 **Stop recording** 封存。状态行从 **Recording** 变成 **Saved** 后，去项目的 `datasets/` 下找同名目录。**Reset** 会结束录制并回到实验初始位置。

如果画面里看不出移动，先点 **Look Center**，用正前方的近处石块作参照。**Chase** 的相机随小车移动，观察轮子和地面相对车身的变化。新版的 **Speed** 和 **Trip** 分别显示由车体位置计算的实际平面速度和累计路程。**Command** 是车速命令，**Sim rate** 表示仿真时间与墙钟时间的比值，例如 0.5x 时，现实中等 2 秒，仿真推进 1 秒。界面上的 **Terrain edge** 表示车体位移受地图边界限制。

如果当前没有 Isaac 窗口，从项目根目录运行下列命令。
```powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-rover-aerosol.json
```

风速、风向、砂床供给量、起砂参考阈值、热羽流与高空横风倍率、EVIS 阈值都可在录制中调整。亮度滑块只影响左侧面板。调整 EVIS 阈值时，下一帧重新建立事件参考亮度，并在记录中标记。

按 Record 开始，按 Stop recording 封存。面板显示数据目录名，数据保存在 `datasets/`。每次采集包括 `rgb_frames/` 的 640 × 360 无损帧、`events.npz`、`wind_labels.csv`、`dynamics_samples.csv`、`rover_poses.csv`、包含世界坐标和三轴朝向的 `camera_poses.csv` 和 `live_controls.csv`，统一使用仿真微秒。原始事件同时记录沙尘、车体运动导致的背景边缘变化与渲染残留。默认车体为沿 DEM 的低速运动学模型。

## 起沙与上一版现象

上一版天空演示的 7–10 s 录到 16,285 次事件，约 94.5% 投影在地平线以下。当时高空 2.4 m/s 分层风和 1.5–2.35 m/s 的热羽流持续作用，最后三秒仍有约 790 个尘团代表点在空中。事件像素的位置不足以把扬尘信号和渲染背景波动逐个分开。相机看到由沙幕边缘或对比度变化驱动的背景事件也符合事件传感原理。[事件视觉综述](https://rpg.ifi.uzh.ch/docs/EventVisionSurvey.pdf)

上一版砂床横跨视野且阈值统一为 2.55 m/s，模型用离地 0.17 m 的局地风速触发，再在 0.20 m 高度注入细尘。这个设定容易在风越过阈值后集中显现。近地来源先在低处出现符合本实验的释放过程，入画方向和突然程度受砂床范围、风向和释放规则影响。[火星近地实地扬尘观测](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2023JE007959)

新版起砂区固定在世界坐标，位于初始相机左侧视野外。近地参考阈值为 3.0 m/s，参考高度 0.17 m。用固定种子的 ±22% 局地门槛差异和更慢的随机释放，使起砂逐步发生。把代表的注入高度降低至 0.08 m，以近似砂粒碰撞后进入近地空气的细尘。热羽流峰值设为 0.48–1.05 m/s，高空额外横风上限为 1.2 m/s，空气密度 0.016 kg/m³，粒径 2–12 µm，重力 3.71 m/s²。当前阈值、热羽流、砂粒释放和光学量均为参数化设定，需要当地风和沙床数据才能校准。相机转动会改变砂床在视野内外的位置。

## 复现

```powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-rover-aerosol.json -Experiments configs/experiments-rover-aerosol.json -Batch datasets/my-rover-aerosol
python scripts/check_rover_aerosol.py datasets/my-rover-aerosol/rover_crosswind
```

2026-12-11 验收。批录 `datasets/isaac-rover-aerosol/rover_crosswind` 包含 241 张独立 RGB 帧和 239,891 个事件，车辆行进约 2.17 m，相机移动约 2.33 m。用录制的首帧相机姿态投影砂床，400 个源区样点全部位于初始左边界之外。原生面板复验在录制中将起砂阈值从 3.0 改为 3.6 m/s、热羽流和高空横风倍率改为 0.5 和 0.4、EVIS 从 0.34 改为 0.47，保存的各流时间轴一致。三视角视频为 `outputs/isaac-rover-aerosol-demo.mp4`。
