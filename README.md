# MarsWindEventSim

本项目用固定事件相机记录仿真风沙，并把原始事件与设定风况写入同一时间轴。支持 Isaac Sim 5.1、MarsLab 火星地形、EVIS 事件采集和车载 RGB 视角。CPU 三维预览可独立运行。

仓库包含实验室源码、配置、测试及复现脚本。Isaac Sim、MarsLab 资产与 EVIS 请从各自上游获取。安装位置和版本见下文。

## 运行 CPU 预览

已有 NumPy 和 Pillow 时，从项目根目录运行：

```powershell
pwsh -File scripts/preview.ps1
pwsh -File scripts/preview.ps1 -Batch datasets/my-run
python scripts/verify_dataset.py datasets/my-run
```

全新环境：

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
pwsh -File scripts/preview.ps1 -Python .venv/Scripts/python.exe
```

窗口左侧为普通渲染，右侧红色为 ON 事件、青色为 OFF 事件。Overview 切换观察画面，事件仍由固定相机生成。Save scene 和 Load scene 保存及恢复预览配置。Reset 启动同种子轨迹并结束正在进行的录制。实验计时按固定步长递增。

## 使用 EVIS 处理 CPU 渲染结果

将官方 EVIS 仓库或源码归档置于项目内。使用额外装有 PyTorch 和 h5py 的独立 Python 环境：

```powershell
python -m src.preview_app --batch datasets/my-evis-run --evis third_party/EVIS-core
python scripts/verify_dataset.py datasets/my-evis-run
```

本机验证时在启动前执行了 `$env:PYTHONPATH = (Resolve-Path 'third_party/evis-deps').Path`。处理器在每个渲染帧时间生成 EVIS 事件，未启用光流插值或时间抖动。

## Isaac Sim 5.1

使用 NVIDIA 官方 Windows 便携安装包。脚本查找 `third_party/isaacsim/python.bat`，也接受 `-IsaacRoot`。启动器默认选用 D3D12，在项目路径含非 ASCII 字符时临时映射可用盘符，并在退出后撤销。RTX 侧使用 EVIS 官方帧率处理器的 HDF5 类型导入适配，由本工程输出 NPZ。将官方 Jezero Plain USDZ 放在 `assets/jezero_plain.usdz`，或用 `-Scene` 指定实际文件。源文件与依赖见 [来源与环境](docs/SOURCES.md)。

```powershell
python scripts/prepare_evis.py third_party/EVIS-core third_party/EVIS-isaac
python scripts/prepare_jezero.py assets/jezero_plain.usdz assets/jezero_rtx
pwsh -File scripts/start-isaac.ps1 -SmokeTest -Batch datasets/my-isaac-sphere
pwsh -File scripts/start-isaac.ps1
pwsh -File scripts/start-isaac.ps1 -Batch datasets/my-isaac-jezero
```

准备命令初次使用时运行。Jezero 变体保持 USDC 原始网格并将原 20K 纹理缩至 4K，启动脚本优先加载该变体。默认实验区域以 Jezero 原点附近地面为参考。相机位置、目标点、水平视场、分辨率和阈值在 `configs/lab.json`，可通过 `-Config` 传入其他实验室配置。用 `-Experiments` 传入其他实验计划。界面保存的实验设置可用 `-Config outputs/isaac-scenario.json` 重启。项目通过临时 USD 会话层添加相机和颗粒。

## 数据

在原生面板中，`Overview` 和 `Fixed camera` 切换主视口。用 `Wind m/s`、`Direction deg`、`Concentration` 和 `Radius m` 控制颗粒运动，按 `Record` 开始手动采集，按 `Stop recording` 将事件与参数保存到 `datasets/`。面板左侧的 `RGB brightness` 默认 1.7，暂停时也可调。这个滑块仅处理显示图像，采集使用场景原始 HDR 帧。

用 `pwsh -File scripts/start-isaac.ps1 -Config configs/lab-wide-dust.json` 打开宽分布风沙方案。发射区横向 13 m、纵深 7.2 m，浓度 1 时最多 420 个粒子，EVIS 阈值为 0.24。

## Main Crater 车载模式

```powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-rover-crater.json
```

`Rover m/s` 控制前进和倒车，`Turn deg/s` 控制转向，`Stop rover` 原地停车。主视口可切换 `Chase` 跟车、`Rover cam` 车载视角和 `Overview` 地貌俯览。右侧事件由挂在 Perseverance 上的相机采集。手动录制会同时写入 `rover_poses.csv`，其中包含车体与相机的世界坐标。

陨石坑地形由 MarsLab 浏览器演示附带的 193 × 193 HiRISE 高程和配准纹理生成，保留原始米制高程。可使用已装有 OpenUSD Python 的环境执行 `python scripts/prepare_marslab_terrain.py third_party/MarsLab-main/docs/demo/data/crater assets/marslab_terrain/crater` 重新生成。车体沿地表高程移动并按坡面调整姿态，六轮随行驶滚动。该模式使用运动学控制，采集会包含由车体运动引起的地形背景事件。

`configs/experiments.json` 定义八个 3 秒实验。默认种子 42，48 Hz 固定采样，在起点初始化事件参考图，随后采集至第 3 秒。RTX 逐帧 EVIS 的时间间隔约 20.8 ms，时间戳以微秒整数存储。采用 1、3、6 m/s 以覆盖三档屏幕运动速度，风向定义为 0° 指向 +X、90° 指向 +Y。浓度参数控制活跃粒子的比例。

- `events.npz` 内有 `x`、`y`、`t`、`p` 四个数组。像素零基索引，`t` 为仿真微秒整数，极性为 +1 或 −1。
- `wind_labels.csv` 每行记录当前时间、设定风速风向浓度、粒子数、粒径和该采样的事件数。用 `searchsorted(t_us, event_t, side="left")` 关联事件和采样区间。
- `camera_config.json`、`environment_config.json` 保存相机、颗粒、种子、实验计划、采样率和后端。
- `comparison.png` 保存固定相机 RGB 与同一时刻的事件图。`preview.gif` 展示连续对照。`datasets/isaac-jezero-v2` 是本机 RTX 示例数据。`outputs/isaac-jezero-demo.mp4` 汇总风速上升、风向反转与浓度上升。

控制值是设定风况标签。默认预设的颗粒采用平流、随机扩散、有限寿命和再生。事件输出取决于可见颗粒的渲染对比度、遮挡、相机视角与阈值。物理适用范围见 [已知问题](BLOCKERS.md)。

## Main Crater 基础风沙动力学

```powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-particle-dynamics.json
```

固定机位预设包含沿程衰减、近地风切变、涡旋、时空湍流、粒径相关阻力、重力与可重新起砂的砂床。降低 `Wind m/s` 可观察沉降，`Bed supply` 调整砂床储备量。批量风程、无砂对照、诊断字段与验证命令见 [颗粒动力学](docs/PARTICLE_DYNAMICS.md)。

用 `pwsh -File scripts/start-isaac.ps1 -Config configs/lab-particle-dynamics-wide-hd.json` 打开宽幅高清展示。此预设为 768 × 432 固定相机，近地砂床横向宽 21.2 m，录制预览为每秒 24 张无损 RGB 与事件对照 PNG。每张 PNG 左侧为原分辨率 RGB，顶部 31 像素为标签。

用 `pwsh -File scripts/start-isaac.ps1 -Config configs/lab-fine-aerosol.json` 打开细尘和热上升气流实验。左侧固定相机面板显示细尘沙幕，右侧显示同光学变化驱动的 EVIS 事件。批量录制与参数见 [细尘悬浮](docs/FINE_AEROSOL.md)。

用 `pwsh -File scripts/start-isaac.ps1 -Config configs/lab-lofted-dust.json` 打开天空浮尘预设。相机面板同时显示近地细纹和天空浮尘，事件阈值为 0.34。

用 `pwsh -File scripts/start-isaac.ps1 -Config configs/lab-rover-aerosol.json` 打开可驾驶的细尘实验。W/S 前后移动，A/D 转向，空格停车。可边驾驶边在面板调参，按 Record / Stop recording 保存车载 RGB、事件和位姿。[车载风沙实验](docs/ROVER_AEROSOL.md)
