# 第三方来源与版本

| 项目 | 本工程用途及来源 |
| --- | --- |
| MarsLab | 上游公开文档确认 5.x、预建场景和 rover runtime。原启动器面向 Linux，ROS 2 为可选。Windows 适配入口读取原 USDZ 场景。默认 Jezero Plain 官方共享文件约 833 MB。仓库根目录的授权文件需继续核对，资产及 rover 说明按原作者声明使用。 [仓库](https://github.com/kimhoyun-robotair/MarsLab) · [官方场景](https://drive.google.com/file/d/1T9kq7QLv0lZEskkLRqq-l-FMAhIW66aV/view) |
| EVIS | 下载官方 main 归档，pyproject 标注 1.1.0、MIT。直接使用官方 `dvs_gen.dvs.processor.BatchedMultiCamProcessor`，通过本工程记录接口接收原始事件。官方 Isaac Lab 示例需要 Isaac Sim 5.1 与 isaaclab 扩展 0.54.x。上游声明 NumPy < 2，局部源码使用本机 NumPy 2.5.2 进行了 CPU 实测。 [仓库](https://github.com/spikelab-jhu/isaac-sim-event-camera-plugin) · [论文](https://arxiv.org/abs/2607.08098) |
| Dynamic Smoke Plume Tracking | 参考在程序化风况下比较稳态和瞬态粒子羽流的实验思路。粒子存活、再生和随机扩散在本项目独立实现。公开仓库列表没有显示 LICENSE，保留出处。 [项目](https://srijanpal07.github.io/autonomous-drone-for-dynamic-smoke-plume-tracking/) · [仓库](https://github.com/srijanpal07/autonomous-drone-for-dynamic-smoke-plume-tracking) |
| Isaac Sim | 5.1.0 官方 Windows 便携版。运行还需 NVIDIA 软件许可证。 [下载](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html) · [需求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) |

本机 CPU 测试使用 Windows 11 build 26300、Python 3.13.2、NumPy 2.5.2、Pillow 12.2.0、PyTorch 2.11.0+cpu、h5py 3.16.0。视频为 FFmpeg 7.1 输出。详细硬件见 `logs/environment.json`。

上游归档验证：MarsLab `a406ca245bfbdf0faaff262a3c63d76110237e3d`，烟羽 `6074fc1d6e56ccaf08709e240139ad09f1074deb`，Isaac Lab 2.3.2 / 扩展 0.54.2 `37ddf626871758333d6ed89cf64ad702aef127d0`。三者的 ZIP 完整性已核实。MarsLab 顶层未见许可证，机器人子目录中附许可文件。烟羽公开仓库包含 ROS、控制与策略代码，未包含可复用的 Unreal 粒子实现。EVIS 主归档传输中断，所用事件处理源码和许可证已从官方文件端点完整取得，处理器 SHA-256 为 `7ed5790702e56dd5170c2dc52445e13078a75cc3d586adeff878fd1095d6ff25`。

车载模式重用 `assets/robots/perseverance/m2020.usd`，图形资产出处为 NASA/JPL-Caltech，MarsLab 包内附许可说明。陨石坑地貌使用 MarsLab 演示的 Main Crater 高程网格和纹理，基于 HiRISE DEM `DTEEC_025735_2185_025801_2185_A01.tif`。[MarsLab 演示数据来源](https://github.com/kimhoyun-robotair/MarsLab/blob/main/docs/demo/DATA.md)
