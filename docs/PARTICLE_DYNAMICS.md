# 第一阶段 · 风沙颗粒动力学

风向 0° 指向 +X，90° 指向 +Y。输入的来流设定值经空间风场计算后，得到每颗粒子所在位置和时刻的风速。

| 过程 | 参数与实现 |
| --- | --- |
| 沿程衰减 | 从 `field.origin_xy_m` 沿顺风方向量距离，均流乘 `floor_fraction + (1 - floor_fraction) * exp(-s / decay_length_m)`，上风侧取 `s = 0`。`decay_length_m = 0` 关闭衰减。 |
| 垂直剪切 | 按离地高度计算，风速从 `shear_floor_fraction` 对应的比例平滑趋近来流。 |
| 涡流与湍流 | 局部高斯涡旋可设中心、旋轴、半径及正负旋速。六个连续时空模态构成带种子的湍流扰动，可调均方根速度、长度和周期。 |
| 颗粒受力 | 用粒径和密度确定球体质量，根据风和粒子的速度差计算 Schiller–Naumann 阻力，并叠加向下重力。每个物理子步冻结阻力系数，以指数松弛更新速度，再积分位置。 |
| 起砂 | 在地表上方 `reference_height_m` 采样水平风速。超过随粒径平方根变化的参考阈值后，超额风速控制起砂概率。起跳速度和频率可调。 |
| 沉降 | 粒子与 Main Crater 的三角网地表接触时归入砂床，可在落点再次起砂。超过侧向边界的粒子单独计数并回到源区储备。 |

预设粒径为 100–500 µm，采用对数均匀分布。火星重力 3.71 m/s²，空气密度 0.02 kg/m³，黏度 1.2×10⁻⁵ Pa·s，颗粒密度 3,000 kg/m³。物理步长不超过 1/240 s，渲染采样率 48 Hz，EVIS 阈值 0.24。[Kok 等关于火星风沙的综述](https://iopscience.iop.org/article/10.1088/0034-4885/75/10/106901) · [Schiller–Naumann 阻力关联式](https://cpp.openfoam.org/v8/SchillerNaumann_8C_source.html)

## 运行与采集

```powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-particle-dynamics.json
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-particle-dynamics.json -Experiments configs/experiments-particle-dynamics.json -Batch datasets/my-particle-run
python scripts/verify_particle_dynamics.py datasets/my-particle-run --report logs/particle-dynamics-verification.json
```

界面的 `Wind m/s` 控制来流，`Bed supply` 控制储备颗粒数量。提高风速可观察起砂，降低风速可观察沉降。`dynamics_samples.csv` 与 `wind_labels.csv` 逐帧对齐，包含空中与地面数量、当步起砂、沉积、出界、细粗粒数量和运动统计。事件覆盖按每个采样区间去重。

两组批量实验使用同一风程、机位和 72 帧预热。一组配置 720 颗粒，另一组将砂床供给设为零，用来测量背景事件。CPU 对照使用第一组录制参数和相同种子关闭沿程衰减，测量其对仿真输运的影响。

## 首轮对照结果

2026-12-11，Isaac Sim 5.1、D3D12、RTX 4060 Laptop。两组各 337 帧、7 s。有砂组 8,333 次事件，无砂组 6 次事件。8 m/s 保持段有砂组平均每采样约 0.079% 的像素触发。首粒在 0.92 s 起砂，最高有 384/720 粒同时在空中，4.54 s 时全部回到砂床。期间累计起砂 1,221 次、落地 1,221 次，允许同一颗粒重复起砂。

8 m/s 稳风时忽略局部扰动，离地 0.14 m 的顺风探针在衰减原点读数 5.96 m/s，下风 10 m 为 3.10 m/s。CPU 同种子对照在保持段的空中粒子下风位置 P90，关闭沿程衰减时平均 5.31 m，启用时 1.74 m。P90 以实验室坐标的 X 为基准。该差值来自单种子的简化模型对照。

数据目录为 `datasets/isaac-particle-dynamics-v2`，视频与曲线分别为 `outputs/isaac-particle-dynamics-v2.mp4`、`outputs/isaac-particle-dynamics.png`。通过验证脚本的 `--plot` 参数可重绘曲线。

## 宽幅高清展示

启动参数 `-Config configs/lab-particle-dynamics-wide-hd.json`。近地机位扩大了前后层次，显示分辨率为 768 × 432，批量与实时录制预览以 24 Hz 保存为无损 PNG。风沙储备铺在 21.2 m × 13.8 m 的地表，包含相机近处和远处。此预设调整了空间衰减长度、起砂和视觉参数，仍使用同样的动力学与风程。地表增加的程序化碎石用于近景纹理与遮挡；沙粒沉降仍使用原 DEM 高程。DLAA 用于预设的 RTX 渲染。[NVIDIA RTX 超分辨率和抗锯齿设置](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt.html)

```powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-particle-dynamics-wide-hd.json -Experiments configs/experiments-particle-dynamics.json -Batch datasets/my-wide-hd-run
python scripts/verify_particle_dynamics.py datasets/my-wide-hd-run
python scripts/measure_dust_coverage.py datasets/isaac-particle-dynamics-v2/gust_decay_settling datasets/my-wide-hd-run/gust_decay_settling
```

最终宽幅试验在 `datasets/isaac-particle-dynamics-wide-hd-v2`。阵风保持段，事件横向 P05–P95 跨度从画宽 58.1% 增到 88.3%，纵向从画高 14.8% 增到 44.4%，平均每帧 0.414% 像素触发。单独 RGB 视频在 `outputs/particle-dynamics-wide-hd-rgb.mp4`，同步对照在 `outputs/particle-dynamics-wide-hd-comparison.mp4`。

## 模型范围

模型采用规定风场与单向颗粒耦合。3.5 m/s 的起砂阈值是当前探针高度的演示参数，实地校准需要同高度风速或摩阻风速，以及地表粗糙度和粒径资料。地面碰撞采用沉积模型，无反弹与飞溅项。为使颗粒可见，渲染半径按粒径平方根缩放，基础视觉半径为 0.027 m，事件密度会受这项视觉放大影响。[火星风洞阈值实验](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2019GL084484)
