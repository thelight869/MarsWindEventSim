# 细尘悬浮和热上升气流

视觉参考为地面扬尘的 APS 片段和火星风沙影像。观察目标是细尘随风形成半透明沙幕，降低经过区域的岩石对比度，水平阵风停止后仍可见残留与上抬。每个代表点的位置由物理模型推进，光学半径代表一小团未分辨的细尘。

## 动力学

- 使用 2–12 µm 的颗粒直径、2,900 kg/m³ 的材料密度。单粒质量约 1.21×10⁻¹⁴ 至 2.62×10⁻¹² kg。预设重力 3.71 m/s²，近地空气密度 0.016 kg/m³，黏度 1.2×10⁻⁵ Pa·s。近地条件随地点与季节改变。[NASA 火星数据](https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html) · [Lemmon 等的火星尘气溶胶观测](https://deepblue.lib.umich.edu/bitstream/handle/2027.42/151856/grl59493_am.pdf?isAllowed=y&sequence=2)
- 用平均自由程 7 µm 的可调演示值计算 Cunningham 滑移修正。子步内冻结风与阻力系数，按解析速度与位置更新，解析推进支持细尘很短的速度响应时间。[火星盐跃与尘埃分布研究](https://arxiv.org/abs/1801.08787)
- 稳定风和湍流输运之外，三个局部热羽流提供随离地高度与横向位置改变的向上速度，中心设定强度为 0.33–0.61 m/s。源区在超过起砂阈值后向地面上方 0.20 m 注入细尘，用于近似已被盐跃释放并混合进气流的粉尘。热羽流为规定风场，在水平风设定变为零后仍可持续。[NASA 的火星扬尘机制](https://www.nasa.gov/general/dust-lifting-and-dust-cycle-modeling/)

## 光学和复现

从 Isaac 同一固定相机获取 RGB、线性 HDR 和成像面深度。按尘团的 3D 位置累加相机视线上的光学厚度，以深度估算地面和岩石遮挡，再按透射率与散射色合成显示 RGB 和 EVIS 输入的 HDR。预设采集 768 × 432、36 Hz，同步预览 PNG 为 18 Hz。沙幕显示在固定相机面板与录制输出，主视口直接显示原 USD 场景。散射色、光学厚度和热羽流强度用于演示，适用范围为固定相机的简化光学与动力学，无现场气象、扬尘浓度或图像标定。

```powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-fine-aerosol.json
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-fine-aerosol.json -Experiments configs/experiments-fine-aerosol.json -Batch datasets/my-fine-aerosol
python scripts/verify_fine_aerosol.py datasets/my-fine-aerosol
```

## 结果

最终录制 `datasets/isaac-fine-aerosol-v2` 有 325 个采样、230,734 个同步事件。4.35 s 水平风归零，到 9 s 仍可看到沙幕上抬。关掉热羽流的同种子物理回放在 9 s 有 149 个悬浮代表点、平均离地 0.63 m，启用热羽流时为 472 个和 1.21 m。

单独 RGB 为 `outputs/isaac-fine-aerosol-rgb.mp4`，事件与 RGB 同步视频为 `outputs/isaac-fine-aerosol-comparison.mp4`。两部视频各完整解码 163 帧。核验数据在 `logs/isaac-fine-aerosol-verification.json`。

## 风向细纹与阈值复采

旧版动力学回放在 2.0 s 和 2.5 s 的平均顺风尘团速度分别为 4.40 和 4.28 m/s，停风后的 8.0 s 为 0.005 m/s。宽、互相重叠的高斯尘团容易让 RGB 只留下整体浓度变化。新版继续使用相同的风程与模型，用每个尘团的 3D 速度确定相机画面中较窄细纹的朝向和强度，同时保留弱的弥散层。细纹对比度按代表点粒径变化，以保持可追踪的间隙。水平速度降低时，该分量随之消退，留下热气流维持的残尘。

预设中的事件阈值由 0.17 提高到 0.34。批采集将相同的 HDR 图像和微秒时间戳送给两套 EVIS 状态，`threshold_comparison.csv` 保存逐帧对照，原始事件数组对应 0.34。阈值衡量对数亮度变化，倍增后的事件数由场景和各像素变化决定。[事件视觉综述](https://rpg.ifi.uzh.ch/docs/EventVisionSurvey.pdf)

最新采集为 `datasets/isaac-fine-aerosol-wind-v2`，事件从 196,402 降到 53,163，减少 72.93%，阵风段每采样约 0.184% 的像素触发。新版 RGB 与同步对照分别为 `outputs/isaac-fine-aerosol-wind-rgb.mp4` 和 `outputs/isaac-fine-aerosol-wind-comparison.mp4`。模型仍使用随时间更新的全场来流设定值与空间衰减，阵风前沿传播未建模。

## 从地面升入天空

细尘先经地表阵风阈值触发，随后受到上升空气的阻力。当局地向上的空气速度高于颗粒的静空气沉降速度时，细尘可持续升高。按本预设的稀薄 CO₂ 空气、重力和滑移修正，2–12 µm 颗粒的近似沉降速度约为 0.0024–0.019 m/s，强上升气流能显著超过这一速度。火星上还存在尘卷风、湍流竖直混合和横向输运。[NASA 火星扬尘机制](https://www.nasa.gov/general/dust-lifting-and-dust-cycle-modeling/) · [NASA 火星尘埃循环](https://www.nasa.gov/general/dust-cycle/)

天空预设采用较开阔的 Main Crater 固定机位，让山脊、天空和近景同框。尘团全部从地面起砂，预设 1.5–2.35 m/s 的局地热羽流，并叠加随高度平滑增长的横风。高度超过 1.7 m 才开始叠加横风，到 4.9 m 达 2.4 m/s。因此地面阵风归零后，较高处依然可以观测到细尘向下风漂移。保留 3.71 m/s² 重力和同一 EVIS 0.34 阈值。热羽流强度和颗粒注入为参数化演示条件。

天空背景色由视线仰角决定，只应用于 Isaac 深度图中没有地形或石块遮挡的像素。天空沙幕继续由 3D 尘团投影和透射率产生。数据附上 `sky_mask.png` 和逐帧天空覆盖统计。

```powershell
pwsh -File scripts/start-isaac.ps1 -Config configs/lab-lofted-dust.json -Experiments configs/experiments-lofted-dust.json -Batch datasets/my-lofted-dust
python scripts/verify_fine_aerosol.py datasets/my-lofted-dust
```

最终数据为 `datasets/isaac-lofted-dust`。天空像素占全画面 38.2%，5.37 s 时，73.4% 的天空像素受到至少 2.5% 沙幕不透明度的影响。4.35 s 地面阵风归零，10 s 的开/关热羽流对照显示 620/5 个代表点高于离地 2.5 m，高处平均顺风速度 2.20 m/s。视频为 `outputs/isaac-lofted-dust-rgb.mp4` 和 `outputs/isaac-lofted-dust-comparison.mp4`，静帧为 `outputs/isaac-lofted-dust-rgb.png`。
