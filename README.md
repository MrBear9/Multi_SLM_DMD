# Qing · 光学实验控制台

用于 DMD 输入、单／双 SLM 相位显示和相机采集的 Windows Qt 工具，提供光路对准、全息生成及模型标定入口。

[作者 GitHub：MrBear9](https://github.com/MrBear9) · [项目仓库](https://github.com/MrBear9/Multi_SLM_DMD) · [版本下载](https://github.com/MrBear9/Multi_SLM_DMD/releases)

![Qing 第二页「画面预览」：DMD、双 SLM 与相机的 demo 界面](ui/images/preview-demo.webp)

*上图为 demo 模式：使用棋盘格和模拟相机图像，不连接真实硬件。*

## UI 与功能

- **参数配置**：设备选择、SDK 路径、输入与保存目录、设备枚举及配置保存。
- **画面预览**：DMD 与 SLM 图像导入、测试图案、序列播放、旋转翻转，以及相机曝光、保存、另存为和录像。
- **CCD 细节预览**：1∶1 查看、缩放平移、冻结画面、ROI 标注和采集保存。
- **完整光路对准**：在全息窗口选择 DMD＋双 SLM 对准，用 DMD 中心作参考，分别测量和复拍两片 SLM 的 X/Y 补偿，核对后应用。
- **全息生成与模型标定**：支持单／双 SLM 模式，提供目标尺寸、几何映射与 ROI、离线优化和相机回环设置。训练在外部 Python 环境运行。

## 标定点阵和目标 ROI

导入设备图像后，光路设置读取 DMD 原图宽高和两片 SLM 的相位图宽高。测试图案不会覆盖导入尺寸。未导入时采用默认组：DMD 640×640、SLM1 768×768、SLM2 432×432。波长、像元间距、光路距离和手动指定的目标物理尺寸仍由光路设置决定。

DMD 基准点阵可以小于实际输入。SLM 点阵使用默认组的中心口径和物理跨度，并按相位采样带宽进一步限制。第三页按实测映射绘制完整目标框，超出探测范围时标注「外推估算」。如果提示点阵外仍有同间距亮点，请核对辅助成像或另一种点阵尺寸下的中心和比例，再判断对准情况。

## 保存 CCD 测量数据

勾选「保存采集记录」后，每次保存 PNG 都会在同目录的 `captures.jsonl` 追加一条记录。按 `file` 匹配图片，重名覆盖时取最后一条。坐标采用原始 CCD 像素 `[x, y]`，原点在左上角，位于预览旋转、翻转之前。PNG 保留位深，框和点标记不写入图像。

| 字段 | 记录内容 |
| --- | --- |
| `panel_offsets_px` | 各已连接面板的 X、Y 偏移，单位为面板像素 |
| `dmd_imaging` | DMD 辅助成像的逐次焦距与评分。位移复拍通过后记录 25/49 点编号、CCD 坐标、映射矩阵及 ROI 四角 |
| `spot_array` | 只有一片 SLM 显示点阵测试图时，用本次保存帧识别的点位、编号和误差。中心点缺失时省略中心坐标 |
| `reference_regions` | 按设备区分的已有标定参考，含 ROI 四角、中心和可用的训练框、视野框及分组点位。只保留与当前设备配置和原始帧匹配的结果 |

DMD 测量完成后，在第三页点击「保存测量帧」或「另存为」。两者都保存最终复拍的原始帧。退出前重复保存会得到同一帧，测重复性时请每轮重新运行。未做的测试无需补测，缺少的结果自动省略。

## 支持设备

| 类型 | 接入方式 |
| --- | --- |
| DMD | 显示器输出或 F4321 网络控制器 |
| SLM1 | MagicHolo HDSLM45R · 4.5 μm |
| SLM2 | 中科微兴 · 8 μm |
| 相机 | DVP2 或 ToupTek SDK |

按实际实验启用所需设备。Windows 显示器编号与 SLM SDK 的设备 ID 不一定相同，连接前请先枚举核对。

## 快速启动

以下命令均在本子项目目录（`tools`）执行，建议使用 **Windows x64、Python 3.10+**。

```powershell
python -m pip install -r requirements-gui.txt

# 演示模式，无需硬件
python .\apps\optical_control.py --demo

# 连接真实设备
python .\apps\optical_control.py
```

真实设备需要对应驱动、厂商 SDK 和运行库，SDK 放在 `3rdparty/` 下。进入程序后，在第一页配置并连接设备，再到第二页操作预览与采集。

运行下载的打包版时，完整解压 ZIP 后启动 `Qing.exe`，保留同目录的 `lib/`。

## 打包

准备好依赖及 `3rdparty/` 中所需的 SDK 文件后，在本目录执行：

```powershell
python -m PyInstaller --noconfirm --clean Qing.spec
```

产物位于 `dist/Qing/`。发布时压缩整个文件夹，上传到 GitHub Release 附件。

## 文档与开发

| 内容 | 入口 |
| --- | --- |
| UI 操作、硬件配置与采集说明 | [UI 使用说明](ui/README.md) |
| DMD＋双 SLM 自动标定 | [全息窗口对准说明](holography/README.md) |
| 全息训练、相机回环与几何标定 | [全息模块说明](holography/README.md) |

主要目录：`apps/` 为启动入口，`gui/` 为界面逻辑，`ui/` 为可用 Qt Designer 编辑的界面文件，`devices/` 为硬件适配，`holography/` 包含全息与完整光路对准的外部计算程序。

发布包自带可编辑的全息源码，默认入口为 `Qing/lib/tools/holography/worker.py`。换电脑时复制整个 `Qing/` 即可。运行全息或对准任务时，在「文件与环境」选择已安装该目录 `requirements.txt` 依赖的外部 Python。仅使用主界面控制设备时，可删除包内的 `holography/`；也可以手动选择另一份完整源码的 `worker.py`。

**实验提示：**界面中的同步播放是软件调度，不等同于硬件同步触发。几何映射、灰度—相位响应及重建效果仍需结合实际光路验证。
