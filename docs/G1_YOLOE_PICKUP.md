# G1 搬箱前的 YOLOE 选箱

适用于启动时纸箱可见、周围有杂物、抓握区和行走路线已清空的场地。当前几何模板是平放的 34 × 30 × 28 cm 箱子。省略 `--yoloe` 会沿用原纯深度流程。模型文件单独部署，不提交到 Git。

## 生成一次单类别模型

Windows 开发机 PowerShell，在独立目录和独立 Python 环境中运行。需要联网获取预训练权重和文本编码器。实测使用 Python 3.12、PyTorch 2.7.1、Ultralytics 8.4.237 和 ONNX 1.17.0。无需标框或训练。若已取得导出的 ONNX，可跳过这一步。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install ultralytics==8.4.237 onnx==1.17.0 'git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40'
@'
from ultralytics import YOLOE
m = YOLOE("yoloe-11s-seg.pt")
names = ["shipping box"]
m.set_classes(names, m.get_text_pe(names))
m.export(format="onnx", imgsz=416, batch=1, dynamic=False, nms=False,
         simplify=False, opset=17, device="cpu")
'@ | & $py -
```

将 `yoloe-11s-seg.onnx` 放在 Orin 工程的 `sim2real/exports/`。ONNX 路径使用 ONNX Runtime CPU。若用已有的 TensorRT 8.5 运行环境，可在目标板上从同一 ONNX 构建原生静态引擎，换用其 `.engine` 路径并重新验证。输入为正方形 RGB，输出为 `[1,37,N]` 和 `[1,32,H,W]`。不要用其他类别模型、内置 NMS 或带 Ultralytics 元数据头的引擎直接替换。

## 先在 Orin 只读验收

Linux 板端 Bash，在 Fusion 根目录执行。需要 Gemini 335 机载服务、正常的 LowState 和已校准的相机外参。沿用现场的网卡和标定参数。下面的检查读取传感器，不接管运动控制，也不发送 LowCmd。

```bash
bash run_real.sh vision
```

核对输出的前向、左向、离地高度（米）与实测箱心。分别做单箱、无箱、摆入干扰物和双箱测试。无箱或目标不唯一时应拒绝启动。若出现选错、频繁跳动或定位误差超出项目要求，保持只读检查。

多箱时可以在检查与正式命令中同时加 `--pickup_xy 0.80 0.00`。示例表示启动时重力对齐躯干坐标系的前方 0.80 m、左方 0 m，匹配半径 0.10 m。按实际摆位修改。该参数不改变放箱坐标。

## 接入原有搬运命令

按主手册完成分级验收，再使用 run_real.sh 的视觉运动入口。保持与只读验收相同的取箱区域。离线模拟不能验证真实 RGB-D。

Gemini 335 服务将深度对齐至校正后的彩色图。客户端对两路图像进行一致抽样，逐个掩码做几何校验。连续三个独立帧对只出现一个合格目标且相对首次箱心偏差不超过 3 cm，才锁定目标。只读 vision 选箱最多等待 10 秒，实机运动时需在接地准备阶段内完成确认。锁定后停止 YOLOE 推理，继续深度跟踪，服务端仍保持两路图像开启。

初始箱心必须处于前方 0.50–1.20 m、左右各 0.35 m 范围内，中心高度应在 0.14 m 附近（允许偏差 0.045 m）。`--pickup_xy` 只会进一步收窄范围。目标锁定后优先跟踪局部深度，保留全图回退与原有连续性检查。验收时检查 40 帧的 `roi_hits` 及 `tracking_age_p99_ms`，避免把相机取帧速度或单帧离线耗时当成连续跟踪结果。

该功能不规划绕障。两个紧贴的箱子可能合成一个掩码，外观相近且尺寸相同的杂物也可能误检。部署前应验证目标可见、箱体两侧有手掌空间、放箱点及搬运通道无障碍。
