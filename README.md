# PVB YOLO11 推理导出

权重来自成功的训练任务 dlc1o83wuj50c3c1，部署快照生成于 2026-11-28，2026-11-30 的续跑部署沿用该快照。

权重可从本仓库的 Releases 下载。将 yolo_best.pt 放在仓库根目录后，运行 sha256sum -c SHA256SUMS 校验。

推理入口为 `yolo_project/scripts/yolo11_replacement/run_yolo_operator.py`。使用部署对应的 PyTorch 和 Ultralytics 运行环境。本地运行时，`--origin_path` 指向已解析的 clip，`--operator-root` 指向带车辆遮挡掩码的 VD-RTMDET-11V-CATEGORY 目录。

```bash
sha256sum -c SHA256SUMS
python yolo_project/scripts/yolo11_replacement/run_yolo_operator.py \
  --origin_path /path/to/parsed-clip --output-dir ./gt_labels \
  --operator-root /path/to/VD-RTMDET-11V-CATEGORY \
  --weights ./yolo_best.pt --device 0
```

也可传入生产桥接生成的 `--input-spec`。导出范围是 YOLO 推理代码与权重，运行环境、输入和掩码由现有部署提供。
