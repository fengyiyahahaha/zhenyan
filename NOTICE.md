# 来源和第三方许可

- **训练数据**：检测模型的训练用到了 [Find This Base 的 “Clash of Clans” 数据集](https://universe.roboflow.com/find-this-base/clash-of-clans-vop4y)（Roboflow Universe，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)），类别有改动。
- **训练工具**：[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)，AGPL-3.0。模型和本仓库因此也按 AGPL-3.0 发布。
- **安装包里带的库**：
  - 安卓这边：AndroidX、Material Components、Kotlin 标准库和协程库、微软 1DS（Apache-2.0），ONNX Runtime（MIT），Chaquopy（MIT）。
  - Python 这边：Python 3.12（PSF-2.0）、NumPy（BSD-3-Clause）、Pillow（MIT-CMU）。
  - 它们用到的底层库：OpenSSL 3（Apache-2.0）、SQLite（公有领域）、OpenBLAS（BSD-3-Clause）、libgfortran（GPL-3.0，附 GCC 运行库例外）、libjpeg-turbo（IJG、BSD-3-Clause 和 zlib）、FreeType（FTL）、LLVM libc++（Apache-2.0，附 LLVM 例外）、Mozilla 的根证书列表（MPL-2.0）。
  - 还带着 setuptools（MIT）、pyelftools（公有领域），以及 bzip2 和 liblzma（许可见各自的项目）。
  - 以上不是全部，安装包里还有这些库自己带的依赖。
- **遥测**：ONNX Runtime 自带微软的遥测代码（1DS）。应用没有申请联网权限，什么都发不出去。
- **游戏画面**：截图、图标的版权属于 Supercell，不在 AGPL-3.0 的授权范围里。

## 新增的本地识别资源

- 国服外观特征 `data/cn_skins.npz` 和 `data/cn_details.npz` 取自阵研的预览和局部样本。生成脚本见 `tools/import_skins.py` 和 `tools/import_details.py`。
- 编辑菜单模型 `mobile_assets/editor.onnx` 使用两张编辑画面及其增强样本训练，训练脚本见 `tools/train_editor.py`。训练工具同上。原始截图和训练缓存未随附，构建应用无需重新训练。
- 2026-12-30，fengyiyahahaha 在 v0.4 基础上增加了截图修复与复核、编辑画面检查、补摆和日志导出。原有建筑与城墙模型保持不变。

This material is unofficial and is not endorsed by Supercell. For more information see Supercell's Fan Content Policy: www.supercell.com/fan-content-policy.
