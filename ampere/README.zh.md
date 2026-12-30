# Seppia-Ampere 双卡试用指南

[首页](../README.md) · [许可及生产使用条件](../LICENSE) · [实测记录](VALIDATION.md)

本项目基于 Seppia v0.8.6，独立维护。只发布源码。模型、投机权重、私有配置和温控服务均需另行准备。参考环境为 Linux、两张各 16 GiB 的 SM86 显卡、256 GiB 主机内存。普通 8 GiB 版本未验证。

1. 按[上游说明](../UPSTREAM.md)准备工具链。使用[构建指南](README.md)里的 CMake 命令编译。测试机使用 GCC 15.2、CUDA 13.2、CMake 4.5.2、Ninja 1.13.2。
2. 在仓库根目录按实际路径设置变量。分片模型指定第一个 GGUF，同组分片放在一起。DRAFT 指向与模型匹配的 DFlash2 目录。
3. 用 nvidia-smi 核对显卡编号及空闲显存。第一个编号是主卡。下面两种配置一次只运行一个。

```bash
export BIN="$PWD/build/seppia"
export IQ4_GGUF="/path/to/iq4-first.gguf"
export XL_GGUF="/path/to/xl-first.gguf"
export DRAFT="/path/to/dflash2"
CUDA_VISIBLE_DEVICES=1,0 bash ampere/serve.sh xl "$BIN" "$XL_GGUF" "$DRAFT"
# 按 Ctrl+C 停止后可切换
CUDA_VISIBLE_DEVICES=1,0 bash ampere/serve.sh iq4 "$BIN" "$IQ4_GGUF" "$DRAFT"
```

服务仅监听 127.0.0.1:52155，无鉴权。请保持本地访问并自行监控温度。日志直接输出到当前终端。另开终端，在仓库根目录执行以下命令，使用新的文件名保存结果。

```bash
curl -fsS http://127.0.0.1:52155/v1/models
python3 ampere/smoke.py > smoke.jsonl
python3 ampere/check.py > retrieval.jsonl
```

如遇显存不足，先检查是否有其他程序占用显存。反馈问题时附显卡型号、驱动版本、预设和脱敏日志。
