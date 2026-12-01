# RoboKata

[English](../README.md) · [模型权重](https://huggingface.co/gulucaptain/RoboKata) · [快速开始](../README.md#quickstart) · [论文引用](../README.md#citation)

机器人可以抓对物体，却走错示范路线或抓错位置。**RoboKata** 让世界动作模型的动作分支直接读取示范，并根据模型预测的下一段视频找到当前动作应当关注的示范帧。

- **Demo Cross-Attention（DCA）** 让动作分支直接读取示范视频的 DINOv2 特征。
- **Semantic foresight（SF）** 在训练时监督视频分支预测未来观测的 DINOv2 特征。
- **Foresight Indexing（FI）** 将预测视频与示范帧做软匹配，为 DCA 提供注意力偏置，无需帧级对齐标签。

论文报告 RoboKata 在 **RoboKata-Bench** 上的严格成功率为 **63.2%**。严格成功要求机器人经过示范中的指定路径点。方法图、基线对照和具体实现见[英文首页](../README.md)和[架构说明](ARCHITECTURE.md)。

## 运行模型

正式模型仓库提供 RoboKata 权重、配置、归一化参数和校验回执。按[快速开始](../README.md#quickstart)安装环境并下载权重。准备一段 Franka 或 ALOHA 示范和一段 Franka Query 录制后，可预测首段 **16×10** 的动作，输出为 JSON。输入字段见[数据格式](DATA.md)，输出和闭环评估范围见[推理说明](INFERENCE.md)。

## 训练

参考[数据格式](DATA.md)准备配对清单，再按[训练指南](TRAINING.md)生成缓存和启动训练。默认配方使用 4 张 GPU、每卡 batch 16、训练 20 轮，学习率为 `5e-5`。原始训练清单包含 25,000 个训练配对，并有 1,200 个冻结评估配对。[配置文件](../configs/train.json)
