# FloorPlan

FloorPlan 是一个独立的二维投影生成项目。

## 目录结构

- src：投影流水线实现
- config：YAML 配置模板
- data：输入网格数据
- results：生成结果输出
- docs：项目说明文档

## 环境准备

本项目使用 `sceneprocess` conda 环境。

```bash
conda env create -f environment.yml
conda activate sceneprocess
```

## 启动方式

```bash
python src/main.py --config config/default.yaml
```

## 说明

- 将源网格文件放到 `data/` 目录下。
- 程序会将输出写入 `results/` 目录。
- 投影原点固定为 `[0.0, 0.0]`。
