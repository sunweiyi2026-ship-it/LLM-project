# 搜索赢家：无需训练的交接包

[在 Colab 打开完整 Notebook](https://colab.research.google.com/github/sunweiyi2026-ship-it/LLM-project/blob/main/notebooks/GenQA_Colab_Full_Run.ipynb)
后选择 GPU，直接运行文末 A→B→C；泛化继续 D，下载结果用 E。不要点击“全部运行”。
[下载 handoff.zip](https://github.com/sunweiyi2026-ship-it/LLM-project/raw/refs/heads/main/published/search_winner/handoff.zip)，在 A 中上传。

包内包含：

- `adapter/adapter_config.json`：LoRA结构与固定底座来源。
- `adapter/adapter_model.safetensors`：本次验证集选出的增量权重。
- `inference.py`、`genqa/`、`requirements.txt`：独立加载、推理和EM/F1评测代码。
- `prompt.json`、`data/`、`handoff_manifest.json`：固定提示词、2048/256/900划分及文件校验。
- `reference/`：本次选择与结果记录。这里出现的历史本机路径仅用于追溯，代码不访问这些路径。

固定底座为 `Qwen/Qwen3-0.6B`，revision `c1899de289a04d12100db370d81485cdf75e47ca`；首次约下载1.5 GB。
LoRA：r=8、alpha=16、dropout=0.05；seed17，2轮，939,880 input tokens，学习率4e-4，有效batch8。
这是有限网格/单seed的验证赢家；[与原adapter的差异](comparison.md)较小，不表示稳定或全局最优。

## 本地加载（可选）

在已克隆仓库根目录执行；需要Python 3.12和兼容的NVIDIA CUDA环境：

```bash
python -m zipfile -e published/search_winner/handoff.zip winner_bundle
cd winner_bundle/handoff
python -m pip install -r requirements.txt
python inference.py --split test
```

最后一条命令会真实重跑固定900题推理和评分，但不会训练。结果写入解压目录下的新评测目录。
只加载并自行接入推理可在该目录使用：

```python
from inference import load_bundle, answer
bundle = load_bundle()
model, tokenizer = bundle["model"], bundle["tokenizer"]
prediction = answer(bundle, "The meeting was in Berlin.", "Where was the meeting?")
print(prediction)
```

本目录的 `manifest.json` 记录交付文件及adapter SHA256；Notebook的A单元固定校验此ZIP，B校验其内部文件与底座。
ZIP和Notebook与本地已交付版本逐字节一致，没有重新训练或替换权重。
加载入口已经在独立本地GPU进程验证加载、问答、2题固定测试、1题合成JSONL评测及导出；
小样本检查不是新的泛化研究结果，也不表示已在Colab GPU完成实测。
[具体验证记录](../../validation/search_winner_loader.json)。
