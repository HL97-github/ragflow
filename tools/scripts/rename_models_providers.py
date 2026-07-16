#!/usr/bin/env python3
"""
================================================================================
批量修正 `conf/models/*.json` 里的 provider 名…
================================================================================

【这个文件是干什么的？】
  批量修正 `conf/models/*.json` 里的 provider 名称，使其与 `conf/llm_factories.json` 中的标准命名保持一致。

【在项目中的角色】
  它是一个一次性或低频运维脚本，用来清理历史配置中的命名差异，避免同一 provider 因大小写或别名不一致而出现重复配置。

【几个初学者需要知道的概念】
  provider：模型提供方或模型工厂，例如 OpenAI、Gemini 等。
  配置归一化：把多个含义相同但写法不同的值统一成一个标准值。
  JSON 配置文件：脚本读取和写回的都是 JSON 文本，而不是数据库记录。
  批处理：按目录遍历多个文件并逐个修改。

【谁调用它？】
  通常由开发者在命令行中直接运行 `python tools/scripts/rename_models_providers.py`。
================================================================================
"""

import json, os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS_DIR = os.path.join(REPO_ROOT, "conf", "models")

# 有效映射：把模型配置中的当前名称改成 `llm_factories` 使用的标准名称。
CHANGES = {
    "avian":          "Avian",
    "Baichuan":       "BaiChuan",
    "Baidu":          "BaiduYiyan",
    "CoHere":         "Cohere",
    "FishAudio":      "Fish Audio",
    "Gitee":          "GiteeAI",
    "Google":         "Gemini",
    "JieKouAI":       "Jiekou.AI",
    "lmstudio":       "LM-Studio",
    "localai":        "LocalAI",
    "modelscope":     "ModelScope",
    "Novita":         "NovitaAI",
    "Nvidia":         "NVIDIA",
    "ollama":         "Ollama",
    "SiliconFlow":    "SILICONFLOW",
    "HunYuan":        "Tencent Hunyuan",
    "Aliyun":         "Tongyi-Qianwen",
    "vllm":           "VLLM",
    "Voyage":         "Voyage AI",
    "xinference":     "Xinference",
    "XunFei":         "XunFei Spark",
}

def main():
    # 先建立“当前名称 -> 文件名”的索引。
    """扫描模型配置文件，并把旧 provider 名称批量改写为标准名称。"""
    file_map = {}
    for fn in os.listdir(MODELS_DIR):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(MODELS_DIR, fn)) as f:
            d = json.load(f)
        file_map[d["name"]] = fn

    for old_name, new_name in CHANGES.items():
        fn = file_map[old_name]
        path = os.path.join(MODELS_DIR, fn)
        with open(path) as f:
            d = json.load(f)
        d["name"] = new_name
        with open(path, "w") as f:
            json.dump(d, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f'{fn}: "{old_name}" -> "{new_name}"')

if __name__ == "__main__":
    main()
