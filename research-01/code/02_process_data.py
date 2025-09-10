import re
import json
import torch
import os  # 添加这一行导入os模块
from transformers import AutoModelForCausalLM, AutoTokenizer

# 载入模型
def load_model():
    model_path = "/root/autodl-tmp/code/experiment/model/models--THUDM--GLM-4-9B-0414/snapshots/645b8482494e31b6b752272bf7f7f273ef0f3caf"
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto",
        local_files_only=True, trust_remote_code=True
    )
    return tokenizer, model


def generate_explanation(tokenizer, model, sentence, intentions, slots):
    BATCH_PROMPT_TEMPLATE = """You are an AI assistant that explains user intents for the MixATIS dataset. 
Rules:
- Only output valid JSON.
- JSON keys = intent names.
- JSON values = explanations (max 2 sentences: definition + user case with slot values).
- Do not output anything except JSON.
- No instructions or examples in the output.

Now explain:
Sentence: {sentence}
Intents: {intentions}
Slots: {slots}
Output:
"""

    prompt = BATCH_PROMPT_TEMPLATE.format(
        sentence=sentence,
        intentions=json.dumps(intentions, ensure_ascii=False),
        slots=json.dumps(slots, ensure_ascii=False)
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 移除 Markdown 代码块分隔符
    cleaned_response = response.replace("```json", "").replace("```", "").strip()

    # 处理非标准字符
    cleaned_response = cleaned_response.replace("：", ":").replace("。", ".")
    
    match = re.search(r'Output:\s*({.*})', cleaned_response, re.DOTALL)
    if match:
        json_str = match.group(1)
        try:
            data = json.loads(json_str)
            return data
        except json.JSONDecodeError:
            print("Failed to parse JSON.")
            return {"error": "Failed to parse JSON", "raw": json_str}
    else:
        print("No JSON found.")
        return {"error": "No JSON found", "raw": cleaned_response}
    # # 使用正则表达式提取 JSON
    # json_match = re.search(r'\{.*\}', cleaned_response, re.DOTALL)
    # if json_match:
    #     json_part = json_match.group(0)
    #     # 打印提取的 JSON 部分
    #     print(json_part)
    # else:
    #     json_part = ""

    # # 提取 JSON
    # try:
    #     explanation = json.loads(json_part)
    # except Exception:
    #     explanation = {"error": "Failed to parse output", "raw": response}

    # return explanation


def process_dataset(tokenizer, model, dataset):
    processed = []
    for item in dataset:
        sentence = item.get("sentence", "")
        intentions = item.get("intention", [])
        slots = item.get("slots", {})
        explanation = generate_explanation(tokenizer, model, sentence, intentions, slots)
        processed.append({
            "sentence": sentence,
            "intention": explanation,
            "slots": slots
        })
        print(f"✅ {sentence[:40]}... -> {list(explanation.keys())}")
    return processed


if __name__ == "__main__":
    tokenizer, model = load_model()
    input_file = "/root/autodl-tmp/code/experiment/datasets/MixATIS/processed/3000_train.json"
    output_file = "/root/autodl-tmp/result/3000_GLM_MixATIS.json"

    # 创建目录（如果不存在）
    os.makedirs(os.path.dirname(output_file), exist_ok=True)  # 添加这一行

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    output_data = process_dataset(tokenizer, model, data)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"🎯 Batch output written to {output_file}")