import json

# 输入和输出文件路径
INPUT_FILE = "/root/autodl-tmp/code/experiment/datasets/MixATIS/train.txt"
OUTPUT_FILE = "/root/autodl-tmp/code/experiment/datasets/MixATIS/processed/3000_train.json"
MAX_SAMPLES = 3000  # 可以修改这里来控制生成的条数


def parse_bio_dataset(file_path, max_samples=None):
    dataset = []
    with open(file_path, "r", encoding="utf-8") as f:
        block = []
        for line in f:
            line = line.strip()
            if line:
                block.append(line)
            else:
                if block:
                    dataset.append(process_block(block))
                    block = []
            if max_samples and len(dataset) >= max_samples:
                break
        if block and (not max_samples or len(dataset) < max_samples):
            dataset.append(process_block(block))
    return dataset


def process_block(block):
    words = []
    slots = {}
    current_entity = None
    current_type = None

    # 最后一行是 intention
    intentions = block[-1].split("#")
    token_lines = block[:-1]

    for line in token_lines:
        token, label = line.split()
        words.append(token)

        if label.startswith("B-"):
            current_entity = token
            current_type = label[2:]
        elif label.startswith("I-") and current_type:
            current_entity += " " + token
        else:
            if current_entity and current_type:
                add_slot(slots, current_type, current_entity)
            current_entity, current_type = None, None

    if current_entity and current_type:
        add_slot(slots, current_type, current_entity)

    return {
        "sentence": " ".join(words),
        "intention": intentions,
        "slots": slots
    }


def add_slot(slots, slot_type, value):
    if slot_type in slots:
        if isinstance(slots[slot_type], list):
            slots[slot_type].append(value)
        else:
            slots[slot_type] = [slots[slot_type], value]
    else:
        slots[slot_type] = value


if __name__ == "__main__":
    dataset = parse_bio_dataset(INPUT_FILE, max_samples=MAX_SAMPLES)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    print(f"转换完成！共 {len(dataset)} 条数据，已保存到 {OUTPUT_FILE}")
