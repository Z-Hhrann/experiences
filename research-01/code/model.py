from transformers import T5Tokenizer, T5ForConditionalGeneration

def load_t5_model(model_path):
    """加载已下载的 T5 模型"""
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(model_path)
    return model, tokenizer

def generate_text(model, tokenizer, input_text, max_length=50):
    """使用 T5 模型生成文本"""
    # 为 T5 准备输入格式
    input_text = "summarize: " + input_text  # 示例任务前缀
    
    # 编码输入文本
    input_ids = tokenizer.encode(input_text, return_tensors="pt")
    
    # 生成输出
    output = model.generate(
        input_ids, 
        max_length=max_length, 
        num_beams=5, 
        early_stopping=True
    )
    
    # 解码输出
    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    return generated_text

# 示例用法
if __name__ == "__main__":
    # 加载模型
    model, tokenizer = load_t5_model("/root/autodl-tmp/code/experiment/model/T5-base")
    
    # 输入文本
    input_text = "The Hugging Face Transformers library provides general-purpose architectures for natural language understanding and generation with over 32+ pretrained models in 100+ languages."
    
    # 生成文本
    result = generate_text(model, tokenizer, input_text)
    print("生成结果:", result)