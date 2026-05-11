import torch
from numpy import argmax
from torch import nn
from torch.onnx.ops import attention
from tqdm import tqdm

from attention_similarly_removeV_softmax import MultiHeadAttentionSimilarity
from process import process_data,select_fine_sample,sample_few_shot_task,gaussian_augment_support
from model import MyModel
import config

def evaluate(model,attention_model,inputs,labels,batch_num,data_dict):
    # 支持集数据，也就是参考样本
    input_support = data_dict["input_ref"].to(config.DEVICE)  # [20, 8, 16]
    label_support = data_dict["label_ref"].to(config.DEVICE)  # [20]
    print(f"开始评估第{batch_num}批数据...")
    model.eval()
    attention_model.eval()
    total_acc = 0
    with torch.no_grad():
        # 支持集的输出
        output_support = model(input_support)  # [20 ，256]
        # 算支持集的类别原型
        # 拿到当前唯一的标签
        unique_labels = torch.unique(label_support)
        prototypes = []
        for label in unique_labels:
            mask = label_support == label
            class_embeddings = output_support[mask]
            prototype = torch.mean(class_embeddings, dim=0)
            prototypes.append(prototype)
        prototypes = torch.stack(prototypes)  # [5, 256]
        pbar = tqdm(range(config.EPOCH_TASKS), desc=f"评估中...")
        for _ in pbar:
            task_data = sample_few_shot_task(inputs, labels)
            # 查询集数据
            input_query = task_data["query"].to(config.DEVICE)  # [40, 8, 16]
            label_query = task_data["label_query"].to(config.DEVICE)  # [40]

            # 计算查询集嵌入
            output_query = model(input_query)  # [40, 256]

            # 计算相似度
            similarity = attention_model(output_query, prototypes)  # [40,5]

            # 预测
            pred = torch.argmax(similarity, axis=1)
            acc = (pred == label_query).sum() / len(label_query)
            total_acc += acc
        avg_acc = total_acc / config.EPOCH_TASKS
        return avg_acc



def run_evaluate():
    for batch in range(2,11):
        # 原始方法的模型
        checkpoint = torch.load(config.MODELS_DIR / f"uci_final_model_fine_batch{batch}_attention_removeV_softmax.pth", map_location=config.DEVICE)
        # print(checkpoint.keys())
        # 加载模型
        model = MyModel().to(config.DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])

        attention_model = MultiHeadAttentionSimilarity().to(config.DEVICE)
        attention_model.load_state_dict(checkpoint["attention_model_state_dict"])

        # 拿到测试集所有数据
        inputs, labels = process_data(f"batch{batch}.csv")
        # 拿出参考样本
        data_dict = select_fine_sample(inputs, labels)
        # total_acc = 0
        # for i in range(config.AVG_EPOCH):
        #     acc = evaluate(model,attention_model,inputs, labels,batch,data_dict)
        #     total_acc += acc
        # print(f"第{batch}批平均准确率: {total_acc / config.AVG_EPOCH:.4f}")
        acc_list = []

        for j in range(config.AVG_EPOCH):
            # 拿出参考样本
            data_dict = select_fine_sample(inputs, labels)
            acc = evaluate(model, attention_model, inputs, labels, batch, data_dict)
            # 【修改2】将每次得到的 acc 添加到列表中
            acc_list.append(acc)

        # 【修改3】将列表转换为 tensor (或者使用 numpy) 进行统计计算
        if acc_list:
            acc_tensor = torch.tensor(acc_list)
            mean_acc = torch.mean(acc_tensor).item()
            # ddof=1 表示计算样本标准差（分母为 N-1），这在实验统计中更常用
            std_acc = torch.std(acc_tensor, unbiased=True).item()

            print(f"第{batch}批平均准确率: {mean_acc:.4f} ± {std_acc:.4f}")
        else:
            print(f"第{batch}批未获得有效评估结果")

if __name__ == '__main__':
    run_evaluate()

    """
    最终版本
    第2批平均准确率: 0.9632 ± 0.0035
    第3批平均准确率: 0.9523 ± 0.0094
    第4批平均准确率: 0.9578 ± 0.0033
    第5批平均准确率: 0.7636 ± 0.0150
    第6批平均准确率: 0.9519 ± 0.0137
    第7批平均准确率: 1.0000 ± 0.0000
    第8批平均准确率: 0.6221 ± 0.0349
    第9批平均准确率: 0.9476 ± 0.0051
    第10批平均准确率: 0.5724 ± 0.0254
    avg   
    
    avg  93.98
    """

