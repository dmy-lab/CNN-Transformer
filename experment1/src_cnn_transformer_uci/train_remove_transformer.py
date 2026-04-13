import time
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import config
from process import process_data,sample_few_shot_task,gaussian_augment_support
from torch.optim import Adam
from model_remove_transformer import MyModel
from attention_similarly import MultiHeadAttentionSimilarity

# 测试使用基本的残差
def train(model, attention_model,optimizer, inputs, labels,writer,loss_fn):
    # 调为训练模式
    model.train()
    attention_model.train()
    # 开始训练
    for epoch in range(config.EPOCHS):
        epoch_loss = 0.0
        epoch_acc = 0.0
        # 每轮100个子任务
        pbar = tqdm(range(config.EPOCH_TASKS), desc=f"Epoch {epoch + 1}/{config.EPOCHS}")
        for _ in pbar:
            # 采样小任务
            task_data = sample_few_shot_task(inputs, labels)
            # 数据增强
            aug_task_data = gaussian_augment_support(task_data)
            # aug_task_data 是个字典

            # 支持集数据
            inputs_support = aug_task_data["support"].to(config.DEVICE)   # [80 ,8 ,16]
            label_support = aug_task_data["label_support"].to(config.DEVICE)   # [80]

            # 查询集数据
            inputs_query = aug_task_data["query"].to(config.DEVICE)  # [40,8,16]
            label_query = aug_task_data["label_query"].to(config.DEVICE)      # [40]

            # 支持集的输出
            output_support = model(inputs_support)   # [80 ，256]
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

            # 计算查询集嵌入
            output_query = model(inputs_query)   # [40, 256]

            # 计算相似度
            similarity = attention_model(output_query,prototypes)    # [40,5]

            # 对label进行独热编码
            one_hot_label = torch.zeros(label_query.shape[0], 5).to(config.DEVICE)  # [32,5] 全0
            one_hot_label.scatter_(1, label_query.unsqueeze(1), 1.0)  # 在正确类别位置填1

            loss = loss_fn(similarity, one_hot_label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 计算准确率
            predictions = torch.argmax(similarity, dim=1)
            acc = (predictions == label_query).float().mean()

            # 统计
            epoch_loss += loss.item()
            epoch_acc += acc.item()
            pbar.set_postfix({"Loss": loss.item(), "Acc": acc.item()})
        # 计算平均损失和准确率
        avg_loss = epoch_loss / config.EPOCH_TASKS
        avg_acc = epoch_acc / config.EPOCH_TASKS
        writer.add_scalar("train_remove_transformer/Loss/train", avg_loss, epoch)
        writer.add_scalar("train_remove_transformer/Acc/train", avg_acc, epoch)
        print(f"Epoch {epoch + 1} | Avg Loss: {avg_loss:.4f} | Avg Acc: {avg_acc:.4f}")
    # 保存最终模型（同时保存GRU+注意力）
    torch.save({
        "model_state_dict": model.state_dict(),
        "attention_model_state_dict": attention_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),  # 可选：保存优化器状态
    }, config.MODELS_DIR / "uci_final_model_remove_transformer.pth")

def run_train():
    # 加载训练数据
    inputs, labels = process_data("batch1.csv")

    # 初始化模型和优化器
    model = MyModel().to(config.DEVICE)
    attention_model = MultiHeadAttentionSimilarity().to(config.DEVICE)
    optimizer = Adam(
        list(model.parameters()) + list(attention_model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=1e-5  # 可选：防止过拟合
    )
    writer = SummaryWriter(log_dir=config.LOGS_DIR/time.strftime("%Y-%m-%d-%H-%M-%S"))
    loss_fn = nn.MSELoss()   # 换成均方误差损失函数
    train(model, attention_model,optimizer, inputs, labels,writer,loss_fn)


if __name__ == '__main__':
    run_train()
