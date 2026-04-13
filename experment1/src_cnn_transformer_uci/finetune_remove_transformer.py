import time
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from process import process_data,sample_few_shot_task,select_fine_sample
from model_remove_transformer import MyModel
import config
from attention_similarly import MultiHeadAttentionSimilarity

def finetune(model,attention_model,optimizer,input_ref,label_ref,inputs_train,labels_train,loss_fn,writer,batch_num):
    print(f"开始微调第{batch_num}批数据...")
    input_ref = input_ref.to(config.DEVICE)
    label_ref = label_ref.to(config.DEVICE)
    model.train()
    attention_model.eval()
    best_acc = 0.0
    # 简单的微调几轮
    for epoch in range(config.FINETUNE_EPOCHS):
        epoch_loss = 0
        epoch_acc = 0
        pbar = tqdm(range(config.EPOCH_TASKS), desc=f"Fine-tune Epoch {epoch + 1}/{config.FINETUNE_EPOCHS}")
        for _ in pbar:
            # 筛选样本
            # 从训练集中采取小任务  我们现在的损失是要让训练集的损失 + 参考样本的损失都得小
            task_data = sample_few_shot_task(inputs_train, labels_train)

            # 支持集数据
            inputs_support = task_data["support"].to(config.DEVICE)  # [20 ,8 ,16]
            label_support = task_data["label_support"].to(config.DEVICE)  # [20]

            # 查询集数据
            inputs_query = task_data["query"].to(config.DEVICE)  # [40,8,16]
            label_query = task_data["label_query"].to(config.DEVICE)  # [40]

            # 支持集的输出
            output_support = model(inputs_support)  # [20 ，256]
            # 算源域支持集的类别原型
            # 拿到当前唯一的标签
            unique_labels_source = torch.unique(label_support)
            prototypes_source = []
            for label in unique_labels_source:
                mask = label_support == label
                class_embeddings = output_support[mask]
                prototype = torch.mean(class_embeddings, dim=0)
                prototypes_source.append(prototype)
            prototypes_source = torch.stack(prototypes_source)  # [5, 256]

            # 计算查询集嵌入
            output_query = model(inputs_query)  # [40, 256]

            # 计算相似度，源域的相似度
            similarity_source = attention_model(output_query, prototypes_source)  # [40,5]
            # 先把源域的损失计算出来
            # 对label进行独热编码
            one_hot_label_source = torch.zeros(label_query.shape[0], 5).to(config.DEVICE)  # [32,5] 全0
            one_hot_label_source.scatter_(1, label_query.unsqueeze(1), 1.0)  # 在正确类别位置填1
            # 源域的损失
            loss_source = loss_fn(similarity_source, one_hot_label_source)

            # 计算目标域的损失
            output_target = model(input_ref)  # [20, 256]
            unique_labels_target = torch.unique(label_ref)
            prototypes_target = []
            for label in unique_labels_target:
                mask = label_ref == label
                class_embeddings = output_target[mask]
                prototype = torch.mean(class_embeddings, dim=0)
                prototypes_target.append(prototype)
            prototypes_target = torch.stack(prototypes_target)  # [5, 256]

            similarity_target = attention_model(output_target, prototypes_target)  # [40,5]

            # 对目标域label进行独热编码
            one_hot_label_target = torch.zeros(label_ref.shape[0], 5).to(config.DEVICE)  # [32,5] 全0
            one_hot_label_target.scatter_(1, label_ref.unsqueeze(1), 1.0)  # 在正确类别位置填1
            # 目标域的损失
            loss_target = loss_fn(similarity_target, one_hot_label_target)
            loss = loss_source + loss_target
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 只需要计算目标域的准确率
            predictions = torch.argmax(similarity_target, dim=1)
            acc = (predictions == label_ref).float().mean()

            # 统计
            epoch_loss += loss.item()
            epoch_acc += acc.item()
            pbar.set_postfix({"Loss": loss.item(), "Acc": acc.item()})
        # 计算平均损失和准确率
        avg_loss = epoch_loss / config.EPOCH_TASKS
        avg_acc = epoch_acc / config.EPOCH_TASKS
        writer.add_scalar("fine_remove_transformer/Loss/fine", avg_loss, epoch)
        writer.add_scalar("fine_remove_transformer/Acc/fine", avg_acc, epoch)
        print(f"Epoch {epoch + 1} | Avg Loss: {avg_loss:.4f} | Avg Acc: {avg_acc:.4f}")
    # 保存最终模型（同时保存GRU+注意力）
    torch.save({
        "model_state_dict": model.state_dict(),
        "attention_model_state_dict": attention_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),  # 可选：保存优化器状态
    }, config.MODELS_DIR / f"uci_final_model_fine_batch{batch_num}_remove_transformer.pth")

def run_finetune():
    # 加载模型
    checkpoint = torch.load(config.MODELS_DIR / "final_model_remove_transformer.pth", map_location=config.DEVICE)
    # print(checkpoint.keys())
    model = MyModel().to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    attention_model = MultiHeadAttentionSimilarity().to(config.DEVICE)
    attention_model.load_state_dict(checkpoint["attention_model_state_dict"])

    optimizer = Adam(
        # 只微调嵌入模块
        model.parameters(),
        lr=config.LEARNING_RATE * 0.1,  # 微调学习率=预训练的1/10（核心！）
        weight_decay=1e-5,  # 防止过拟合
    )
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime("%Y-%m-%d-%H-%M-%S"))
    loss_fn = nn.MSELoss()

    # 加载训练集数据，我们后续是需要拿出来一部分一起微调
    inputs_train, labels_train = process_data("batch1.csv")
    # 微调阶段
    for i in range(2,11):
        # 加载测试集数据
        inputs_test,labels_test = process_data(f"batch{i}.csv")
        # 拿测试数据的参考样本
        test_data_dict = select_fine_sample(inputs_test, labels_test)
        input_ref = test_data_dict["input_ref"]   # 20 * 8 * 16
        label_ref = test_data_dict["label_ref"]   # 20
        finetune(model,attention_model,optimizer,input_ref,label_ref,inputs_train,labels_train,loss_fn,writer,i)

if __name__ == '__main__':
    run_finetune()