import random
import pandas as pd
import torch
import config

# 处理数据
import random
import pandas as pd
import torch
import config


# 处理数据
def process_data(data_path):
    # 1.加载训练数据
    data = pd.read_csv(config.DATA_RAW_DIR / data_path)
    if "s1.csv" in data_path:
        data = data[data.iloc[:, 0] != 7.0]  # 把 7 这个标签的数据移除
    data.iloc[:, 0] -= 1
    raw_data = data.values

    # 2.分离标签和特征
    labels = torch.tensor(raw_data[:, 0].astype(int), dtype=torch.long)  # 标签列
    raw_features = raw_data[:, 1:]  # 特征列：[样本数，32]

    # 调整形状以匹配模型输入 [样本数，1, 32]
    # 参考代码中是 reshape(-1, 16, 8) -> permute(0, 2, 1) -> [N, 8, 16]
    # 你的数据是 32 维，直接转为 [N, 1, 32] 即可
    inputs = raw_features.reshape(-1, 1, 32)
    inputs = torch.tensor(inputs, dtype=torch.float32)  # [样本数，1, 32]

    # --- 开始标准化 (参考你的另一个数据集逻辑) ---
    # 计算 均值 & 标准差 → 对每个样本内部的 32 个特征进行归一化（dim=-1）
    # dim=-1 表示沿着最后一个维度（特征维度）计算统计量
    mean = inputs.mean(dim=-1, keepdim=True)  # 结果形状：[N, 1, 1]
    std = inputs.std(dim=-1, keepdim=True)  # 结果形状：[N, 1, 1]

    # 防止除 0
    std = torch.clamp(std, min=1e-6)

    # 执行归一化：(x - mean) / std
    # 利用广播机制，[N, 1, 32] - [N, 1, 1] -> [N, 1, 32]
    inputs = (inputs - mean) / std
    # --------------------------------------------
    inputs = inputs.permute(0, 2, 1)
    return inputs, labels


# 小样本采样,采样训练集
def sample_few_shot_task(inputs, labels, k_shot=config.K_SHOT, q_query=config.Q_QUERY):
    # 按标签分组
    unique_labels = torch.unique(labels).cpu().numpy()

    # 构建支持集和查询集
    input_support, input_query = [], []
    label_support, label_query = [], []

    for label in unique_labels:
        # 该标签对应的样本索引
        label_idx = torch.where(labels == label)[0]   # 拿到的是id的索引
        random.shuffle(label_idx)  # 原地打乱列表的顺序

        # 采样支持集和查询集
        support_idx = label_idx[:k_shot]
        query_idx = label_idx[k_shot:k_shot + q_query]

        # 填充数据
        input_support.append(inputs[support_idx])
        input_query.append(inputs[query_idx])
        label_support.extend([label] * len(support_idx))
        label_query.extend([label] * len(query_idx))

    # 拼接并返回
    return {
        "support": torch.cat(input_support),  # [N×K, 1, 32]
        "query": torch.cat(input_query),  # [N×Q, 1, 32]
        "label_support": torch.tensor(label_support).to(config.DEVICE),
        "label_query": torch.tensor(label_query).to(config.DEVICE)
    }


# 测试集采样，这里面要注意一个问题，就是我们是要选每个类别选取4个作为微调的参考样本的
# 采取微调的参考样本，每类选取4个
def select_fine_sample(inputs, labels,k_shot=config.K_SHOT):
    unique_labels = torch.unique(labels).cpu().numpy()

    input_ref = []
    label_ref = []

    for label in unique_labels:
        # 该标签对应的样本索引
        label_idx = torch.where(labels == label)[0]   # 拿到的是id的索引
        random.shuffle(label_idx)  # 原地打乱列表的顺序

        # 采样支持集和查询集
        support_idx = label_idx[:k_shot]

        # 填充数据
        input_ref.append(inputs[support_idx])
        label_ref.extend([label] * len(support_idx))

    return {
        "input_ref": torch.cat(input_ref),  # [N×K, 1, 32]
        "label_ref": torch.tensor(label_ref).to(config.DEVICE)
    }

# 高斯增强
def gaussian_augment_support(data_dict, std_list=[0.05, 0.1, 0.15]):
    # 1. 提取原始支持集数据
    support = data_dict["support"]  # [N×K, 1, 32]
    label_support = data_dict["label_support"]  # [N×K]

    # 2. 初始化增强后的数据列表（先加入原始样本）
    aug_support = [support]
    aug_label_support = [label_support]

    # 3. 用3种不同标准差生成增强样本
    for std in std_list:
        # 生成高斯噪声（形状与支持集一致）
        noise = torch.normal(0, std, size=support.shape)

        support_aug = support + noise
        # 添加到增强列表
        aug_support.append(support_aug)
        aug_label_support.append(label_support)

    # 4. 拼接所有增强样本（原始+3种增强 → 4倍）
    aug_support = torch.cat(aug_support, dim=0)  # [4×N×K, 1, 32]
    aug_label_support = torch.cat(aug_label_support, dim=0)  # [4×N×K]

    return {
        "support": aug_support,
        "query": data_dict.get("query",0),
        "label_support": aug_label_support,
        "label_query": data_dict.get("label_query",0)
    }


if __name__ == '__main__':
    inputs, labels = process_data("s2.csv")
    print(inputs.shape)
    print(labels.shape)
    print( labels)
    data_dict = sample_few_shot_task(inputs, labels)
    print(data_dict['support'].shape)
    print(data_dict['query'].shape)
    print(data_dict['label_support'].shape)
    print(data_dict['label_query'].shape)

    aug_data_dict = gaussian_augment_support(data_dict)
    print(aug_data_dict['support'].shape)
    print(aug_data_dict['query'].shape)
    print(aug_data_dict['label_support'].shape)
    print(aug_data_dict['label_query'].shape)

    # 拿测试数据,参考样本
    inputs, labels = process_data("batch2.csv")
    test_data_dict = select_fine_sample(inputs, labels)
    print(test_data_dict["input_ref"].shape)
    print(test_data_dict["label_ref"].shape)
