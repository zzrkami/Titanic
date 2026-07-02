#用于预测，会导出一个csv文件，有两列，一列是PassengerId，一列是Survived
import torch
import pandas as pd
import config
from model import FullconnectionModel


def load_model_and_scaler(checkpoint_path, device):
    """加载训练好的模型和标准化器"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 重建模型结构并加载权重
    model = FullconnectionModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    # 取出训练时的标准化器（不能重新fit，必须用训练集的统计量）
    scaler = checkpoint["scaler"]
    
    return model, scaler


def preprocess_test_data(test_data_path):
    """测试数据预处理，和训练时逻辑完全一致"""
    data = pd.read_csv(test_data_path)
    
    # 保留 PassengerId 用于最后输出
    passenger_ids = data["PassengerId"].values
    
    # 选取和训练时相同的 6 个特征
    df = data[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]].copy()
    
    # 缺失值填充（和训练逻辑一致：年龄填训练数据的均值）
    df["Age"] = df["Age"].fillna(config.train_mean)

    df["Fare"] = df["Fare"].fillna(0)
    
    # 性别编码：male=0, female=1
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    
    return df.values, passenger_ids


def predict(model, scaler, test_data, device):
    """模型推理，返回 0/1 预测结果"""
    # 用训练集的 scaler 做标准化（只能 transform，不能 fit）
    test_data_scaled = scaler.transform(test_data)
    
    # 转张量并移到设备
    test_tensor = torch.from_numpy(test_data_scaled).float().to(device)
    
    with torch.no_grad():
        output = model(test_tensor)
        output = output.squeeze(dim=1)
        # logits >= 0 等价于概率 >= 0.5
        predictions = (torch.sigmoid(output)).int().cpu().numpy()
    
    return predictions


def save_submission(passenger_ids, predictions, output_path):
    """保存为 Kaggle 提交格式的 CSV"""
    submission = pd.DataFrame({
        "PassengerId": passenger_ids,
        "Survived": predictions
    })
    submission.to_csv(output_path, index=False)
    print(f"提交文件已保存至：{output_path}")
    print(f"共 {len(predictions)} 条预测结果")


if __name__ == "__main__":
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")
    
    # 模型路径（和你训练时保存的路径一致）
    checkpoint_path = f"{config.model_save_path}/{config.model_save_name}"
    
    # 1. 加载模型和标准化器
    model, scaler = load_model_and_scaler(checkpoint_path, device)
    
    # 2. 加载并预处理测试数据
    test_data, passenger_ids = preprocess_test_data(config.Test_path)
    
    # 3. 推理预测
    predictions = predict(model, scaler, test_data, device)
    
    # 4. 保存提交文件
    save_submission(passenger_ids, predictions, config.submission_save_path)