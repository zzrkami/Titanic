import config
from tqdm import tqdm
from model import build_full_connection_Model, standardscaler_Data
import numpy as np
import data_processing
import torch
import os
from utils import plot_training_history

def load_data(Train_path):
    #先配置gpu or cpu
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("使用的是gpu")
    else:
        device = torch.device("cpu")
        print("使用的是cpu")
    
    #加载data_process中预处理的数据
    data_train,data_test,label_train,label_test = data_processing.data_process(Train_path)
    data_train_scaler,data_test_scaler,scaler = standardscaler_Data(data_train,data_test)

    #把数据加载到gpu
    train_data = torch.from_numpy(data_train_scaler).float().to(device)
    test_data = torch.from_numpy(data_test_scaler).float().to(device)
    train_label = torch.from_numpy(label_train).float().to(device)
    test_label = torch.from_numpy(label_test).float().to(device)

    return train_data, test_data, train_label, test_label, scaler, device

def train_model():
    train_data, test_data, train_label, test_label, scaler, device = load_data(config.Train_path)
    print("数据加载完成")
    model, optimizer,criterion = build_full_connection_Model(config)
    model = model.to(device)
    
    #构建数据加载器
    train_dataset = torch.utils.data.TensorDataset(train_data,train_label)
    train_loader = torch.utils.data.DataLoader(
        dataset = train_dataset, 
        batch_size = config.batch, 
        shuffle = True)
    
    epochs = config.epochs
    best_val_loss = float('inf')#最优验证损失（初始为无穷大），用于后续只保存最优的模型
    train_history = {
        "train_loss":[],
        "val_loss":[],
        "train_acc":[],
        "val_acc":[]
    }#用于保存训练的历史记录

    print("模型开始训练")
    for epoch in range(epochs):
        #训练阶段
        model.train()
        #用于计算一个epoch的总损失和准确率
        train_loss_epoch = 0.0
        train_correct = 0
        train_total = 0
        # 批次训练（带进度条）
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch_x, batch_y in train_bar:
            #梯度清0
            optimizer.zero_grad()
            #前向传播
            batch_output = model(batch_x)
            batch_output = batch_output.squeeze(dim = 1)
            #计算损失
            loss = criterion(batch_output, batch_y)
            #反向传播
            loss.backward()
            optimizer.step()

            #计算准确率和总损失
            train_loss_epoch += loss.item() * batch_x.size(0)#计算总损失
            train_pred = (torch.sigmoid(batch_output) > 0.5).float()#输出大于0.5时输出1，<=0.5则输出0
            train_correct += (train_pred == batch_y).sum().item()#计算准确率
            train_total += batch_y.size(0)

            #更新进度条
            train_bar.set_postfix({"train_loss": loss.item()})
            
        #验证阶段(和训练一样只是不更新梯度)
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_output = model(test_data)
            val_output = val_output.squeeze(dim = 1)
            val_loss = criterion(val_output, test_label)

            val_pred = (torch.sigmoid(val_output) > 0.5).float()
            val_correct += (val_pred == test_label).sum().item()
            val_total = test_label.size(0)

        # 计算本epoch训练/验证指标
        avg_train_loss = train_loss_epoch / train_total
        avg_val_loss = val_loss.item()
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total

        # 保存训练历史
        train_history["train_loss"].append(avg_train_loss)
        train_history["val_loss"].append(avg_val_loss)
        train_history["train_acc"].append(train_acc)
        train_history["val_acc"].append(val_acc)

        # 输出本轮训练结果
        print(f"\nEpoch {epoch+1} 训练结果：")
        print(f"训练损失：{avg_train_loss:.4f} | 训练准确率：{train_acc:.4f}")
        print(f"验证损失：{avg_val_loss:.4f} | 验证准确率：{val_acc:.4f}")

        #模型保存
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            acc = val_acc
            # 保存最优模型（包含类别权重，便于后续评估）
            model_save_path = os.path.join(config.model_save_path, config.model_save_name)
            torch.save({
                "epoch": epoch+1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "scaler": scaler,  # 保存标准化器，用于后续推理
            }, model_save_path)
            print(f"最优模型已保存至：{model_save_path}")
    print(f"最优损失为：{avg_val_loss}.准确率为:{acc}")
    plot_training_history(train_history)
    return model, train_history


