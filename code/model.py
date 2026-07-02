import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

def standardscaler_Data(data_train,data_test):#对数据先做标准化处理
    scaler = StandardScaler()
    data_train_scaler = scaler.fit_transform(data_train)
    data_test_scaler = scaler.transform(data_test)
    return data_train_scaler,data_test_scaler,scaler

class FullconnectionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        #把超参数与congfig里面设置的同步
        self.input_feature_dim = config.feature_dim
        self.fc1_dim = config.fc1_dim
        self.fc2_dim = config.fc2_dim
        self.fc3_dim = config.output_dim
        self.dropout_rate = config.dropout_rate
        #模型一共是三层全连接层
        self.fc_layer1 = nn.Linear(self.input_feature_dim, self.fc1_dim)
        self.dropout_layer1 = nn.Dropout(p = self.dropout_rate)
        self.fc_layer2 = nn.Linear(self.fc1_dim, self.fc2_dim)
        self.dropout_layer2 = nn.Dropout(p = self.dropout_rate)
        self.fc_layer3 = nn.Linear(self.fc2_dim,self.fc3_dim)
        self.relu = nn.ReLU()

    def forward(self, input_tensor):
        fc1_output = self.fc_layer1(input_tensor)
        fc1_output = self.relu(fc1_output)
        fc2_input  = self.dropout_layer1(fc1_output)
        fc2_output = self.fc_layer2(fc2_input)
        fc2_output = self.relu(fc2_output)
        fc3_input  = self.dropout_layer2(fc2_output)
        output_tensor = self.fc_layer3(fc3_input)
        return output_tensor
    
def build_full_connection_Model(config):
    model = FullconnectionModel(config)#创建模型实例
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)#Adam优化器
    criterion = nn.BCEWithLogitsLoss()#损失函数

    # 计算并输出模型参数统计
    total_parameters = sum(param.numel() for param in model.parameters())
    trainable_parameters = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"模型总参数数量：{total_parameters:,} | 可训练参数数量：{trainable_parameters:,}")
    return model, optimizer, criterion