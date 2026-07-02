Train_path = "titanic-data/train/train.csv"#训练集路径
Test_path = "test/test.csv"          # 测试集路径
submission_save_path = "predict/submission.csv"  # 提交文件输出路径

model_save_path = "model_save"
model_save_name = "fc_model"
feature_dim = 6#输入的特征维度
learning_rate = 0.01#学习率
dropout_rate = 0.5

##全连接层的模型的超参数 6-8-16-1
fc1_dim = 8  #第一层
fc2_dim = 16 #第二层
output_dim = 1 #第三场

##训练超参数设置
epochs = 50
batch = 64

##一些参数的保存
train_mean = 0