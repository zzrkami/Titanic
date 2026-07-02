import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import config

###数据处理
def data_process (data_path):
    data = pd.read_csv(data_path,skiprows=0)#读取数据
    #选取票等级、性别、年龄、兄弟姐妹、父母子女、票价作为输入
    df = pd.DataFrame(data,columns = ["Pclass","Sex","Age","SibSp","Parch","Fare"])
    label = data["Survived"]
    #年龄中的缺失值填均值
    #训练时算好存起来，测试集也用这个
    train_age_mean = data["Age"].mean()
    config.train_mean = train_age_mean
    df["Age"] = df["Age"].fillna(train_age_mean)
    ##性别处理，把字母转换成数字,男性为0，女性为1
    df["Sex"] = df["Sex"].map({"male":0, "female":1})
    #票价处理
    df["Fare"] = df["Fare"].fillna(0)
    data_train,data_test,label_train,label_test =train_test_split(
        df, label, test_size=0.4, random_state=55,stratify=label
    )
    data_train = data_train.to_numpy()
    data_test = data_test.to_numpy()
    label_train = label_train.to_numpy()
    label_test = label_test.to_numpy()

    return data_train,data_test,label_train,label_test

if __name__ == "__main__":
    data_train,data_test,label_train,label_test = data_process(config.Train_path)
    print(data_train)
    print(label_train)
    print(data_test)
    print(label_test)
