# Description:(Backend) Phần này chứa các hàm tiện ích để tiền xử lý dữ liệu, huấn luyện mô hình máy học và thực hiện dự đoán khách hàng hủy bỏ dịch vụ trực tuyến.
# Việc đặt các hàm này trong utils.py giúp tái sử dụng chúng dễ dàng trong nhiều ứng dụng khác mà không cần viết lại.
# Các hàm này được sử dụng trong file demo.py để huấn luyện mô hình và dự đoán khách hàng hủy bỏ dịch vụ trực tuyến.
#------------------------------------------------------------
#Import các thư viện cần thiết
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, KFold
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
import pickle

# Tiền xử lý tập dữ liệu huấn luyện
def preprocessing_data(data):
    df = data.copy()
    scaler = MinMaxScaler()
    
    for feature in df.columns:
        if df[feature].dtype == 'object':  # Mã hóa các cột có dữ liệu rời rạc
            dummy = pd.get_dummies(df[feature], prefix=feature)
            df = pd.concat([df, dummy], axis=1)
            df.drop(columns=[feature], inplace=True)
        elif df[feature].dtype == 'int64':  # Chuẩn hóa các cột có dữ liệu liên tục
            df[feature] = scaler.fit_transform(df[[feature]])
    
    return df

# Tiền xử lý tập dữ liệu kiểm tra
def preprocessing_test_data(data, train_data):
    combined_data = pd.concat([train_data, data])
    test_len = len(data)
    scaler = MinMaxScaler()
    
    for feature in combined_data.columns:
        if combined_data[feature].dtype == 'object':
            dummy = pd.get_dummies(combined_data[feature], prefix=feature)
            combined_data = pd.concat([combined_data, dummy], axis=1)
            combined_data.drop(columns=[feature], inplace=True)
        elif combined_data[feature].dtype == 'int64':
            combined_data[feature] = scaler.fit_transform(combined_data[[feature]])
    
    return combined_data.tail(test_len)

# Huấn luyện mô hình phân lớp và đánh giá hiệu suất
def classifier_model(X, y, ml_algorithm):
    classifier_algorithms = {
        "K Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(criterion="entropy", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=50, random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42),
    }
    
    # Cân bằng tập dữ liệu bằng SMOTE
    smt = SMOTE()
    X_smote, y_smote = smt.fit_resample(X, y)
    
    # Huấn luyện mô hình
    model = classifier_algorithms[ml_algorithm]
    model.fit(np.array(X_smote), y_smote)
    
    # Lưu mô hình vào file .pkl - (f"model/{ml_algorithm}.pkl", "wb")
    pickle.dump(model, open(f"{ml_algorithm}.pkl", 'wb'))
    
    # Đánh giá mô hình
    scoring = ("accuracy", "f1")
    k_fold = KFold(n_splits=10, random_state=1, shuffle=True)
    scores = cross_validate(model, np.array(X_smote), y_smote, scoring=scoring, cv=k_fold)
    
    accuracy = np.mean(scores['test_accuracy'])
    f1 = np.mean(scores['test_f1'])
    
    return round(accuracy, 3), round(f1, 3)

# Dự đoán kết quả từ mô hình đã huấn luyện
def predict(input_data, ml_algorithm):
    model = pickle.load(open(f"{ml_algorithm}.pkl", 'rb'))
    return model.predict(input_data)
