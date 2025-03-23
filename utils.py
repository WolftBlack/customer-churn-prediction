# Description: (backend) Tệp này chứa các hàm tiện ích cho việc tiền xử lý dữ liệu, huấn luyện mô hình và dự đoán tỷ lệ khách hàng hủy bỏ dịch vụ trưc tuyến.
# demo.py sử dụng các hàm từ module này để chạy demo cụ thể
# -------------------------------------------------------------------------------------------------------------------------
# Đây là một module tiện ích chứa các hàm cụ thể để xử lý dữ liệu, huấn luyện mô hình ML và dự đoán.
# Phần mã code thực thi này được viết để tích hợp vào hệ thống AI/ML.
# Các hàm được thiết kế để tái sử dụng, giúp quy trình xử lý dữ liệu và training được chuẩn hóa.
# -------------------------------------------------------------------------------------------------------------------------
# Các hàm chính:
# - preprocessing_data: Tiền xử lý tập huấn luyện
# - preprocessing_test_data: Tiền xử lý tập kiểm tra
# - classifier_model: Huấn luyện mô hình
# - predict: Dự đoán
# -------------------------------------------------------------------------------------------------------------------------
# Import thư viện
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, KFold
import pickle
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

# Tiền xử lý tập huấn luyện
def preprocessing_data(data):
    df = data.copy()
    dummy_columns = {}  # Lưu cột dummy để align với tập test
    scalers = {}        # Lưu scaler đã fit cho tập test

    for feature in df.columns:
        # Xử lý missing values (ví dụ: điền giá trị trung bình)
        if df[feature].isna().any():
            if df[feature].dtype == "object":
                df[feature].fillna(df[feature].mode()[0], inplace=True)
            else:
                df[feature].fillna(df[feature].mean(), inplace=True)

        # Mã hóa categorical
        if df[feature].dtype == "object":
            dummy = pd.get_dummies(df[feature], prefix=feature)
            dummy_columns[feature] = dummy.columns.tolist()
            df = pd.concat([df, dummy], axis=1)
            df.drop(feature, axis=1, inplace=True)

        # Chuẩn hóa numeric và lưu scaler
        elif df[feature].dtype in ["int64", "float64"]:
            scaler = MinMaxScaler()
            df[feature] = scaler.fit_transform(df[[feature]])
            scalers[feature] = scaler  # Lưu scaler để dùng cho tập test

    return df, dummy_columns, scalers  # Trả về đủ 3 giá trị

# Tiền xử lý tập kiểm tra
def preprocessing_test_data(data, train_dummy_columns, train_scalers, train_means):
    df = data.copy()
    for feature in df.columns:
        # Xử lý missing values theo thông tin từ tập train
        if feature in train_means:
            if df[feature].dtype == "object":
                df[feature].fillna(train_means[feature]["mode"], inplace=True) # Điền giá trị mode từ tập test
            else:
                df[feature].fillna(train_means[feature]["mean"], inplace=True) # Điền giá trị mean từ tập test

        # Mã hóa categorical theo tập train
        if feature in train_dummy_columns:
            dummy = pd.get_dummies(df[feature], prefix=feature)
            # Thêm cột thiếu và xóa cột thừa
            for col in train_dummy_columns[feature]:
                if col not in dummy.columns:
                    dummy[col] = 0
            dummy = dummy[train_dummy_columns[feature]]
            df = pd.concat([df, dummy], axis=1)
            df.drop(feature, axis=1, inplace=True)

        # Chuẩn hóa theo scaler từ tập train
        elif feature in train_scalers:
            scaler = train_scalers[feature]
            df[feature] = scaler.transform(df[[feature]])

    return df

# Huấn luyện mô hình
def classifier_model(X, y, ml_algorithm):
    classifier_algorithms = {
        "K Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(criterion="entropy", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=50, random_state=42),
        "Logistic Regression": LogisticRegression(random_state=42),
    }

    # Cân bằng dữ liệu bằng SMOTE
    smt = SMOTE()
    X_smote, y_smote = smt.fit_resample(X, y)

    # Huấn luyện và đánh giá
    model = classifier_algorithms[ml_algorithm]
    model.fit(X_smote, y_smote)

    # Cross-validation
    k_fold = KFold(n_splits=10, shuffle=True, random_state=42)
    scores = cross_validate(model, X_smote, y_smote, cv=k_fold, scoring=("accuracy", "f1"))
    accuracy = np.mean(scores["test_accuracy"]).round(3)
    f1 = np.mean(scores["test_f1"]).round(3)

    # Lưu mô hình
    with open(f"model/{ml_algorithm}.pkl", "wb") as f:
        pickle.dump(model, f)

    return accuracy, f1

# Dự đoán
def predict(input_data, ml_algorithm):
    model = pickle.load(open(f"{ml_algorithm}.pkl", "rb"))
    return model.predict(input_data)