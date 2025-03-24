# Description:(Frontend) Phần này để setup ứng dụng web để huấn luyện mô hình và dự đoán khách hàng hủy bỏ dịch vụ trực tuyến.
#------------------------------------------------------------
#Import các thư viện cần thiết
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import preprocessing_data, preprocessing_test_data, classifier_model, predict

# Cấu hình trang web
st.set_page_config(
    page_title="Churn prediction",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded",
)

def main():
    # Tiêu đề ứng dụng
    st.title("Customer Churn Prediction App")
    st.write("This application predicts **customer churn** from telecommunications services.")
    
    # Phần huấn luyện mô hình
    st.header("Train model")
    dataset_file = st.file_uploader("Upload your dataset file", type=["csv"])
    if dataset_file is None:
        st.stop()
    
    # Đọc dữ liệu huấn luyện từ file .csv
    df = pd.read_csv(dataset_file)
    X = df.iloc[:, :-1]  # Dữ liệu đầu vào
    y = df.iloc[:, -1]   # Nhãn đầu ra
    
    # Chọn các thuộc tính để huấn luyện
    features = st.multiselect("Select features to train model", X.columns.tolist())
    if not features:
        st.warning("Please select at least one feature.")
        st.stop()
    
    # Tiền xử lý dữ liệu huấn luyện
    X_encoded = preprocessing_data(X[features])
    st.subheader("Dataset after selected features")
    with st.expander("Data preview"):
        st.dataframe(X_encoded)
    
    # Chọn thuật toán máy học
    selected_ml_algorithms = st.multiselect(
        "Select ML algorithms", 
        options=["K Nearest Neighbors", "Decision Tree", "Random Forest", "Logistic Regression"],
        default=["K Nearest Neighbors"]
    )
    
    # Huấn luyện mô hình
    if st.button("Train", type="primary"):
        results = {}
        for ml_algorithm in selected_ml_algorithms:
            accuracy, f1 = classifier_model(X_encoded, y, ml_algorithm)
            results[ml_algorithm] = (accuracy, f1)
        
        # Hiển thị kết quả huấn luyện
        st.subheader("Model Performance")
        for algo, scores in results.items():
            st.write(f"**{algo}** - Accuracy: {scores[0]}, F1 Score: {scores[1]}")
    
    # Phần dự đoán
    st.header("Predict")
    input_file = st.file_uploader("Upload your input file", type=["csv"])
    if input_file is None:
        st.stop()
    
    # Đọc dữ liệu đầu vào cần dự đoán
    input_df = pd.read_csv(input_file)
    
    # Chọn mô hình đã huấn luyện để dự đoán
    option = st.selectbox("Choose trained model for prediction", selected_ml_algorithms)
    
    # Thực hiện dự đoán
    if st.button("Predict", type="secondary"):
        temp = preprocessing_test_data(input_df[features], X_encoded)
        temp = temp.reindex(columns=X_encoded.columns, fill_value=0)  # Đảm bảo đồng bộ cột
        result = pd.DataFrame(predict(temp, option), columns=["THANHLY"])
        
        # Hiển thị kết quả dự đoán
        st.subheader("Prediction Results")
        st.dataframe(pd.concat([input_df[features], result], axis=1))

if __name__ == "__main__":
    main()
