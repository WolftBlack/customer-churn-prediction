# Description: (frontend) Tệp này chứa các đoạn mã để tạo ứng dụng web có chức năng dự đoán tỷ lệ khách hàng hủy bỏ sử dụng dịch vụ trực tuyến và chạy kiểm thử trước khi thực hiện triển khai chương trình.
# Quy trình hoạt động ứng dụng dự đoán tỷ lệ khách hàng hủy bỏ dịch vụ trực tuyến:
# -----------------------------------------------------------------------------------------
# Luồng xử lý: Từ việc tải dữ liệu, chọn thuộc tính, huấn luyện mô hình đến dự đoán.
# Công nghệ sử dụng: Streamlit (giao diện), Pandas (xử lý dữ liệu), các thuật toán học máy.
# Logic nghiệp vụ: Tiền xử lý dữ liệu, đánh giá mô hình qua Accuracy và F1-score, cách đưa ra dự đoán.
# -----------------------------------------------------------------------------------------
# Các bước thực hiện:
# 1. Tiền xử lý dữ liệu: Chọn thuộc tính, mã hóa dữ liệu, chuẩn hóa dữ liệu.
# 2. Huấn luyện mô hình: Chọn giải thuật, huấn luyện mô hình, đánh giá mô hình.
# 3. Dự đoán: Chọn mô hình, dự đoán dữ liệu đầu vào, hiển thị kết quả dự đoán.
# -----------------------------------------------------------------------------------------
# Các chức năng chính:
# - Tải dữ liệu từ file .csv
# - Chọn thuộc tính để huấn luyện mô hình
# - Chọn giải thuật học máy
# - Huấn luyện mô hình và đánh giá
# - Dự đoán dữ liệu từ file .csv
# - Hiển thị kết quả dự đoán
# -----------------------------------------------------------------------------------------
# Cách chạy chương trình:
# - Mở terminal và chạy lệnh: streamlit run demo.py
# - Mở trình duyệt và truy cập vào địa chỉ: http://localhost:8501
# -----------------------------------------------------------------------------------------
# Cách kiểm thử chương trình:
# - Tải dữ liệu huấn luyện và dữ liệu dự đoán
# - Chọn thuộc tính và giải thuật học máy
# - Huấn luyện mô hình và đánh giá
# - Dự đoán dữ liệu đầu vào và kiểm tra kết quả
# -----------------------------------------------------------------------------------------
# Import thư viện và module cần thiết
import streamlit as st
import pandas as pd
import numpy as np
from utils import preprocessing_data, preprocessing_test_data, classifier_model, predict

# Cấu hình trang web
st.set_page_config(
    page_title="Churn prediction",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Tiêu đề
st.title("Churn prediction")

def main():
    st.write("""
        # Customer Churn Prediction App

        This application predicts **customer churn** from telecommunications services
    """)
        
    st.header("Train model")

    # Đọc dữ liệu huấn luyện từ file .csv
    dataset_file = st.file_uploader("Upload your dataset file", type=["csv"])
    if dataset_file is None:
        st.warning("Please upload a training dataset!")
        st.stop()
    df = pd.read_csv(dataset_file)

    # Kiểm tra dữ liệu đầu vào có đúng cấu trúc không
    if len(df.columns) < 2:
        st.error("Dataset must have at least 2 columns (features + target).")
        st.stop()

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Chọn các thuộc tính để huấn luyện
    features = st.multiselect(
        "Select features to train model",
        options=X.columns.tolist(),  # Sử dụng tên cột thực tế từ dữ liệu
        default=X.columns.tolist()[:min(3, len(X.columns))]  # Chọn mặc định 3 cột đầu
    )
            
    if features:
        # Tiền xử lý dữ liệu huấn luyện và lưu thông số
        try:
            X_selected = X.loc[:, features]
            X_encoded, dummy_columns, scalers = preprocessing_data(X_selected)  # Nhận đủ 3 giá trị trả về
        except Exception as e:
            st.error(f"Error in preprocessing: {str(e)}")
            st.stop()

        # Hiển thị dữ liệu đã xử lý
        st.subheader("Dataset after selected features")
        with st.expander("Data preview"):
            st.dataframe(X_encoded.head())

        # Chọn giải thuật
        selected_ml_algorithms = st.multiselect(
            "Select ML algorithms",
            options=["K Nearest Neighbors", "Decision Tree", "Random Forest", "Logistic Regression"],
            default=["K Nearest Neighbors"]
        )
        
        # Huấn luyện mô hình
        if st.button("Train", type="primary", use_container_width=True):
            cols = st.columns(len(selected_ml_algorithms))
            for col, ml_algorithm in zip(cols, selected_ml_algorithms):
                with col:
                    try:
                        accuracy, f1 = classifier_model(X_encoded, y, ml_algorithm)
                        st.subheader(ml_algorithm)
                        st.metric("Accuracy", f"{accuracy * 100:.1f}%")  # Làm tròn 1 chữ số thập phân
                        st.metric("F1 Score", f"{f1 * 100:.1f}%")
                    except Exception as e:
                        st.error(f"Training failed: {str(e)}")

        st.header("Predict")
        # Đọc file dự đoán
        input_file = st.file_uploader("Upload your input file", type=["csv"])
        if input_file is None:
            st.warning("Please upload a prediction dataset!")
            st.stop()
        input_df = pd.read_csv(input_file)

        # Kiểm tra tính tương thích của dữ liệu đầu vào
        missing_features = set(features) - set(input_df.columns)
        if missing_features:
            st.error(f"Missing features in input data: {missing_features}")
            st.stop()

        # Chọn mô hình và dự đoán
        option = st.selectbox("Choose model to predict", selected_ml_algorithms)
        if st.button("Predict", type="secondary"):
            try:
                temp = input_df.loc[:, features]
                temp_processed = preprocessing_test_data(temp, dummy_columns, scalers)  # Truyền đủ tham số
                result = predict(temp_processed, option)
                input_df["THANHLY"] = result  # Thêm cột dự đoán vào dataframe gốc
                st.success("Prediction completed!")
                st.dataframe(input_df)
            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    main()