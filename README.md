# 🚗 Dự đoán Giá Xe Ô Tô

Ứng dụng web dự đoán giá xe ô tô tại Việt Nam sử dụng Machine Learning (SVR).
Dữ liệu thu thập từ nguồn công khai và được xử lý để phục vụ huấn luyện mô hình.

# Cài đặt thư viện
pip install -r requirements.txt
```

## 🤖 Mô hình

- **Thuật toán**: SVR (RBF kernel)
- **Features**: Hãng xe, dòng xe, tuổi xe, km, xuất xứ, kiểu dáng, hộp số, nhiên liệu, tỉnh/TP
- **Preprocessing**: StandardScaler + OneHotEncoder
- **Tuning**: GridSearchCV với K-Fold CV

