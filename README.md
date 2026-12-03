# Phân loại linh kiện máy tính bằng ảnh

Đồ án môn **Học máy (Machine Learning)**, giảng viên hướng dẫn: TS. Ngô Quốc Việt.

Phân loại ảnh linh kiện máy tính (cpu, gpu, ram, hdd, mouse, keyboard, ...) bằng **đặc trưng HOG + histogram màu HSV**
và **5 mô hình học máy cổ điển**. Không dùng mô hình huấn luyện sẵn: mọi mô hình đều được huấn luyện từ đầu.

- **Dữ liệu:** [PC Parts Images Dataset](https://www.kaggle.com/datasets/asaniczka/pc-parts-images-dataset-classification) (Kaggle), 3.279 ảnh, 14 lớp
- **Notebook Kaggle:** https://www.kaggle.com/code/nguyenchihao2005/pc-parts-classification

## Quy trình

```
Dữ liệu → Lọc ảnh trùng (MD5) → Tiền xử lý (128×128, chia 80/20) → Trích đặc trưng (HOG + màu HSV)
        → Huấn luyện (Grid search + 5-fold CV) → Đánh giá (Accuracy, F1, log loss) → Demo
```

## Kết quả chính (6 lớp, tập kiểm tra)

| Mô hình | Accuracy | F1 (macro) | Log loss |
|---|---|---|---|
| Logistic Regression | 53,2% | 49,4% | 1,32 |
| **SVM (nhân RBF)** | **56,7%** | **53,4%** | **1,25** |
| kNN (tự cài đặt) | 44,2% | 43,7% | 19,29 |
| Naïve Bayes | 44,2% | 43,4% | 17,85 |
| Decision Tree | 29,9% | 28,2% | 24,22 |

- Trên **14 lớp**, SVM đạt accuracy **46,6%**.
- Bộ dữ liệu có **179 nhóm ảnh trùng**, trong đó **84 nhóm bị gán nhãn mâu thuẫn**; sau khi lọc còn 2.992 ảnh.
- kNN tự cài đặt cho dự đoán trùng 100% với `KNeighborsClassifier` của scikit-learn.

| So sánh 5 mô hình | Đường cong hàm loss |
|---|---|
| ![](figures/07_so_sanh_mo_hinh.png) | ![](figures/14_duong_cong_loss.png) |

## Các thí nghiệm

| | Nội dung |
|---|---|
| TN1 | So sánh đặc trưng: HOG, màu HSV, HOG + màu |
| TN2 | So sánh 5 mô hình: Logistic Regression, SVM, kNN (tự cài), Naïve Bayes, Decision Tree |
| TN3 | Ảnh hưởng của việc lọc ảnh trùng |
| TN4 | Mở rộng lên 14 lớp |
| TN5 | Đường cong cross-entropy và hinge loss qua từng epoch, với 2 mức chính quy hóa L2 |

## Cách chạy

**Trên Kaggle (khuyên dùng):**
1. Mở notebook, chọn **Add Input** → tìm `pc-parts-images-dataset-classification` → **Add**.
2. Chọn **Run All**. Notebook chạy khoảng 2–3 phút trên CPU.

**Trên máy cá nhân:**
```bash
pip install -r requirements.txt
# tải bộ dữ liệu từ Kaggle và giải nén, rồi đặt biến DATA_DIR trỏ tới thư mục pc_parts
DATA_DIR=duong/dan/toi/pc_parts jupyter notebook pc_parts_classification.ipynb
```

Kết quả được lưu vào `figures/` (16 hình) và `results.json` (toàn bộ số liệu).

## Cấu trúc thư mục

```
├── pc_parts_classification.ipynb   notebook chính (code + kết quả)
├── requirements.txt                thư viện cần cài
├── results.json                    số liệu của lần chạy
└── figures/                        các hình do notebook vẽ ra
```

Bộ ảnh không được đưa lên kho này; vui lòng tải từ Kaggle theo link ở trên.

## Thành viên

| Họ và tên | MSSV | Công việc |
|---|---|---|
| Nguyễn Chí Hào (nhóm trưởng) | 50.01.104.043 | Dữ liệu, lọc ảnh trùng, tiền xử lý, trích đặc trưng |
| Võ Hoàng Quân | 50.01.104.127 | Mô hình, kNN tự cài đặt, đánh giá, hàm loss, demo |
