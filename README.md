# Phân Tích Cảm Xúc Tiếng Việt

Phân tích cảm xúc (Positive / Negative) trên văn bản tiếng Việt sử dụng **TF-IDF + SVD** kết hợp ba mô hình phân loại: **SVM**, **Naive Bayes**, và **Logistic Regression**.

![Python](https://img.shields.io/badge/Python-3.8+-3776ab?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-f7931e?style=flat-square&logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)

---

## Tính năng

- Tiền xử lý văn bản tiếng Việt: chuẩn hóa, tách từ, loại bỏ emoji và dấu câu
- Trích xuất đặc trưng bằng TF-IDF (30.000 features) + giảm chiều bằng TruncatedSVD
- Huấn luyện và so sánh 3 mô hình: SVM, Naive Bayes, Logistic Regression
- Trực quan hóa: Word Cloud, biểu đồ độ chính xác, Confusion Matrix
- Dự đoán cảm xúc trên câu văn bản bất kỳ

---

## Cài đặt

```bash
git clone https://github.com/Namvipcf/vietnamese-sentiment.git
cd vietnamese-sentiment
pip install -r requirements.txt
```

---

## Cấu trúc thư mục

```
vietnamese-sentiment/
├── sentiment_analysis.ipynb   # Notebook chính
├── requirements.txt
├── README.md
├── LICENSE
│
├── results/
│   └── img.png               # Ảnh kết quả huấn luyện và đánh giá mô hình
│
└── data/
    ├── train/
    │   ├── pos/               # ⚠️ File .txt cảm xúc tích cực 
    │   └── neg/               # ⚠️ File .txt cảm xúc tiêu cực 
    └── test/
        ├── pos/               # ⚠️ File .txt cảm xúc tích cực 
        └── neg/               # ⚠️ File .txt cảm xúc tiêu cực 
```

---

## Sử dụng

Mở notebook và chạy tuần tự từng cell:

```bash
jupyter notebook sentiment_analysis.ipynb
```

Hoặc thử nhanh với câu bất kỳ sau khi train xong:

```python
S = ['phim này quá tệ', 'phim này rất hay', 'diễn xuất tệ lắm']

# SVM
test_model(models['SVM'], tfidf_vect, svd, S, "SVM")

# Naive Bayes
test_model(models['Naive Bayes'], tfidf_vect, None, S, "Naive Bayes")

# Logistic Regression
test_model(models['Logistic Regression'], tfidf_vect, None, S, "Logistic Regression")
```

---

## Pipeline

```
Raw text
   ↓
Tiền xử lý (lowercase, remove emoji, chuẩn hóa, tách từ)
   ↓
TF-IDF Vectorizer (max_features=30.000)
   ↓
TruncatedSVD (n_components=300)  ← chỉ dùng cho SVM
   ↓
SVM / Naive Bayes / Logistic Regression
   ↓
Positive / Negative
```

---

## Dữ liệu

| Tập | Nhãn | Số mẫu |
|-----|------|--------|
| Train | Positive | 15000 |
| Train | Negative | 15000 |
| val | Positive | 5000 |
| val | Negative | 5000 |
| Test | Positive | 5000 |
| Test | Negative | 5000 |

[vietnamese-sentiment](https://www.kaggle.com/datasets/namvipcf2000/vietnamese-sentiment)

---

## Kết quả

| Training Curves |
|:---:|
| ![](results/training_curves.png) |


| Mô hình | Train Accuracy | Test Accuracy | 
|---------|---------------|--------------|
| SVM | 0.93440 | 0.87790 | 
| Naive Bayes | 0.88303 | 0.85070 | 
| Logistic Regression | 0.91077 | 0.88260 | 

---

## Thư viện sử dụng

| Thư viện | Mục đích |
|----------|----------|
| `underthesea` | Tách từ và chuẩn hóa tiếng Việt |
| `scikit-learn` | TF-IDF, SVD, SVM, Naive Bayes, Logistic Regression |
| `gensim` | Word embeddings |
| `wordcloud` | Trực quan hóa từ khóa |
| `matplotlib` / `seaborn` | Biểu đồ, Confusion Matrix |
| `emoji` | Xử lý và loại bỏ emoji |

---

## License

[MIT](LICENSE)

