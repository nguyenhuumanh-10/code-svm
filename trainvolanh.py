import time
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# ========================
# 1. Load data
# ========================
data = np.load("wheel_features.npz")
X = data["X"]
y = data["Y"]
classes = data["classes"]

print("✅ Dữ liệu:", X.shape, y.shape)
print("Số lớp:", len(classes))

# ========================
# 2. Chia train/test
# ========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ========================
# 3. Chuẩn hóa dữ liệu
# ========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

n_samples, n_features = X_train_scaled.shape
n_classes = len(np.unique(y_train))
print(f"➡️ Dữ liệu sau chuẩn hóa: {n_features} đặc trưng, {n_classes} lớp")

# ========================
# 4. Khởi tạo tham số SVM
# ========================
np.random.seed(42)
W = 0.01 * np.random.randn(n_features, n_classes)
b = np.zeros((1, n_classes))
lr = 1e-2
reg = 1e-4
epochs = 400

# ========================
# 5. Hàm loss và accuracy
# ========================
def svm_loss(X, y, W, b, reg):
    N = X.shape[0]
    scores = X.dot(W) + b
    correct_scores = scores[np.arange(N), y].reshape(-1, 1)
    margins = np.maximum(0, scores - correct_scores + 1)
    margins[np.arange(N), y] = 0
    loss = np.mean(np.sum(margins, axis=1)) + 0.5 * reg * np.sum(W * W)

    binary = (margins > 0).astype(float)
    row_sum = np.sum(binary, axis=1)
    binary[np.arange(N), y] = -row_sum
    dW = X.T.dot(binary) / N + reg * W
    db = np.mean(binary, axis=0)
    return loss, dW, db


def accuracy(X, y, W, b):
    preds = np.argmax(X.dot(W) + b, axis=1)
    return np.mean(preds == y)

# ========================
# 6. Huấn luyện mô hình (ĐO THỜI GIAN)
# ========================
start_train = time.time()

loss_train_hist, loss_test_hist = [], []
acc_train_hist, acc_test_hist = [], []

for epoch in range(1, epochs + 1):
    loss, dW, db = svm_loss(X_train_scaled, y_train, W, b, reg)
    W -= lr * dW
    b -= lr * db

    if epoch % 10 == 0 or epoch == 1:
        loss_train = loss
        loss_test, _, _ = svm_loss(X_test_scaled, y_test, W, b, reg)
        acc_train = accuracy(X_train_scaled, y_train, W, b)
        acc_test = accuracy(X_test_scaled, y_test, W, b)

        loss_train_hist.append(loss_train)
        loss_test_hist.append(loss_test)
        acc_train_hist.append(acc_train)
        acc_test_hist.append(acc_test)

        print(f"Epoch {epoch:4d} | Train Loss={loss_train:.4f}, Test Loss={loss_test:.4f} | "
              f"Train Acc={acc_train:.3f}, Test Acc={acc_test:.3f}")

end_train = time.time()
train_time = end_train - start_train
print(f"\n⏱️ Thời gian huấn luyện: {train_time:.2f} giây")

# ========================
# 7. In kết quả tổng hợp cuối cùng
# ========================
final_train_loss = loss_train_hist[-1]
final_test_loss = loss_test_hist[-1]
final_train_acc = acc_train_hist[-1]
final_test_acc = acc_test_hist[-1]

print("\n===== 🔹 TỔNG KẾT CUỐI CÙNG 🔹 =====")
print(f"Train Loss cuối: {final_train_loss:.4f}")
print(f"Test  Loss cuối: {final_test_loss:.4f}")
print(f"Train Accuracy:  {final_train_acc:.4f}")
print(f"Test  Accuracy:  {final_test_acc:.4f}")
print("====================================")

# ========================
# 8. Kết quả & Báo cáo
# ========================
CLASSES = ["on_wheel", "off_wheel"]

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
fig, ax = plt.subplots(figsize=(5, 4))
disp.plot(ax=ax, cmap=plt.cm.Blues, values_format='d')
ax.set_title("Confusion Matrix (2 lớp)")
plt.show()

print("\n📊 Báo cáo phân loại:")
print(classification_report(y_test, y_pred, target_names=CLASSES))

# ========================
# 9. Vẽ đồ thị hội tụ
# ========================
epochs_plot = np.arange(1, len(loss_train_hist) + 1)
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs_plot, loss_train_hist, label="Train Loss")
plt.plot(epochs_plot, loss_test_hist, label="Test Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("SVM Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs_plot, acc_train_hist, label="Train Acc")
plt.plot(epochs_plot, acc_test_hist, label="Test Acc")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy vs Epochs")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
