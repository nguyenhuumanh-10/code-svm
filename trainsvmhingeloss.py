import numpy as np
import matplotlib.pyplot as plt
import joblib
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# ========================
# 1. Load data
# ========================
data = np.load("features_aug.npz")
X, y = data["X"], data["y"]
print(f"✅ Dữ liệu: {len(X)} mẫu, {X.shape[1]} đặc trưng, {len(np.unique(y))} lớp")

# ========================
# 2. Train/Test split
# ========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ========================
# 3. Chuẩn hóa (KHÔNG PCA)
# ========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

n_samples, n_features = X_train_scaled.shape
n_classes = len(np.unique(y_train))
print(f"➡️ Dữ liệu sau chuẩn hóa: {n_features} đặc trưng")

# ========================
# 4. Khởi tạo tham số SVM
# ========================
np.random.seed(42)
W = 0.01 * np.random.randn(n_features, n_classes)
b = np.zeros((1, n_classes))
lr = 1e-2
reg = 1e-4
epochs = 500

# ========================
# 5. Các hàm hỗ trợ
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
# 6. Huấn luyện (có đo thời gian)
# ========================
loss_train_hist, loss_test_hist = [], []
acc_train_hist, acc_test_hist = [], []

import time
start_time = time.time()   # ⏱️ Bắt đầu đo thời gian

for epoch in range(1, epochs + 1):
    loss, dW, db = svm_loss(X_train_scaled, y_train, W, b, reg)
    W -= lr * dW
    b -= lr * db

    if epoch % 1 == 0 or epoch == 1:
        loss_train = loss
        loss_test, _, _ = svm_loss(X_test_scaled, y_test, W, b, reg)
        acc_train = accuracy(X_train_scaled, y_train, W, b)
        acc_test = accuracy(X_test_scaled, y_test, W, b)

        loss_train_hist.append(loss_train)
        loss_test_hist.append(loss_test)
        acc_train_hist.append(acc_train)
        acc_test_hist.append(acc_test)

        print(f"Epoch {epoch:5d} | "
              f"Train Loss={loss_train:.4f}, Test Loss={loss_test:.4f} | "
              f"Train Acc={acc_train:.3f}, Test Acc={acc_test:.3f}")

end_time = time.time()   # ⏱️ Kết thúc đo
train_time = end_time - start_time
print(f"\n⏱️ Thời gian huấn luyện: {train_time:.2f} giây")


# ========================
# 7. Vẽ đồ thị hội tụ
# ========================
epochs_plot = np.arange(1, len(loss_train_hist) + 1)

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(epochs_plot, loss_train_hist, label="Train Loss")
plt.plot(epochs_plot, loss_test_hist, label="Test Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("SVM Hinge Loss")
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

# ========================
# 8. Confusion Matrix
# ========================
CLASSES = ["left", "right", "nod", "yawn", "blink", "normal"]
y_pred = np.argmax(X_test_scaled.dot(W) + b, axis=1)
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(ax=ax, cmap=plt.cm.Blues, values_format='d')
ax.set_title("Confusion Matrix (Test set)")
plt.xticks(rotation=45)
plt.show()

# ========================
# 9. Báo cáo phân loại và kết quả
# ========================
final_loss, _, _ = svm_loss(X_test_scaled, y_test, W, b, reg)
final_acc = accuracy(X_test_scaled, y_test, W, b)
print(f"\n✅ Kết quả cuối cùng:")
print(f" - Loss: {final_loss:.4f}")
print(f" - Accuracy: {final_acc * 100:.2f}%")

print("\n📊 Báo cáo phân loại:")
print(classification_report(y_test, y_pred))

# ========================
# 10. Vẽ ranh giới phân lớp (Minh họa trên 2 đặc trưng)
# ========================
print("\n🎨 Đang vẽ ranh giới phân lớp (minh họa 2D)...")

X_vis = X_train_scaled[:, :2]
y_vis = y_train

try:
    model_for_visualization = SVC(kernel='linear', C=1.0, probability=False)
    model_for_visualization.fit(X_vis, y_vis)

    x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
    y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))
    Z = model_for_visualization.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.6)
    scatter = plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y_vis, cmap=plt.cm.coolwarm,
                          s=25, edgecolors='k')

    handles, _ = scatter.legend_elements()
    legend_labels = [CLASSES[i] for i in np.unique(y_vis)]
    plt.legend(handles, legend_labels, title="Classes")
    plt.xlabel("Đặc trưng 1 (sau khi chuẩn hóa)")
    plt.ylabel("Đặc trưng 2 (sau khi chuẩn hóa)")
    plt.title("🌈 Ranh giới phân lớp SVM (Minh họa trên 2 đặc trưng)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

except Exception as e:
    print(f"Lỗi khi vẽ ranh giới: {e}")
    print("Bỏ qua bước vẽ ranh giới.")

# ========================
# 10. Lưu mô hình & scaler
# ========================
CLASSES = np.unique(y_train)
model = {"W": W, "b": b, "classes": CLASSES}
joblib.dump(model, "svm_model.pkl", compress=3)
joblib.dump(scaler, "scaler1.pkl", compress=3)

print("\n💾 Đã lưu thành công:")
print(" ➤ svm_hinge_model.pkl (chứa W, b, classes)")
print(" ➤ scaler.pkl (chuẩn hóa dữ liệu đầu vào)")
