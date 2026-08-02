import matplotlib.pyplot as plt
import numpy as np
import argparse # Sử dụng argparse để truyền tên file linh hoạt
import os

# --- Sử dụng argparse để nhận đường dẫn file loss ---
parser = argparse.ArgumentParser(description="Plot training and validation loss from .npy files")
# Thêm đối số cho thư mục chứa kết quả hoặc trực tiếp file loss
parser.add_argument("--result_dir", type=str, default=".", help="Directory containing the loss .npy files")
parser.add_argument("--train_loss_file", type=str, default="train_losses_base.npy", help="Filename of the train loss .npy file")
parser.add_argument("--val_loss_file", type=str, default="val_losses_base.npy", help="Filename of the validation loss .npy file")

plot_args = parser.parse_args()

# Tạo đường dẫn đầy đủ tới file
train_loss_path = os.path.join(plot_args.result_dir, plot_args.train_loss_file)
val_loss_path = os.path.join(plot_args.result_dir, plot_args.val_loss_file)

# --- Tải dữ liệu loss từ file .npy ---
try:
    train_losses = np.load(train_loss_path)
    val_losses = np.load(val_loss_path)
    print(f"Loaded train loss from: {train_loss_path}")
    print(f"Loaded validation loss from: {val_loss_path}")
except FileNotFoundError:
    print(f"Error: Could not find loss files '{train_loss_path}' or '{val_loss_path}'.")
    print("Please ensure you have run finetune.py after modifying Trainer, and the .npy files were saved correctly in the specified directory.")
    exit()
except Exception as e:
    print(f"An error occurred while loading the files: {e}")
    exit()


# --- Phần còn lại của code vẽ đồ thị (giữ nguyên từ câu trả lời trước) ---
if len(train_losses) != len(val_losses):
    print(f"Warning: Train loss length ({len(train_losses)}) and validation loss length ({len(val_losses)}) differ.")
    min_len = min(len(train_losses), len(val_losses))
    train_losses = train_losses[:min_len]
    val_losses = val_losses[:min_len]
    print(f"Plotting up to epoch {min_len}.")

num_epochs = len(train_losses) # Xác định số epoch từ dữ liệu đã load
if num_epochs == 0:
    print("Error: Loaded loss data is empty.")
    exit()
epochs = list(range(1, num_epochs + 1))

# Vẽ đồ thị
plt.figure(figsize=(10, 6))

plt.plot(epochs, train_losses, label='Training Loss', color='blue', marker='o', linestyle='-', markersize=4)
plt.plot(epochs, val_losses, label='Validation Loss', color='red', marker='x', linestyle='--', markersize=4)

# Thêm tiêu đề và nhãn cho các trục
plt.title('Training & Validation Loss (BCE) vs. Epochs')
plt.xlabel('Epoch')
plt.ylabel('Average BCE Loss')

# Hiển thị chú thích (legend)
plt.legend()

# Hiển thị lưới
plt.grid(True)

# Giới hạn trục Y nếu cần
# plt.ylim(bottom=0) # Có thể cần bỏ comment dòng này

# Hiển thị đồ thị
plt.show()