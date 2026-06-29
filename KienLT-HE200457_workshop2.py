import cv2
import numpy as np
import matplotlib.pyplot as plt

def nothing(x):
    pass

def show_histogram(img, current_img):
    """Hiển thị biểu đồ so sánh ảnh gốc và ảnh đang được xử lý hiện tại"""
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.title("Original Histogram")
    for i, col in enumerate(['b', 'g', 'r']):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        plt.plot(hist, color=col)
    
    plt.subplot(1, 2, 2)
    plt.title("Current Image Histogram")
    for i, col in enumerate(['b', 'g', 'r']):
        hist = cv2.calcHist([current_img], [i], None, [256], [0, 256])
        plt.plot(hist, color=col)
    
    plt.show()

def equalize_color_image(img):
    """Cân bằng Histogram cho ảnh màu"""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

# Đọc ảnh đầu vào
image_path = 'download.jpg'
original_img = cv2.imread(image_path)

if original_img is None:
    print(f"Không tìm thấy ảnh tại '{image_path}'")
    exit()

window_name = 'Workshop 2 - Direct Sliders'
cv2.namedWindow(window_name)

# --- KHỞI TẠO CÁC THANH TRƯỢT ĐỘC LẬP ---
# 1. Color Balance (Mặc định 100 = tỷ lệ 1:1, không đổi)
cv2.createTrackbar('R-scale', window_name, 100, 200, nothing)
cv2.createTrackbar('G-scale', window_name, 100, 200, nothing)
cv2.createTrackbar('B-scale', window_name, 100, 200, nothing)

# 2. Histogram Equalization (0: Tắt, 1: Bật)
cv2.createTrackbar('Hist Eq (0/1)', window_name, 0, 1, nothing)

# 3, 4, 5. Các bộ lọc (Mặc định 0 = Không áp dụng lọc)
cv2.createTrackbar('Median Size', window_name, 0, 15, nothing)
cv2.createTrackbar('Mean Size', window_name, 0, 15, nothing)
cv2.createTrackbar('Gaussian Size', window_name, 0, 15, nothing)


while True:
    # Lấy copy từ ảnh gốc ở đầu mỗi vòng lặp
    display_img = original_img.copy()
    
    # --- 1. CÂN BẰNG MÀU (Color Balance) ---
    r_val = cv2.getTrackbarPos('R-scale', window_name) / 100.0
    g_val = cv2.getTrackbarPos('G-scale', window_name) / 100.0
    b_val = cv2.getTrackbarPos('B-scale', window_name) / 100.0
    
    if r_val != 1.0 or g_val != 1.0 or b_val != 1.0:
        b, g, r = cv2.split(display_img)
        b = cv2.convertScaleAbs(b, alpha=b_val)
        g = cv2.convertScaleAbs(g, alpha=g_val)
        r = cv2.convertScaleAbs(r, alpha=r_val)
        display_img = cv2.merge((b, g, r))
        
    # --- 2. CÂN BẰNG HISTOGRAM ---
    if cv2.getTrackbarPos('Hist Eq (0/1)', window_name) == 1:
        display_img = equalize_color_image(display_img)
        
    # --- 3. LỌC TRUNG VỊ (Median) ---
    med_val = cv2.getTrackbarPos('Median Size', window_name)
    if med_val > 0:
        k_size = med_val * 2 + 1  # Đảm bảo kernel luôn là số lẻ (3, 5, 7...)
        display_img = cv2.medianBlur(display_img, k_size)
        
    # --- 4. LỌC TRUNG BÌNH (Mean) ---
    mean_val = cv2.getTrackbarPos('Mean Size', window_name)
    if mean_val > 0:
        k_size = mean_val * 2 + 1
        display_img = cv2.blur(display_img, (k_size, k_size))
        
    # --- 5. LÀM MỊN GAUSSIAN ---
    gauss_val = cv2.getTrackbarPos('Gaussian Size', window_name)
    if gauss_val > 0:
        k_size = gauss_val * 2 + 1
        display_img = cv2.GaussianBlur(display_img, (k_size, k_size), 0)

    # Hiển thị ảnh
    cv2.imshow(window_name, display_img)

    # Lắng nghe phím bấm
    key = cv2.waitKey(10) & 0xFF
    if key == 27:  # Phím ESC
        break
    elif key == ord('h') or key == ord('H'):
        # Mở biểu đồ so sánh ảnh gốc và ảnh đang hiển thị
        show_histogram(original_img, display_img)

cv2.destroyAllWindows()