# VietSign
> **Cảm ơn repo**: [trangphan10/VietNamese-Sign-Language](https://github.com/trangphan10/VietNamese-Sign-Language) — nguồn tham khảo chính về pipeline huấn luyện (Mediapipe + LSTM, CNN + LSTM) và cách xử lý dữ liệu LSA64. Dự án này được xây dựng dựa trên hướng tiếp cận mà repo đó đề xuất.

---

## 1. Tổng quan

Web app đọc ngôn ngữ ký hiệu qua webcam và dịch ra text:

```
Browser (webcam) ──JPEG frame──▶ FastAPI (WebSocket) ──▶ Mediapipe Holistic
                                                             │
                                                    201 features/frame
                                                             │
                                                    buffer 10 frame
                                                             │
                                                         LSTM ──▶ text
```

- **Frontend**: `src/frontend/index.html` — bật webcam, gửi frame qua WebSocket, hiển thị chữ dịch.
- **Backend**: `src/backend/main.py` — FastAPI, nhận frame → trích features → dự đoán.
- **Model**: `src/models/LSTM-Mediapipe.keras` — LSTM input `(10 frame × 201 features)`, output 5 lớp.

### Model đang có
| Thuộc tính | Giá trị |
|---|---|
| Kiến trúc | LSTM(64→128→256→64) + Dense(64→32→5, softmax) |
| Input | 10 frame × 201 features (tay phải 63 + tay trái 63 + pose 75) |
| Nhãn | `Do, Hong, Vang, Xanh duong, Xanh la` (thứ tự alphabet của LabelEncoder) |
| Dữ liệu | LSA64: 200 train / 50 val (mỗi màu 40/10) |
| Thứ tự nhãn | Index 0=Do, 1=Hong, 2=Vang, 3=Xanh duong, 4=Xanh la |

---

## 2. Cài đặt & chạy web app

### Yêu cầu
- Python **3.11** (TensorFlow chưa hỗ trợ 3.12+).
- GPU không bắt buộc (model rất nhẹ, chạy tốt trên CPU).

### Cài dependencies
```bash
cd src/backend
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

> Lưu ý quan trọng:
> - `numpy` phải `< 2` (TensorFlow 2.14 lỗi `bfloat16` với numpy 2).
> - `tensorflow-cpu>=2.16` để load model lưu bằng Keras 3 (Colab). Bản 2.14 load báo `Unrecognized keyword arguments: ['batch_shape', 'optional']`.
> - `mediapipe==0.10.14` vì API cũ `mp.solutions.holistic` bị xóa từ bản 1.x.

### Chạy (Linux/macOS)
```bash
cd src
./run.sh        # uvicorn main:app --host 0.0.0.0 --port 8000
```
Mở `http://localhost:8000`, bật camera, ký hiệu một trong 5 màu.

> **Quan trọng khi ký hiệu**: phải đứng đủ xa camera để camera thấy **cả thân trên** — feature được chuẩn hóa theo vị trí mũi và bề rộng vai nên không có pose landmarks là không dự đoán đúng.

### Chạy (Windows)

**Cách 1 — Cài Python 3.11 thông thường:**
1. Tải Python 3.11 tại https://www.python.org/downloads/windows/ — khi cài **tích chọn "Add python.exe to PATH"**.
2. Kiểm tra: `python --version` → phải ra `Python 3.11.x`.

**Cách 2 — Dùng `uv` (khuyên dùng, cài Python 3.11 không cần cài thủ công):**
```powershell
# PowerShell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
$env:PATH = "$env:USERPROFILE\.local\bin;$env:PATH"
uv python install 3.11
```

**Cài dependencies & chạy (PowerShell):**
```powershell
cd src\backend
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Hoặc chạy 1 lệnh bằng file có sẵn (tự tạo venv + cài deps lần đầu):
```bat
:: CMD
cd src
run.bat
```

> Lưu ý Windows:
> - Nếu PowerShell chặn chạy script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
> - Webcam trên Windows cần cấp quyền camera cho trình duyệt.
> - Lỗi `mediapipe` không có wheel → đảm bảo đúng **Python 3.11** (mediapipe 0.10.14 hỗ trợ 3.10–3.12).

Mở `http://localhost:8000`, bật camera, ký hiệu một trong 5 màu.

---

## 3. Huấn luyện lại model

Pipeline đầy đủ chạy trên **Google Colab** (training nặng, cần GPU miễn phí của Colab).

### 3.1 Tải dữ liệu
- Dataset LSA64 (bản raw ~1.9GB, license **CC BY-NC-SA** — chỉ dùng phi thương mại/học tập):
  https://facundoq.github.io/datasets/lsa64/
  - Google Drive: https://drive.google.com/file/d/1C7k_m2m4n5VzI4lljMoezc-uowDEgIUh/view
- Upload `lsa64_raw.zip` vào `MyDrive` trên Drive.

### 3.2 Chuẩn bị dữ liệu (chọn 5 màu, chia train/val)
```python
import zipfile, os, shutil
zip_path = '/content/drive/MyDrive/lsa64_raw.zip'
root = '/content/drive/MyDrive/VietNam SignLanguage'
with zipfile.ZipFile(zip_path) as z: z.extractall('/content/lsa64')

# LSA64: 002=Red(Do), 003=Green(Xanh la), 004=Yellow(Vang), 006=Light-blue(Xanh duong), 008=Pink(Hong)
colors = {'002':'Do','003':'Xanh la','004':'Vang','006':'Xanh duong','008':'Hong'}
src = '/content/lsa64/all'
for split in ['train_dir','validation_dir']:
    for vid, name in colors.items():
        os.makedirs(os.path.join(root,'Data',split,name), exist_ok=True)

for f in os.listdir(src):   # dạng 002_001_001.mp4 = {sign}_{subject}_{rep}
    vid = f.split('_')[0]
    if vid not in colors: continue
    subj = int(f.split('_')[1])
    split = 'train_dir' if subj <= 8 else 'validation_dir'   # 8 subject train / 2 val
    shutil.copy(os.path.join(src,f), os.path.join(root,'Data',split,colors[vid],f))
```

### 3.3 Cắt frame + trích features + train (1 script gộp)
Tạo notebook mới trên Colab, mount Drive, dán:
```python
# 0. Cài thư viện
!pip install -q mediapipe==0.10.14 tensorflow

# 1. Cắt 10 frame/video (resize 30%)
import os, cv2, time
import numpy as np
root = '/content/drive/MyDrive/VietNam SignLanguage'

def resize_scale(img, scale=30):
    w = int(img.shape[1]*scale/100); h = int(img.shape[0]*scale/100)
    return cv2.resize(img, (w,h), interpolation=cv2.INTER_AREA)

def video_to_frames(video_path, numframe=10, start=10, stop=30):
    cap = cv2.VideoCapture(video_path)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip = int((length - start - stop)/numframe)
    take = skip + start
    taken, cur = 0, -1
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        cur += 1
        if cur < take: continue
        if taken >= numframe: break
        frames.append(resize_scale(frame))
        take += skip; taken += 1
    cap.release()
    return frames

# 2. Mediapipe -> 201 features (chuẩn hóa theo mũi + vai)
import mediapipe as mp
mp_holistic = mp.solutions.holistic

def features(frame, holistic):
    results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    def hand(side):
        lm = getattr(results, side)
        if lm: return [c for pt in lm.landmark for c in (pt.x, pt.y, pt.z)]
        return [0.0]*63
    def pose():
        if results.pose_landmarks:
            v = [c for pt in results.pose_landmarks.landmark[:25] for c in (pt.x, pt.y, pt.z)]
            return v + [0.0]*(75-len(v))
        return [0.0]*75
    rh, lh, ps = hand('right_hand_landmarks'), hand('left_hand_landmarks'), pose()
    px, py, pz = ps[0], ps[1], ps[2]
    sw = abs(ps[33]-ps[36]) if ps[33] != ps[36] else 1
    allc = rh + lh + ps
    norm = []
    for i in range(0, len(allc), 3):
        x, y, z = allc[i], allc[i+1], allc[i+2]
        if x==0 and y==0 and z==0: norm += [0,0,0]
        else: norm += [(x-px)/sw, (y-py)/sw, (z-pz)/sw]
    return norm

# 3. Gom dữ liệu
def build_dataset(split):
    X, y = [], []
    base = os.path.join(root, 'Data', split)
    for word in os.listdir(base):
        wp = os.path.join(base, word)
        for v in os.listdir(wp):
            frames = video_to_frames(os.path.join(wp, v))
            if len(frames) < 10: continue
            X.append(frames); y.append(word)
    return X, y

Xtr, ytr = build_dataset('train_dir')
Xva, yva = build_dataset('validation_dir')
print('train:', len(Xtr), 'val:', len(Xva))

# 4. Trích features
holistic = mp_holistic.Holistic(min_detection_confidence=0.5,
                                min_tracking_confidence=0.5, static_image_mode=False)
Xtr_f = np.array([[features(f, holistic) for f in v] for v in Xtr])
Xva_f = np.array([[features(f, holistic) for f in v] for v in Xva])
print(Xtr_f.shape, Xva_f.shape)

# 5. Mã hóa nhãn + model
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical
from tensorflow.keras import Sequential, layers

encoder = LabelEncoder()
ytr_e = to_categorical(encoder.fit_transform(ytr), 5)
yva_e = to_categorical(encoder.transform(yva), 5)
np.save(os.path.join(root, 'classes.npy'), encoder.classes_)

model = Sequential()
model.add(layers.LSTM(64, return_sequences=True, activation='relu', input_shape=(10,201)))
model.add(layers.LSTM(128, return_sequences=True, activation='relu'))
model.add(layers.LSTM(256, return_sequences=True, activation='relu'))
model.add(layers.LSTM(64, return_sequences=False, activation='relu'))
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(32, activation='relu'))
model.add(layers.Dense(5, activation='softmax'))
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

from tensorflow.keras.callbacks import EarlyStopping
early = EarlyStopping(monitor='val_categorical_accuracy', patience=9, mode='max')
model.fit(Xtr_f, ytr_e, epochs=100, batch_size=20, shuffle=True,
          validation_data=(Xva_f, yva_e), callbacks=[early], verbose=1)

model.save(os.path.join(root, 'LSTM-Mediapipe.keras'))
```

> Nếu báo lỗi `val_categorical_accuracy` không tồn tại (Keras mới đổi tên metric), sửa `monitor='val_accuracy'`.

### 3.4 Tải về máy
```python
from google.colab import files
files.download('/content/drive/MyDrive/VietNam SignLanguage/LSTM-Mediapipe.keras')
files.download('/content/drive/MyDrive/VietNam SignLanguage/classes.npy')
```
Copy 2 file vào `src/models/` (ghi đè file cũ).

---

## 4. Hướng phát triển

### 4.1 Mở rộng số ký hiệu (ưu tiên cao)
Hiện chỉ có 5 màu. LSA64 có **64 ký hiệu**. Cách làm:
- Sửa `selected_word`/`colors` → thêm các ký hiệu muốn học (folder đúng tên).
- Đổi `Dense(5)` → `Dense(n_lớp)`.
- Train lại, thay model. **Feature extraction ở `src/backend` không cần đổi** — chỉ cần `classes.npy` mới.

### 4.2 Dùng ngôn ngữ ký hiệu Việt thật
LSA64 chỉ là dữ liệu mô phỏng (tiếng Argentina). Để dịch đúng tiếng Việt cần:
- Dataset ký hiệu Việt (hiện chưa có bộ công khai tốt) → thu thập tự ghi hình hoặc hợp tác với cộng đồng khiếm thính.
- Thư viện `sign_language_datasets` (github `midusi/sign_language_datasets`) có nhiều dataset để thử.

### 4.3 Cải thiện độ chính xác
- **Data augmentation**: đã có `Data_Augmentation.ipynb` (flip, xoay) — giúp ResNet50+ LSTM đạt 83%.
- **Sliding window + vote**: dự đoán nhiều cửa sổ 10 frame rồi lấy đa số, giảm nhiễu.
- **Chuẩn hóa robust hơn**: xử lý frame khi tay khuất (hiện thay bằng 0).
- **Thử GRU/BiLSTM/attention** thay LSTM đơn.

### 4.4 Cải thiện sản phẩm web
- **Ghép câu**: gom chuỗi ký hiệu liên tiếp thành cụm từ (ngữ pháp tiếng Việt).
- **Âm thanh**: TTS đọc kết quả (Web Speech API, không cần backend).
- **Phát hiện bắt đầu/kết thúc ký hiệu**: tự động reset buffer khi tay hạ xuống thay vì gửi liên tục.
- **Chạy hẳn trên trình duyệt** (hướng 2 trong kế hoạch ban đầu): export model sang TensorFlow.js + Mediapipe WASM → không cần server, giảm độ trễ. Đổi lại phải convert model (Keras → TF.js).

### 4.5 Triển khai
- Hiện chạy `localhost` cho demo. Muốn deploy thật: Docker hóa backend, cấu hình CORS, đảm bảo HTTPS (WebSocket `wss://`), bật GPU nếu cần.

---

## 5. Hạn chế đã biết

1. Model chỉ nhận diện **5 ký hiệu màu**, train trên LSA64 (không phải ký hiệu Việt thật).
2. Accuracy prototype thấp (repo gốc báo Mediapipe+LSTM ~37% trên dữ liệu tăng cường).
3. Cần đứng xa camera (đủ thấy thân trên) — chưa tối ưu cho ngồi bàn làm việc.

