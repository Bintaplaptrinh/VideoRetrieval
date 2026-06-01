# Vietnam Traffic Video Retrieval

He thong tim kiem khoanh khac trong video giao thong Viet Nam bang cau truy van
van ban. Nguoi dung upload video, nhap prompt nhu `motorbike`, `white car`,
`person with red shirt`, sau do ung dung tra ve cac thoi diem phu hop kem box,
anh annotate, diem truy hoi va viewer video tai dung giay duoc chon.

Repo nay da giu san checkpoint YOLO fine-tune, nen nguoi clone khong can
pretrain/train lai model de chay demo truy hoi.

## Pipeline

```text
input video
  -> sample frame theo khoang thoi gian
  -> YOLO detector phat hien object giao thong
  -> crop tung object
  -> google/tipsv2-b14 tao embedding anh va text
  -> HNSW approximate nearest-neighbor search
     -> tuy chon TurboQuant V3 2-bit de nen embedding truoc khi search
  -> FastAPI + Next.js hien thi ranked moments
```

## Cau truc

```text
Code/
  backend/          FastAPI upload/retrieval API va media endpoint
  frontend/         Next.js UI de upload video, search, xem bounding box
  system_process/   xu ly video, YOLO detect, embedding, HNSW, TurboQuant
  yolo_pretrain/    script chuan bi data va fine-tune YOLO
  artifacts/
    yolo_runs/vietnam_vehicle_detector2/weights/best.pt
                    checkpoint YOLO fine-tune duoc giu trong Git
    annotations/    anh annotate sinh ra luc chay, chi track .gitkeep
    uploads/        video upload tam thoi, chi track .gitkeep
    crops/          crop/cache tam thoi, chi track .gitkeep
    index/          ket qua JSON/index tam thoi, chi track .gitkeep
```

Nhung thu muc du lieu lon nhu `Data/`, `Dataset/`, `node_modules/`, cache Python,
anh annotate, upload video va artifacts train phu da duoc dua vao `.gitignore`.

## Model duoc dung

Backend mac dinh dung:

```text
Code/artifacts/yolo_runs/vietnam_vehicle_detector2/weights/best.pt
```

Checkpoint nay co kich thuoc khoang 60 MB, nho hon gioi han 100 MB/file cua
GitHub nen co the day truc tiep len Git trong repo nay. Cac file checkpoint goc
o `Code/yolo11n.pt`, `Code/yolo26n.pt`, `Code/yolo26s.pt` duoc xem nhu cache cuc
bo va khong can track.

Neu checkpoint fine-tune tren khong ton tai, `config.py` se fallback sang
`Code/yolo26n.pt`, roi `Code/yolo11n.pt`.

## Ghi chu YOLO va pretrain

Run fine-tune duoc giu ten `vietnam_vehicle_detector2`.

- Base model: `yolo26s.pt`.
- Framework: Ultralytics YOLO.
- Che do: detection, `pretrained: true`, tiep tuc fine-tune tu weight da
  pretrain san thay vi train tu dau.
- Dataset train: `Code/artifacts/archive_yolo/data.yaml`, duoc sinh tu
  `Data/archive` bang `yolo_pretrain/prepare_archive_dataset.py`.
- So class trong archive dataset: 1 class `vehicle`.
- Thiet lap chinh cua run: `imgsz=640`, `batch=16`, `epochs=100`,
  `device=0`, `amp=true`, `optimizer=auto`.
- Augmentation Ultralytics mac dinh trong run: mosaic, random horizontal flip,
  HSV jitter, translate/scale, auto augment va random erasing.

Muon train lai khi co dataset cuc bo:

```bash
cd Code
python yolo_pretrain/prepare_archive_dataset.py
python yolo_pretrain/train_yolov26.py --model yolo26s.pt --epochs 100 --imgsz 640 --batch 16 --name vietnam_vehicle_detector2
```

Voi muc tieu clone va chay demo, buoc nay khong bat buoc vi `best.pt` da duoc
giu san.

## HNSW search

Tim kiem vector nam trong `Code/system_process/vector_search.py` va dung
`hnswlib`.

- Space: `inner_product`.
- Embedding anh va text duoc L2-normalize, nen inner product tuong duong cosine
  similarity khi khong bat nen.
- Tham so mac dinh: `M=16`, `ef_construction=200`, `ef_search=50`.
- Moi lan upload video, pipeline tao mot in-memory HNSW index cho cac moment
  cua video do, roi query top-k bang embedding cua prompt.
- HNSW tao graph lang gieng nhieu tang de truy hoi gan dung nhanh hon so voi
  quet tuyen tinh tat ca embedding, doi lai ket qua co tinh approximate.

## Nen embedding voi TurboQuant

Nen vector nam trong `Code/system_process/turboquant.py`. Day la ban NumPy ap
dung y tuong TurboQuant V3 cho embedding retrieval:

1. L2-normalize embedding.
2. Xoay vector bang ma tran truc giao ngau nhien co seed co dinh.
3. Luong tu hoa tung chieu bang Lloyd-Max 2-bit voi 4 centroid.
4. Pack 16 gia tri 2-bit vao mot `uint32`.
5. Decode lai thanh vector float da reconstruct de nap vao `hnswlib`.

Luu y: `hnswlib` van luu vector float noi bo, nen packed code giup mo phong va
do tac dong cua nen embedding, chu khong nen truc tiep bo nho graph cua
`hnswlib`. Che do nay mac dinh tat vi 2-bit co the giam do chinh xac; bat khi
muon thu nghiem trade-off toc do/bo nho/chat luong.

## Cai dat backend

Dung Python 3.10+.

```bash
cd Code
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

`hnswlib` co native binding; neu khong co wheel phu hop voi Python hien tai,
may co the can C++ build tools.

Lan chay dau tien, model `google/tipsv2-b14` co the duoc tai tu Hugging Face.
Revision dang pin trong code:

```text
245de45054528d86029a06375bd7ba12a93f5b20
```

Neu can Hugging Face token, dat `HF_TOKEN` trong environment, khong ghi token
vao source.

## Cai dat frontend

```bash
cd Code/frontend
npm install
```

## Chay web demo

Terminal 1:

```bash
cd Code/backend
python run_backend.py
```

Terminal 2:

```bash
cd Code/frontend
npm run dev
```

Mo:

```text
http://localhost:3000
```

Next.js proxy `/api` va `/media` sang FastAPI mac dinh tai
`http://127.0.0.1:8001`. Co the doi bang `BACKEND_PORT`, `BACKEND_URL` va
`NEXT_PROXY_BODY_LIMIT`.

## Chay CLI

```bash
cd Code
python system_process/build_index.py --video path\to\video.mp4 --query "motorbike" --top-k 10
```

Bat nen TurboQuant:

```bash
python system_process/build_index.py --video path\to\video.mp4 --query "motorbike" --turboquant
```

Ket qua JSON mac dinh:

```text
Code/artifacts/index/last_upload_results.json
```

## Test

```bash
cd Code
pytest
```

## Chuan bi Git

Repo da duoc cau hinh de upload:

- `.gitignore` bo qua dataset, cache, dependency, upload/annotation/index sinh
  ra luc chay va cac checkpoint khong phai model chinh.
- `.gitkeep` giu lai cac thu muc artifacts can ton tai sau khi clone.
- `.git` duoc tao bang `git init`.
- Model chinh duoc phep track:
  `Code/artifacts/yolo_runs/vietnam_vehicle_detector2/weights/best.pt`.

Lenh goi y truoc khi commit:

```bash
git status --ignored
git add .
git commit -m "Prepare video retrieval project for Git upload"
```

## Tai lieu tham khao

- HNSW Python binding: https://github.com/nmslib/hnswlib
- TurboQuant MLX reference: https://github.com/sharpner/turboquant-mlx
