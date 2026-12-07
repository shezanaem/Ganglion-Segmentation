# Ganglion Cells — U-Net / Mask R-CNN / Faster R-CNN / YOLOv8-seg (VS Code version)

Yeh project aapke 4 Kaggle notebooks ko VS Code ke liye convert karke set kar deta hai.
Har model ki apni `.py` file hai, aur data-prep / metrics ek hi shared jagah (`ganglion/`) par hain,
is liye chaaron models **bilkul same train/val images** par evaluate hote hain.

```
ganglion_project/
├─ ganglion/            config.py  data.py  metrics.py   (shared code)
├─ train_unet.py        U-Net + ResNet50      (128x128 tiles, 50 epochs)
├─ train_maskrcnn.py    Mask R-CNN            (320x320 tiles, 50 epochs)
├─ train_fasterrcnn.py  Faster R-CNN          (320x320 patches, 50 epochs)
├─ train_yolov8.py      YOLOv8-seg            (320x320 tiles, 100 epochs)
├─ prepare_data.py      sirf data tayyar / inspect karta hai
├─ check_env.py         environment + dataset check
├─ dataset/             <- yahan zip extract karein
├─ work/                (auto) tiles, split, YOLO dataset — delete karna safe hai
└─ outputs/             (auto) checkpoints, reports (JSON/CSV), curves, predictions
```

## Setup (ek baar)

**1. Dataset.** `GANGLION_CELLS_DETECTION_v5i_yolov12.zip` ko `dataset/` folder mein extract karein, taake yeh path bane:
`dataset/GANGLION CELLS DETECTION.v5i.yolov12/entireimages/images`
(Kisi aur jagah rakha hai to har command ke saath `--data-root "D:\...\GANGLION CELLS DETECTION.v5i.yolov12"` dein.)

**2. Virtual environment** (VS Code terminal: `Ctrl+Shift+``):
```bash
python -m venv .venv
# Windows (PowerShell):   .venv\Scripts\Activate.ps1
# Linux / macOS:          source .venv/bin/activate
```
Phir `Ctrl+Shift+P` → *Python: Select Interpreter* → `.venv` chunein.
(PowerShell script block kare to pehle: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`)

**3. PyTorch** — apni GPU ke hisaab se, https://pytorch.org/get-started/locally se command lein. Misaal (NVIDIA GPU, CUDA 12.1):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```
GPU nahi hai to bas `pip install torch torchvision` (CPU par chalega, lekin Mask/Faster R-CNN bohot slow hongay).

**4. Baqi packages + check** (`requirements.txt` mein torch bhi listed hai, lekin step 3 pehle karne se sahi CUDA build milta hai):
```bash
pip install -r requirements.txt
python check_env.py
```
`check_env.py` sab kuch `[ok]` dikhaye aur "Dataset OK" likhe — tab aage barhein.

> Pehli baar chalane par pretrained weights internet se download hongay (ResNet-50 ~100 MB, Mask/Faster R-CNN ~170 MB, YOLOv8 ~7 MB).

## Chalane ka tareeqa

VS Code mein **Run and Debug (Ctrl+Shift+D)** → dropdown se config chunein (har model ke liye *SMOKE test*, *full training*, *ablation*, *resume*), ya terminal se:

```bash
python train_unet.py --smoke           # PEHLE yeh: 1 epoch, chhota subset — sab kuch theek chal raha hai ya nahi
python train_unet.py                   # asal training
python train_unet.py --ablation        # baseline vs +CLAHE vs +augmentation
python train_unet.py --resume          # beech mein ruk gaya to wahin se
```
Yahi flags `train_maskrcnn.py`, `train_fasterrcnn.py`, `train_yolov8.py` mein bhi hain. `--help` har script ki saari options dikhata hai.

Kaam ke flags: `--epochs N`, `--batch-size N`, `--workers N`, `--device cpu|cuda`, `--arms baseline clahe aug both`, `--force-prepare` (tiles dobara banao), `--mixed-policy diseased|drop`.

Natije `outputs/<model>/` mein: `report_main.json` (Dice/IoU/Accuracy/F1/Sensitivity/Specificity/AUC + 95% bootstrap CI), `per_sample_main.csv`, `history_main.json`, `curves_main.png`, `vis/*.png`, best checkpoint `best_main.pth`; ablation mein `*_ablation_results.csv` aur Wilcoxon p-values.

## Journal-revision workflow (reviewer comments) — is order mein chalayein

Original dataset kabhi modify nahi hota; sab kuch `work/` aur `outputs/` mein banta hai.

```bash
python dataset_audit.py --write-patient-template   # 1. Tables 4-6 / Fig 5,7,9 ke exact numbers + 989/986/955 ki wazahat
python make_data_figures.py                        # Fig 5 / 7 (flowchart) / 9 isi audit data se (tables se match karte hain)
python build_multiscale_patches.py --write-images  # 2. Table 6 ka "Dataset size (MB)" asli files se napna (manifest bhi banta hai)
#    -> outputs/dataset_audit/patient_map_template.csv mein hospital registry se patient_id bharein, phir:
python train_unet.py --patient-map outputs/dataset_audit/patient_map_filled.csv   # (har model ke liye) PATIENT-level split
python train_unet.py --arch unet                   # classic U-Net (250 epochs)
python train_unet.py --ablation                    # baseline / clahe / aug / both  (Table 8 mein baseline AUR full config)
#    ... yahi train_maskrcnn.py, train_fasterrcnn.py, train_yolov8.py ke saath
python make_tables.py                              # 3. Table 7 / Table 8 saved results se + consistency checks
python inter_observer_agreement.py --make-subset 40          # 4. dusre pathologist ke liye blinded subset
python inter_observer_agreement.py --labels-b <folder>       #    uske annotations aane par kappa / Dice / F1 + CI
```

* Split ab **train / val / test** hai (70/15/15, class-stratified, `--val-fraction`, `--test-fraction`). Model selection sirf val par, **reported numbers sirf test par**.
* Bina `--patient-map` ke split **slide-level** hai (330 original slides; unki Roboflow copies hamesha ek hi side par). Patient-level split ke liye registry se `source_id -> patient_id` file chahiye.
* Dice/IoU = pixel level, classification metrics = tile level, region P/R/F1 = IoU>=0.5; CI = slide/patient cluster bootstrap. `make_tables.py` har F1 ko precision/recall se cross-check karta hai.
* Anonymised manifest `outputs/dataset_audit/split_manifest_ANONYMISED.csv` release ke liye hai; `PRIVATE_do_not_release/` ko kabhi share na karein.

## Aam masail

| Masla | Hal |
|---|---|
| Windows par DataLoader / `BrokenPipe` / multiprocessing error | `--workers 0` lagayein |
| `CUDA out of memory` | `--batch-size` kam karein; Mask/Faster R-CNN mein `--min-size 640 --max-size 640` bhi |
| Mask/Faster R-CNN CPU par bohot slow | GPU use karein, ya `--min-size 640 --max-size 640 --epochs 5` se test karein |
| `Dataset not found` | zip sahi folder mein extract karein ya `--data-root` dein |
| Internet nahi (weights download fail) | ek baar internet par chala kar weights cache kar lein (`~/.cache/torch`, YOLO: project folder); YOLO ke liye `--no-plots` bhi lagayein |
| Tiles purane / split badalna hai | `--force-prepare` lagayein, ya `work/` delete kar dein |
| Resume ke baad sab dobara shuru ho gaya | `--resume` sirf main run ke liye hai, aur wahi `--output-dir` hona chahiye |

`CHANGES.md` mein likha hai ke notebooks mein kya bugs the aur kya fix hua.
# Ganglion-Segmentation
