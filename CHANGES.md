# Kya kya fix / refine hua

## A. Natijon ko ghalat banane wale bugs (sabse zaroori)

1. **Train/val leakage (U-Net, Mask R-CNN, YOLOv8).** Tiles 75% overlap ke saath bante hain, aur `train_test_split` *tiles* par hota tha —
   to wahi pixels train aur val dono mein aa jate the. Dataset mein 955 files asal mein sirf **330 original slides** hain
   (Roboflow ne har slide ki 3 augmented copies banayi hain: `NAME_jpg.rf.<hash>.jpg`), is liye Faster R-CNN ka "image-level" split bhi leak karta tha.
   **Ab:** split *source slide* par hota hai (`ganglion/data.py::build_split_index`) — ek slide ki saari copies aur saare tiles ek hi side par.
   Split ek baar banta hai aur chaaron models mein same use hota hai (val = ~66 unseen slides).
   → **Aap ke naye metrics purane Kaggle numbers se kam aa sakte hain. Yeh bug nahi, sahi (leakage-free) number hai.**
2. **Box-format labels galat parhe ja rahe the.** 41 label files (slides 201, 202, 210) mein 62 lines `class cx cy w h` (YOLO *box*) hain, polygon nahi.
   Notebooks inhein 2-point "polygon" samajh kar ya to 1-pixel line banate the (U-Net/Mask/YOLO) ya skip kar dete the (Faster R-CNN) — yaani in 3 slides (9 images) ka annotation kharab ya gayab tha. **Ab:** box rows rectangle polygon ban jati hain.
3. **Diseased/non-diseased routing ek jaisi nahi thi.** Teen notebooks exact class-combinations par chalte the (mixed images `(1,2)`, `(3,4)` drop ho jati thin),
   Faster R-CNN "koi bhi diseased class ho to diseased" rule par. **Ab:** ek hi rule sab ke liye (`--mixed-policy diseased`, default = paper wala, saari 955 images use hoti hain);
   purana behaviour chahiye to `--mixed-policy drop`.

## B. Code jo chal hi nahi sakta tha

4. **Mask R-CNN:** training loop poora commented tha, `NUM_EPOCHS = 1`, aur ablation `evaluate_extended` use karta tha jo commented tha → `NameError`. Ab sab functions active hain.
5. **Faster R-CNN:** `load_run_from_checkpoint` / `resume_train_frcnn` kahin define nahi the; ablation list mein sirf ek arm tha to Wilcoxon loop khali chalta tha;
   ek Kaggle-specific "checkpoint zip" cell tha. Ab: generic `--resume`, aur ablation arms baseline/+CLAHE/+aug.
6. **Ablation "baseline" arm gayab tha** (Mask R-CNN/YOLO mein commented) — to "vs baseline" test asal mein pehle arm (CLAHE) ko baseline maan leta tha. Ab baseline hamesha pehla arm hai.
7. **YOLO:** `val(conf=0.5)` mAP ko kharab karta tha → ab standard low-conf par (`ultralytics_val_*.json`); `NUM_WORKERS` pass hi nahi hota tha; `!pip install` cell (sirf Jupyter mein chalta hai).
8. **Wilcoxon crash:** agar do arms ke per-sample scores bilkul same hon to `scipy` error deta hai — ab handle hota hai.

## C. Kaggle → VS Code

9. Saare `/kaggle/...` paths hata kar relative project paths (`dataset/`, `work/`, `outputs/`), `--data-root` / `GANGLION_DATA` override.
10. Notebooks → `.py` scripts with `if __name__ == "__main__"` (Windows DataLoader workers ke liye zaroori), argparse flags, `--smoke`, `--resume`, `--ablation`, VS Code launch configs.
11. `plt.show()` → figures file mein save (VS Code terminal mein blocking window nahi).
12. `shapely` dependency hata di (polygon clipping ab pure numpy/OpenCV; Windows install ka ek masla kam).
13. Tiles / split / YOLO dataset cache hote hain (dobara chalane par rebuild nahi hota); cache purane split se bana ho to khud rebuild hota hai.
14. Teen notebooks mein copy-paste data pipeline ek hi `ganglion/data.py` mein; metrics `ganglion/metrics.py` mein (har model ke liye same formulas aur bootstrap CI).

## D. Chhote refinements

15. U-Net: class weights / `pos_weight` ab sirf **train** split se (pehle poore data se, aur mask sample sirf sorted list ke pehle 200 — ab random 200).
16. Main run aur ablation arms ab *ek hi* training function aur *ek hi* model-selection criterion (`0.6·Dice + 0.4·Acc`) use karte hain (pehle main/ablation mein alag alag loops aur criteria the).
17. Jab koi detection na ho, AUC ke liye probability ab neutral `0.5` hai (pehle ground-truth se bani confident-ghalat value thi). Prediction ab bhi "miss" count hoti hai.
18. Faster R-CNN Hausdorff distance ab sirf boundary points par (poore mask pixels par bohot slow tha).
19. Sab models ke liye ek label convention: `0 = diseased (positive)`, `1 = non-diseased`; `y_prob = P(non-diseased)`.

## E. Jo maine badla NAHI — aapko pata hona chahiye

* **Faster R-CNN (default single-class):** classification metrics sirf heuristic hain ("kuch detect hua = diseased"), kyunke har patch mein regions hote hain. Asli classification ke liye `--two-class` use karein.
  Dice/IoU filled boxes se nikalte hain — Mask R-CNN / U-Net ke barabar nahi (script ke docstring mein bhi likha hai).
* Har model apni original tile settings par hai (U-Net 128/96, Mask & YOLO 320/240, Faster R-CNN 320 non-overlap) — sirf **split** shared hai.
* Hyper-parameters, augmentations, loss functions, architectures wahi hain jo aapke notebooks mein thin.

## F. Testing ki wazahat

Mere paas yahan torch/GPU nahi tha, is liye: **data pipeline (split, tiling, patches, instances, YOLO export) aur metrics aap ke asli dataset par chalakar test kiye** hain;
training scripts ka syntax aur undefined-name check kiya hai, lekin unhein end-to-end *chalaya nahi*. Isi liye har script mein `--smoke` hai —
pehle wohi chalayein; agar koi error aaye to traceback bhej dein, main theek kar dunga.


## G. Reviewer-revision update (Data Profile)

* **989 / 986 / 955 ki asal wajah mili:** 989 = per-class image counts ka *jama* (217+304+395+73; 395 = class 3 ke 392 + class 0 ke 3), 986 = wahi class 0 ke baghair, 955 = asal image files.
  955 files = **330 original slides** (308 slides x3 versions, 9 x2, 13 x1; Roboflow ke photometric augmentations). `dataset_audit.py` yeh sab reproduce karta hai.
* Table 6 ke patch counts (95,500 / 23,875 / 3,820 / 955 = 124,150) bilkul 955 x (100, 25, 4, 1) hain — *saari* images ke, train-only nahi.
* Train / validation / **test** split (slide ya patient level, class-stratified); checkpoint selection val par, reporting test par.
* Metrics: 3 alag levels (pixel / region / tile), F1 hamesha usi averaging ke P/R se (F1 > P aur R mumkin nahi), cluster-bootstrap CI, `check_report()`.
* Ablation: baseline + CLAHE + aug + **both** (full config) arms, slide-level paired Wilcoxon + Holm correction; `make_tables.py` agar koi single arm `both` se behtar ho to "[DISCUSS]" flag lagata hai.
* Naye tools: `dataset_audit.py`, `build_multiscale_patches.py`, `make_tables.py`, `inter_observer_agreement.py`, `make_data_figures.py` (Fig 5/7/9 regenerate), anonymised split manifest.
* **Flag:** provided notebooks mein Vahadane stain normalization kahin nahi hai (sirf CLAHE). Manuscript ka Vahadane wala jumla ya to code se support karein ya hata dein.
