# Installazione SAM per Segmentazione Papiri

## 1. Installa le dipendenze

```bash
pip install torch torchvision
pip install opencv-python matplotlib
pip install git+https://github.com/facebookresearch/segment-anything.git
```

Oppure usa questo file requirements.txt:
```bash
pip install -r requirements.txt
```

## 2. Scarica il checkpoint SAM

Hai tre opzioni (dal più accurato al più veloce):

**ViT-H (consigliato - più accurato)**
```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

**ViT-L (medio)**
```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth
```

**ViT-B (più veloce ma meno accurato)**
```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

## 3. Struttura directory consigliata

```
progetto_papiri/
├── sam_vit_h_4b8939.pth          # Checkpoint del modello
├── papyrus_segmentation_sam.py    # Script principale
├── input_images/                  # Tue immagini di papiri
│   ├── papyrus1.jpg
│   ├── papyrus2.jpg
│   └── ...
└── output_masks/                  # Maschere generate (creata automaticamente)
```

## 4. Uso rapido

### Metodo 1: Segmentazione automatica (più semplice)
```python
from papyrus_segmentation_sam import PapyrusSegmenter

# Inizializza
segmenter = PapyrusSegmenter(
    model_type="vit_h", 
    checkpoint_path="sam_vit_h_4b8939.pth"
)

# Processa tutte le immagini
segmenter.process_batch(
    input_dir="input_images/",
    output_dir="output_masks/",
    method='automatic'
)
```

### Metodo 2: Con punto centrale (più veloce)
```python
# Assume che il papiro sia al centro dell'immagine
segmenter.process_batch(
    input_dir="input_images/",
    output_dir="output_masks/",
    method='center_point'
)
```

### Metodo 3: Con bounding box approssimativo (più robusto)
```python
# Usa un box che copre l'80% centrale dell'immagine
segmenter.process_batch(
    input_dir="input_images/",
    output_dir="output_masks/",
    method='center_box'
)
```

### Metodo 4: Con coordinate personalizzate
```python
# Se sai dove cliccare
mask, score = segmenter.segment_with_point(
    image_path="input_images/papyrus1.jpg",
    point_coords=[[500, 300]],  # [x, y] dove cliccare
    output_dir="output_masks/"
)
```

## 5. Consigli per i papiri

- **Se i papiri sono sempre centrali**: usa `method='center_point'` (più veloce)
- **Se ci sono molti elementi di sfondo**: usa `method='automatic'` (più accurato)
- **Per casi difficili**: usa `method='center_box'` con box personalizzati

## 6. Post-processing delle maschere

Se le maschere hanno bordi irregolari o piccoli buchi:

```python
import cv2
import numpy as np

# Carica la maschera
mask = cv2.imread('output_masks/papyrus1_mask.png', cv2.IMREAD_GRAYSCALE)

# Rimuovi piccoli buchi
kernel = np.ones((5,5), np.uint8)
mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Rimuovi piccoli rumori
mask_opened = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel)

# Salva
cv2.imwrite('output_masks/papyrus1_mask_cleaned.png', mask_opened)
```

## Troubleshooting

**Errore CUDA/GPU**: Se non hai GPU, SAM funziona comunque su CPU (più lento). Lo script rileva automaticamente il device.

**Maschera troppo grande/piccola**: Regola i parametri in `segment_automatic`:
- `pred_iou_thresh`: aumenta per maschere più precise (0.86 → 0.90)
- `stability_score_thresh`: aumenta per maschere più stabili (0.92 → 0.95)
- `min_mask_region_area`: aumenta per ignorare piccole regioni

**Memoria insufficiente**: Usa `vit_b` invece di `vit_h`, oppure ridimensiona le immagini prima.
