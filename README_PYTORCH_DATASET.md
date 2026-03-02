# Dataset PyTorch per Papiri Egiziani + Generazione Maschere SAM

Sistema completo per gestire dataset di papiri con struttura gerarchica e generare maschere di segmentazione usando SAM attraverso PyTorch DataLoader.

## 📁 Struttura Dataset Supportata

```
img/
├── papyrusTM_001/
│   ├── 0000.jpg
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ...
├── papyrusTM_002/
│   ├── 0000.jpg
│   ├── 0001.jpg
│   └── ...
└── papyrusTM_003/
    └── ...
```

## 🚀 Quick Start

### 1. Installazione

```bash
# Installa dipendenze
pip install torch torchvision opencv-python matplotlib tqdm

# Installa SAM
pip install git+https://github.com/facebookresearch/segment-anything.git

# Scarica checkpoint SAM
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

### 2. Esplora il tuo dataset

```bash
# Vedi statistiche del dataset
python papyrus_utils.py explore img/ --visualize

# Controlla dimensioni immagini
python papyrus_utils.py check img/

# Testa il DataLoader
python papyrus_utils.py test img/ --batch-size 4
```

### 3. Preview generazione maschere

```bash
# Testa su alcuni campioni prima di generare tutto
python papyrus_utils.py preview img/ sam_vit_h_4b8939.pth \
    --n-samples 5 \
    --method automatic
```

### 4. Genera tutte le maschere

```bash
# Genera maschere per tutto il dataset
python papyrus_utils.py generate img/ masks/ sam_vit_h_4b8939.pth \
    --method automatic \
    --batch-size 4 \
    --num-workers 4
```

## 📚 Uso Programmatico

### Classe Dataset

```python
from papyrus_dataset_pytorch import PapyrusDataset

# Crea dataset
dataset = PapyrusDataset(root_dir='img/')

# Accedi a un'immagine
sample = dataset[0]
print(sample.keys())  # ['image', 'path', 'img_id', 'filename', 'relative_path']

# Vedi statistiche
stats = dataset.get_stats()
print(f"Totale immagini: {stats['total_images']}")
print(f"IMG_IDs: {stats['num_img_ids']}")

# Trova immagini per IMG_ID specifico
images = dataset.get_images_by_id('papyrus_001')
```

### DataLoader

```python
from torch.utils.data import DataLoader
from papyrus_dataset_pytorch import PapyrusDataset, collate_fn

dataset = PapyrusDataset(root_dir='img/')

dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=4,
    collate_fn=collate_fn,
    pin_memory=True  # Se hai GPU
)

# Itera sul dataset
for batch in dataloader:
    images = batch['images']  # Lista di numpy arrays
    img_ids = batch['img_ids']  # Lista di IMG_ID
    filenames = batch['filenames']  # Lista di nomi file
    # ... processa batch
```

### Generazione Maschere

```python
from papyrus_dataset_pytorch import generate_all_masks

# Genera tutte le maschere
results = generate_all_masks(
    dataset_root='img/',
    output_dir='masks/',
    checkpoint_path='sam_vit_h_4b8939.pth',
    model_type='vit_h',
    method='automatic',  # o 'center_point', 'center_box'
    batch_size=4,
    num_workers=4,
    preserve_structure=True,  # Mantiene struttura IMG_ID/filename
    save_format='png',  # o 'npy'
    save_stats=True  # Salva JSON con statistiche
)
```

### Generazione Personalizzata

```python
from torch.utils.data import DataLoader
from papyrus_dataset_pytorch import PapyrusDataset, SAMMaskGenerator, collate_fn
from pathlib import Path
from tqdm import tqdm

# Setup
dataset = PapyrusDataset('img/')
dataloader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
mask_generator = SAMMaskGenerator(
    model_type='vit_h',
    checkpoint_path='sam_vit_h_4b8939.pth'
)

output_dir = Path('masks/')
output_dir.mkdir(exist_ok=True)

# Processa
for batch in tqdm(dataloader):
    results = mask_generator.process_batch(
        batch=batch,
        output_dir=output_dir,
        method='automatic',
        preserve_structure=True
    )
    
    # Fai qualcosa con i risultati
    for result in results:
        if result['success']:
            print(f"✓ {result['mask_path']}")
        else:
            print(f"✗ {result['filename']}: {result['error']}")
```

## 🎯 Metodi di Segmentazione

### 1. Automatic (Più accurato)
SAM trova automaticamente tutti gli oggetti e prende il più grande (il papiro).

```python
method='automatic'
```

**Pro:** Molto accurato, non richiede assunzioni sulla posizione  
**Contro:** Più lento, usa più memoria

### 2. Center Point (Più veloce)
Usa un punto al centro dell'immagine come prompt.

```python
method='center_point'
```

**Pro:** Veloce, efficiente  
**Contro:** Assume che il papiro sia centrato

### 3. Center Box (Bilanciato)
Usa un bounding box che copre l'80% centrale dell'immagine.

```python
method='center_box'
```

**Pro:** Buon compromesso tra velocità e robustezza  
**Contro:** Assume che il papiro sia nella parte centrale

## 📊 Struttura Output

### Con `preserve_structure=True` (default)

```
masks/
├── papyrusTM_001/
│   ├── 0000_mask.png
│   ├── 0001_mask.png
│   └── ...
├── papyrusTM_002/
│   └── ...
└── generation_stats.json
```

### Con `preserve_structure=False`

```
masks/
├── papyrusTM_001_0000_mask.png
├── papyrusTM_001_0001_mask.png
├── papyrusTM_002_0000_mask.png
└── generation_stats.json
```

## 📈 File Statistiche

Il file `generation_stats.json` contiene:

```json
{
  "dataset_root": "img/",
  "output_dir": "masks/",
  "model_type": "vit_h",
  "method": "automatic",
  "total_images": 1500,
  "success_count": 1498,
  "fail_count": 2,
  "dataset_stats": {
    "total_images": 1500,
    "num_img_ids": 50,
    "avg_images_per_id": 30.0
  },
  "results": [
    {
      "success": true,
      "img_id": "papyrus_001",
      "filename": "0000.jpg",
      "mask_path": "masks/papyrusTM_001/0000_mask.png",
      "mask_shape": [2000, 1500],
      "mask_coverage": 0.62
    }
  ]
}
```

## ⚙️ Configurazione Avanzata

### Ottimizzazione per GPU

```python
# Usa batch size più grande se hai memoria GPU
batch_size = 8  # o 16 con GPU potente

# Più worker per caricare dati
num_workers = 8

# Abilita pin_memory nel DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    num_workers=num_workers,
    pin_memory=True  # Più veloce su GPU
)
```

### Ottimizzazione per CPU

```python
# Batch size più piccolo
batch_size = 2

# Meno worker
num_workers = 2

# Usa modello più leggero
model_type = 'vit_b'  # invece di vit_h
```

### Parametri SAM Personalizzati

```python
from papyrus_dataset_pytorch import SAMMaskGenerator

mask_generator = SAMMaskGenerator(
    model_type='vit_h',
    checkpoint_path='sam_vit_h_4b8939.pth'
)

# Genera con parametri custom
mask = mask_generator.generate_mask_automatic(
    image,
    points_per_side=64,  # Più punti = più accurato ma più lento
    pred_iou_thresh=0.90,  # Threshold più alto = maschere più precise
    stability_score_thresh=0.95,
    min_mask_region_area=500  # Ignora regioni piccole
)
```

## 🔧 Troubleshooting

### Errore: Out of Memory (OOM)

```python
# Riduci batch size
batch_size = 1

# Usa modello più leggero
model_type = 'vit_b'

# Riduci risoluzione immagini (se accettabile)
# Aggiungi transform al dataset
import cv2
def resize_transform(image):
    return cv2.resize(image, (1024, 1024))

dataset = PapyrusDataset('img/', transform=resize_transform)
```

### Maschere troppo grandi/piccole

```python
# Regola threshold
mask = mask_generator.generate_mask_automatic(
    image,
    pred_iou_thresh=0.92,  # Aumenta per maschere più conservative
    min_mask_region_area=1000  # Ignora piccole regioni
)
```

### DataLoader lento

```python
# Aumenta num_workers
num_workers = 8  # Ma non più dei tuoi core CPU

# Riduci batch_size se i worker vanno in conflitto
batch_size = 2
```

## 📝 Esempi Completi

### Esempio 1: Processamento base

```python
from papyrus_dataset_pytorch import generate_all_masks

results = generate_all_masks(
    dataset_root='img/',
    output_dir='masks/',
    checkpoint_path='sam_vit_h_4b8939.pth',
    method='automatic',
    batch_size=4
)

print(f"Generate {len([r for r in results if r['success']])} maschere")
```

### Esempio 2: Con post-processing

```python
from papyrus_dataset_pytorch import PapyrusDataset, SAMMaskGenerator, collate_fn
from torch.utils.data import DataLoader
import cv2
import numpy as np
from pathlib import Path

dataset = PapyrusDataset('img/')
dataloader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
mask_generator = SAMMaskGenerator('vit_h', 'sam_vit_h_4b8939.pth')

output_dir = Path('masks/')

for batch in dataloader:
    results = mask_generator.process_batch(batch, output_dir, method='automatic')
    
    # Post-process ogni maschera
    for result in results:
        if result['success']:
            mask_path = Path(result['mask_path'])
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            
            # Rimuovi buchi
            kernel = np.ones((5,5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # Salva versione pulita
            cv2.imwrite(str(mask_path), mask)
```

### Esempio 3: Filtra per IMG_ID specifici

```python
from papyrus_dataset_pytorch import PapyrusDataset

dataset = PapyrusDataset('img/')

# Processa solo alcuni IMG_ID
target_ids = ['papyrusTM_001', 'papyrusTM_002', 'papyrusTM_003']

# Crea subset
subset_indices = [
    i for i in range(len(dataset))
    if dataset[i]['img_id'] in target_ids
]

# Usa torch.utils.data.Subset
from torch.utils.data import Subset
subset = Subset(dataset, subset_indices)

# Ora processa solo il subset
# ... usa subset con DataLoader
```

## 📚 API Reference

Vedi i docstring nel codice per dettagli completi su:
- `PapyrusDataset`: Dataset PyTorch
- `SAMMaskGenerator`: Generatore maschere SAM
- `generate_all_masks()`: Funzione principale per batch processing
- `collate_fn()`: Funzione di collate per DataLoader

## 🤝 Tips & Best Practices

1. **Testa sempre prima**: Usa `preview` per vedere risultati su campioni prima di processare tutto
2. **Monitora la memoria**: Inizia con batch_size piccolo e aumenta gradualmente
3. **Salva statistiche**: Usa `save_stats=True` per tracciare cosa è andato bene/male
4. **Backup**: Fai backup del dataset originale prima di operazioni massive
5. **Validazione**: Controlla manualmente alcune maschere generate per validare la qualità

## 📧 Support

Per problemi o domande, controlla:
- Documentazione SAM: https://github.com/facebookresearch/segment-anything
- PyTorch DataLoader: https://pytorch.org/docs/stable/data.html
