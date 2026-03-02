# Applicazione Maschere alle Immagini

Script per applicare le maschere di segmentazione generate alle immagini originali, creando immagini pulite solo con il papiro.

## 🎯 Cosa Fa

Prende le immagini originali e le maschere generate da SAM e produce immagini con:
- Solo il papiro visibile
- Sfondo personalizzabile (bianco, nero, trasparente, sfocato, etc.)
- Opzione di crop automatico al contenuto
- Preservazione della struttura gerarchica

## 🚀 Quick Start

### Uso Basico (Sfondo Bianco)

```bash
python apply_masks.py img/ masks/ output/ --background solid --bg-color 255 255 255
```

### Sfondo Trasparente (PNG)

```bash
python apply_masks.py img/ masks/ output_transparent/ --background transparent
```

### Con Crop al Contenuto

```bash
python apply_masks.py img/ masks/ output_cropped/ --crop --crop-padding 20
```

### Con Griglia di Comparazione

```bash
python apply_masks.py img/ masks/ output/ --comparison --n-samples 9
```

## 📋 Parametri Completi

```bash
python apply_masks.py <images_dir> <masks_dir> <output_dir> [opzioni]

Argomenti posizionali:
  images_dir            Directory immagini originali (struttura: IMG_ID/filename.jpg)
  masks_dir             Directory maschere (struttura: IMG_ID/filename_mask.png)
  output_dir            Directory output per immagini mascherate

Opzioni:
  --background {solid,transparent,blur,original}
                        Tipo di sfondo (default: solid)
  
  --bg-color R G B      Colore sfondo RGB per 'solid' (default: 255 255 255 = bianco)
                        Esempi:
                          --bg-color 0 0 0        (nero)
                          --bg-color 245 245 220  (beige)
                          --bg-color 173 216 230  (azzurro chiaro)
  
  --crop                Ritaglia al bounding box della maschera
  
  --crop-padding N      Pixel di padding quando si ritaglia (default: 10)
  
  --no-preserve-structure
                        Salva tutto in directory flat (IMG_ID_filename.png)
  
  --format {png,jpg}    Formato output (default: png)
  
  --mask-suffix SUFFIX  Suffisso file maschera (default: _mask)
  
  --comparison          Genera griglia di comparazione
  
  --n-samples N         Numero campioni per griglia (default: 6)
```

## 🎨 Tipi di Sfondo

### 1. Solid (Solido)
Sfondo a colore uniforme.

```bash
# Bianco (default - consigliato per documenti)
python apply_masks.py img/ masks/ output/ --background solid --bg-color 255 255 255

# Nero
python apply_masks.py img/ masks/ output/ --background solid --bg-color 0 0 0

# Beige
python apply_masks.py img/ masks/ output/ --background solid --bg-color 245 245 220

# Grigio chiaro
python apply_masks.py img/ masks/ output/ --background solid --bg-color 220 220 220
```

**Quando usare:** Per documenti, dataset training, o quando vuoi massima pulizia visiva.

### 2. Transparent (Trasparente)
PNG con alpha channel - sfondo completamente trasparente.

```bash
python apply_masks.py img/ masks/ output/ --background transparent
```

**Quando usare:** Per overlay su altri contenuti, design, web, o ulteriore processing.

### 3. Blur (Sfocato)
Mantiene sfondo originale ma sfocato, papiro nitido.

```bash
python apply_masks.py img/ masks/ output/ --background blur
```

**Quando usare:** Quando vuoi mantenere contesto visivo ma enfatizzare il papiro.

### 4. Original (Overlay)
Mantiene sfondo originale, scurisce le parti non-papiro (30% opacità).

```bash
python apply_masks.py img/ masks/ output/ --background original
```

**Quando usare:** Per vedere contesto originale (righelli, cornici, etc.) ma con papiro evidenziato.

## ✂️ Crop al Contenuto

Il crop rimuove i bordi vuoti e ritaglia l'immagine al bounding box del papiro.

```bash
# Crop con padding di 10 pixel (default)
python apply_masks.py img/ masks/ output/ --crop

# Crop con padding personalizzato
python apply_masks.py img/ masks/ output/ --crop --crop-padding 50

# Crop + trasparente (ottimo per web)
python apply_masks.py img/ masks/ output/ --background transparent --crop --crop-padding 5
```

**Vantaggi:**
- Rimuove spazio inutile
- File più piccoli
- Focus sul contenuto
- Utile per dataset ML

## 📊 Griglia di Comparazione

Genera automaticamente una griglia visiva: Originale | Maschera | Risultato

```bash
python apply_masks.py img/ masks/ output/ --comparison --n-samples 9
```

Questo crea `comparison_grid.png` con 9 esempi casuali.

## 📁 Struttura Output

### Con Struttura Gerarchica (default)

```
output/
├── papyrus_001/
│   ├── 0000.png
│   ├── 0001.png
│   └── ...
├── papyrus_002/
│   └── ...
└── masking_stats.json
```

### Flat (--no-preserve-structure)

```
output/
├── papyrus_001_0000.png
├── papyrus_001_0001.png
├── papyrus_002_0000.png
└── masking_stats.json
```

## 💻 Uso Programmatico

### Esempio Base

```python
from apply_masks import apply_masks_to_dataset

results = apply_masks_to_dataset(
    images_dir='img/',
    masks_dir='masks/',
    output_dir='output/',
    background_type='solid',
    background_color=(255, 255, 255),
    preserve_structure=True
)

# Conta successi
success = len([r for r in results if r['success']])
print(f"Processate {success} immagini")
```

### Esempio con Tutte le Opzioni

```python
from apply_masks import apply_masks_to_dataset, create_comparison_grid

# Applica maschere
results = apply_masks_to_dataset(
    images_dir='img/',
    masks_dir='masks/',
    output_dir='output/',
    background_type='transparent',
    background_color=(255, 255, 255),  # Ignorato per transparent
    crop_to_content=True,
    crop_padding=20,
    preserve_structure=True,
    output_format='png',
    mask_suffix='_mask',
    save_stats=True
)

# Crea griglia comparazione
create_comparison_grid(
    images_dir='img/',
    masks_dir='masks/',
    masked_dir='output/',
    output_path='comparison.png',
    n_samples=12
)
```

### Esempio con Post-Processing Personalizzato

```python
from apply_masks import apply_masks_to_dataset
import cv2
from pathlib import Path

# Prima applica maschere
results = apply_masks_to_dataset(
    images_dir='img/',
    masks_dir='masks/',
    output_dir='temp/',
    background_type='solid',
    background_color=(255, 255, 255)
)

# Poi processa ulteriormente
for result in results:
    if result['success']:
        img = cv2.imread(result['output_path'])
        
        # Tuo processing personalizzato
        processed = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Salva
        output_path = Path('processed/') / Path(result['output_path']).name
        output_path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(output_path), processed)
```

## 📝 Esempi Pratici

### Caso 1: Dataset per Training ML

```bash
# Sfondo bianco + crop per immagini uniformi
python apply_masks.py img/ masks/ dataset_ml/ \
    --background solid \
    --bg-color 255 255 255 \
    --crop \
    --crop-padding 0
```

### Caso 2: Per Pubblicazione/Presentazione

```bash
# Sfondo trasparente per overlay su slide
python apply_masks.py img/ masks/ presentation/ \
    --background transparent \
    --crop \
    --crop-padding 10
```

### Caso 3: Analisi Visiva

```bash
# Sfondo sfocato per mantenere contesto
python apply_masks.py img/ masks/ analysis/ \
    --background blur \
    --comparison \
    --n-samples 20
```

### Caso 4: Archivio Pulito

```bash
# Sfondo bianco, no crop, mantieni dimensioni originali
python apply_masks.py img/ masks/ archive/ \
    --background solid \
    --bg-color 255 255 255
```

## 📈 File Statistiche

Il file `masking_stats.json` contiene:

```json
{
  "images_dir": "img/",
  "masks_dir": "masks/",
  "output_dir": "output/",
  "background_type": "solid",
  "crop_to_content": true,
  "total_images": 1500,
  "success_count": 1498,
  "no_mask_count": 2,
  "error_count": 0,
  "results": [
    {
      "success": true,
      "img_id": "papyrus_001",
      "filename": "0000.jpg",
      "output_path": "output/papyrus_001/0000.png",
      "original_size": [2000, 1500],
      "output_size": [1200, 900],
      "crop_info": {
        "bbox": [400, 300, 1600, 1200],
        "original_size": [2000, 1500],
        "cropped_size": [1200, 900]
      }
    }
  ]
}
```

## 🎬 Script di Esempi

Usa `apply_masks_examples.py` per testare varie configurazioni:

```bash
# Lista esempi disponibili
python apply_masks_examples.py

# Esegui esempio specifico
python apply_masks_examples.py 1   # Sfondo bianco
python apply_masks_examples.py 3   # Trasparente
python apply_masks_examples.py 5   # Crop
python apply_masks_examples.py 9   # Con comparazione

# Esegui tutti (attenzione: genera molte immagini!)
python apply_masks_examples.py all
```

Esempi disponibili:
1. Sfondo Bianco
2. Sfondo Nero
3. Sfondo Trasparente
4. Sfondo Sfocato
5. Crop al Contenuto
6. Crop + Trasparente
7. Overlay Semi-Trasparente
8. Directory Flat
9. Con Comparazione
10. Custom Processing
11. Colori Personalizzati

## 🔧 Troubleshooting

### Problema: "Maschera non trovata"

Verifica che i nomi dei file corrispondano:
- Immagine: `img/papyrus_001/0000.jpg`
- Maschera: `masks/papyrus_001/0000_mask.png`

Se usi suffisso diverso:
```bash
python apply_masks.py img/ masks/ output/ --mask-suffix _segmentation
```

### Problema: Immagini troppo grandi

Usa crop:
```bash
python apply_masks.py img/ masks/ output/ --crop --crop-padding 5
```

### Problema: Vuoi JPG invece di PNG

```bash
python apply_masks.py img/ masks/ output/ --format jpg
```

Nota: JPG non supporta trasparenza.

### Problema: Risultati non soddisfacenti

1. Controlla qualità maschere: `--comparison`
2. Prova background diverso: `--background blur`
3. Regola padding: `--crop-padding 50`

## 💡 Best Practices

1. **Testa prima su campioni**: Usa `--comparison --n-samples 10` per verificare risultati
2. **Backup**: Fai backup prima di processare tutto
3. **Usa PNG**: Per massima qualità (supporta trasparenza)
4. **Crop intelligente**: Usa padding adeguato (10-20px) per non tagliare contenuto
5. **Controlla stats**: Leggi `masking_stats.json` per verificare errori

## 🔄 Pipeline Completa

```bash
# 1. Genera maschere con SAM
python papyrus_utils.py generate img/ masks/ sam_vit_h_4b8939.pth

# 2. Applica maschere
python apply_masks.py img/ masks/ output/ --crop --comparison

# 3. Controlla risultati
# Apri comparison_grid.png e verifica qualità

# 4. Se OK, processa tutto
python apply_masks.py img/ masks/ final_output/ --crop --crop-padding 15
```

## 📚 Funzioni API

### `apply_masks_to_dataset()`
Funzione principale per applicare maschere a tutto il dataset.

### `apply_mask_to_image()`
Applica singola maschera a singola immagine.

### `crop_to_mask()`
Ritaglia immagine al bounding box della maschera.

### `create_comparison_grid()`
Crea griglia visiva di comparazione.

Vedi docstring nel codice per dettagli completi.

## 🤝 Integrazione con Altri Script

Questo script si integra perfettamente con:
- `papyrus_dataset_pytorch.py`: Genera maschere
- `papyrus_utils.py`: Esplora dataset
- `generate_masks_config.py`: Configurazioni predefinite

Workflow completo:
1. Esplora dataset → `papyrus_utils.py explore`
2. Genera maschere → `generate_masks_config.py`
3. Applica maschere → `apply_masks.py`
4. Risultato: Dataset pulito pronto per l'uso!
