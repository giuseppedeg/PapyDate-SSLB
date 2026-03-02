"""
Script to segment papyri with SAM 
"""

import numpy as np
import torch
import cv2
from pathlib import Path
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import matplotlib.pyplot as plt

class PapyrusSegmenter:
    def __init__(self, model_type="vit_h", checkpoint_path=None):
        """
        Inizializza il segmentatore SAM
        
        Args:
            model_type: 'vit_h', 'vit_l', o 'vit_b' (h è il più accurato ma pesante)
            checkpoint_path: percorso al file .pth del modello
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Usando device: {self.device}")
        
        if checkpoint_path is None:
            raise ValueError("Devi fornire il percorso al checkpoint SAM")
        
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.sam.to(device=self.device)
        
    def segment_automatic(self, image_path, output_dir=None):
        """
        Segmentazione automatica - genera tutte le maschere possibili
        Utile per esplorare cosa viene rilevato
        """
        image = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Genera maschere automaticamente
        mask_generator = SamAutomaticMaskGenerator(
            self.sam,
            points_per_side=32,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.92,
            crop_n_layers=1,
            crop_n_points_downscale_factor=2,
            min_mask_region_area=100,
        )
        
        masks = mask_generator.generate(image_rgb)
        
        # Ordina per area (la maschera più grande è probabilmente il papiro)
        masks_sorted = sorted(masks, key=lambda x: x['area'], reverse=True)
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True, parents=True)
            
            # Salva la maschera principale (più grande)
            if masks_sorted:
                main_mask = masks_sorted[0]['segmentation']
                mask_path = output_dir / f"{Path(image_path).stem}_mask.png"
                cv2.imwrite(str(mask_path), (main_mask * 255).astype(np.uint8))
                print(f"Maschera salvata: {mask_path}")
        
        return masks_sorted
    
    def segment_with_point(self, image_path, point_coords, point_labels=None, output_dir=None):
        """
        Segmentazione con prompt puntuale
        
        Args:
            image_path: percorso dell'immagine
            point_coords: array di coordinate [[x1, y1], [x2, y2], ...]
            point_labels: array di label (1=foreground, 0=background)
            output_dir: directory dove salvare le maschere
        """
        image = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        predictor = SamPredictor(self.sam)
        predictor.set_image(image_rgb)
        
        point_coords = np.array(point_coords)
        if point_labels is None:
            point_labels = np.ones(len(point_coords))  # Tutti foreground
        else:
            point_labels = np.array(point_labels)
        
        masks, scores, logits = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )
        
        # Prendi la maschera con score più alto
        best_mask_idx = np.argmax(scores)
        best_mask = masks[best_mask_idx]
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True, parents=True)
            
            mask_path = output_dir / f"{Path(image_path).stem}_mask.png"
            cv2.imwrite(str(mask_path), (best_mask * 255).astype(np.uint8))
            print(f"Maschera salvata: {mask_path}")
        
        return best_mask, scores[best_mask_idx]
    
    def segment_with_box(self, image_path, box_coords, output_dir=None):
        """
        Segmentazione con bounding box
        
        Args:
            image_path: percorso dell'immagine
            box_coords: [x_min, y_min, x_max, y_max]
            output_dir: directory dove salvare le maschere
        """
        image = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        predictor = SamPredictor(self.sam)
        predictor.set_image(image_rgb)
        
        box = np.array(box_coords)
        
        masks, scores, logits = predictor.predict(
            box=box,
            multimask_output=False,
        )
        
        mask = masks[0]
        
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True, parents=True)
            
            mask_path = output_dir / f"{Path(image_path).stem}_mask.png"
            cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))
            print(f"Maschera salvata: {mask_path}")
        
        return mask, scores[0]
    
    def process_batch(self, input_dir, output_dir, method='automatic'):
        """
        Processa un batch di immagini
        
        Args:
            input_dir: directory con le immagini
            output_dir: directory per le maschere
            method: 'automatic', 'center_point', o 'center_box'
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff']
        image_files = [f for f in input_dir.iterdir() 
                      if f.suffix.lower() in image_extensions]
        
        print(f"Trovate {len(image_files)} immagini")
        
        for img_path in image_files:
            print(f"\nProcessando: {img_path.name}")
            
            try:
                if method == 'automatic':
                    self.segment_automatic(img_path, output_dir)
                    
                elif method == 'center_point':
                    # Usa il punto centrale dell'immagine
                    image = cv2.imread(str(img_path))
                    h, w = image.shape[:2]
                    center_point = [[w//2, h//2]]
                    self.segment_with_point(img_path, center_point, output_dir=output_dir)
                    
                elif method == 'center_box':
                    # Usa un box centrale (80% dell'immagine)
                    image = cv2.imread(str(img_path))
                    h, w = image.shape[:2]
                    margin = 0.1
                    box = [
                        int(w * margin),
                        int(h * margin),
                        int(w * (1 - margin)),
                        int(h * (1 - margin))
                    ]
                    self.segment_with_box(img_path, box, output_dir=output_dir)
                    
            except Exception as e:
                print(f"Errore processando {img_path.name}: {e}")
                continue
        
        print(f"\nProcessamento completato! Maschere salvate in: {output_dir}")
    
    def visualize_result(self, image_path, mask_path):
        """
        Visualizza immagine originale, maschera e risultato sovrapposto
        """
        image = cv2.imread(str(image_path))
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = mask > 0
        
        # Crea visualizzazione
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(image_rgb)
        axes[0].set_title('Immagine Originale')
        axes[0].axis('off')
        
        axes[1].imshow(mask, cmap='gray')
        axes[1].set_title('Maschera')
        axes[1].axis('off')
        
        # Overlay
        overlay = image_rgb.copy()
        overlay[mask] = overlay[mask] * 0.7 + np.array([0, 255, 0]) * 0.3
        axes[2].imshow(overlay.astype(np.uint8))
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()


def download_sam_checkpoint(model_type="vit_h"):
    """
    Helper function to download SAM model
    """
    checkpoint_urls = {
        "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    }
    
    print(f"download SAM ({model_type}) with:")
    print(f"wget {checkpoint_urls[model_type]}")
    print(f"\nor in Python:")
    print(f"""
import urllib.request
url = "{checkpoint_urls[model_type]}"
filename = "{model_type}_checkpoint.pth"
urllib.request.urlretrieve(url, filename)
print(f"Checkpoint scaricato: {{filename}}")
""")


# Esempio d'uso
if __name__ == "__main__":
    # 1. Prima scarica il checkpoint (esegui una sola volta)
    # download_sam_checkpoint("vit_h")
    
    # 2. Inizializza il segmentatore
    # checkpoint_path = "sam_vit_h_4b8939.pth"  # Modifica con il tuo percorso
    # segmenter = PapyrusSegmenter(model_type="vit_h", checkpoint_path=checkpoint_path)
    
    # 3. Opzione A: Segmentazione automatica (singola immagine)
    # masks = segmenter.segment_automatic("papyrus.jpg", output_dir="output_masks")
    
    # 4. Opzione B: Con punto centrale (per batch)
    # segmenter.process_batch("input_images/", "output_masks/", method='center_point')
    
    # 5. Opzione C: Con bounding box approssimativo
    # segmenter.process_batch("input_images/", "output_masks/", method='center_box')
    
    # 6. Visualizza risultato
    # segmenter.visualize_result("papyrus.jpg", "output_masks/papyrus_mask.png")
    
    print("Script caricato. Leggi i commenti sopra per esempi d'uso.")
