
import torch
from torch.utils.data import DataLoader
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, List, Dict
import matplotlib.pyplot as plt
import json
from tqdm import tqdm
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
from dataset.papyrus_dataset_pytorch import PapyrusDataset, collate_fn


class SAMMaskGenerator:
    """
    Generates Segmentation Masks of a Dataset using SAM
    """
    
    def __init__(
        self,
        model_type: str = "vit_h",
        checkpoint_path: str = None,
        device: str = None,
        verbose: bool = True
    ):
        """
        Args:
            model_type: 'vit_h', 'vit_l', o 'vit_b'
            checkpoint_path: path checkpoint SAM
            device: 'cuda' o 'cpu' (auto-detect if None)
        """
        self.verbose = verbose

        if checkpoint_path is None:
            raise ValueError("Checkpoint SAM path is missing")
        
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        if self.verbose:
            print(f"Device: {self.device}")
        
        # Load SAM
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.sam.to(device=self.device)
        
        self.predictor = SamPredictor(self.sam)
    
    def generate_mask_automatic(
        self,
        image: np.ndarray,
        **kwargs
    ) -> np.ndarray:
        """
        Generates Masks )it takes the bigger
        
        Args:
            image: image as RGB numpy array
            **kwargs:  SamAutomaticMaskGenerator parameters
        """
        default_params = {
            'points_per_side': 32,
            'pred_iou_thresh': 0.86,
            'stability_score_thresh': 0.92,
            'crop_n_layers': 1,
            'crop_n_points_downscale_factor': 2,
            'min_mask_region_area': 100,
        }
        default_params.update(kwargs)
        
        mask_generator = SamAutomaticMaskGenerator(
            self.sam,
            **default_params
        )
        
        masks = mask_generator.generate(image)
        
        if not masks:
            # empty mask if doesnt find anything
            return np.zeros(image.shape[:2], dtype=bool)
        
        # Select the bigger mask
        masks_sorted = sorted(masks, key=lambda x: x['area'], reverse=True)
        return masks_sorted[0]['segmentation']
    
    def generate_mask_with_point(
        self,
        image: np.ndarray,
        point_coords: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate masks starting from a point (default: image center)
        
        Args:
            image: image RGB as numpy array
            point_coords: coordinates [[x, y]] (None = center)
        """
        self.predictor.set_image(image)
        
        if point_coords is None:
            # Use center
            h, w = image.shape[:2]
            point_coords = np.array([[w // 2, h // 2]])
        
        point_labels = np.ones(len(point_coords))
        
        masks, scores, _ = self.predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
        )
        
        # Mask with higher score
        best_idx = np.argmax(scores)
        return masks[best_idx]
    
    def generate_mask_with_box(
        self,
        image: np.ndarray,
        box_coords: Optional[np.ndarray] = None,
        margin: float = 0.1
    ) -> np.ndarray:
        """
        Genertes mask using Bounding Box
        
        Args:
            image: image RGB as numpy array
            box_coords: [x_min, y_min, x_max, y_max] (None = center with margin)
            margin: percentage of image to use as margin af the bounding box (default 10%)
        """
        self.predictor.set_image(image)
        
        if box_coords is None:
            # central box
            h, w = image.shape[:2]
            box_coords = np.array([
                int(w * margin),
                int(h * margin),
                int(w * (1 - margin)),
                int(h * (1 - margin))
            ])
        
        masks, _, _ = self.predictor.predict(
            box=box_coords,
            multimask_output=False,
        )
        
        return masks[0]
    
    def process_batch(
        self,
        batch: Dict,
        output_dir: Path,
        method: str = 'automatic',
        preserve_structure: bool = True,
        save_format: str = 'png',
        SAM_parameters: Dict = None
    ) -> List[Dict]:
        """
        process a bach of a DataLoader
        
        Args:
            batch: batch DataLoader
            output_dir: output directory to save masks
            method: 'automatic', 'center_point', or 'center_box'
            preserve_structure: if True, preserve structure TM_id/filename
            save_format: ('png' o 'npy')
        
        Returns:
            list of dict wit info on the masks
        """
        output_dir = Path(output_dir)
        results = []
        
        for idx, image in enumerate(batch['images']):
            img_id = batch['img_ids'][idx]
            filename = batch['filenames'][idx]
            image_path = batch['paths'][idx]
            relative_path = batch['relative_paths'][idx]
            
            try:
                # Mask generation
                if method == 'automatic':
                    if SAM_parameters is not None:
                        mask = self.generate_mask_automatic(image, **SAM_parameters)
                    else:
                        mask = self.generate_mask_automatic(image)
                elif method == 'center_point':
                    mask = self.generate_mask_with_point(image)
                elif method == 'center_box':
                    mask = self.generate_mask_with_box(image)
                else:
                    raise ValueError(f"Unknown method: {method}")
                
                if preserve_structure:
                    # preserve structure: output_dir/IMG_ID/filename_mask.png
                    mask_dir = output_dir / img_id
                    mask_dir.mkdir(parents=True, exist_ok=True)
                else:
                    # Flat: output_dir/IMG_ID_filename_mask.png
                    mask_dir = output_dir
                    mask_dir.mkdir(parents=True, exist_ok=True)
                
                # mask name
                mask_filename = Path(filename).stem + '_mask'
                
                if save_format == 'png':
                    mask_path = mask_dir / f"{mask_filename}.png"
                    cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))
                elif save_format == 'npy':
                    mask_path = mask_dir / f"{mask_filename}.npy"
                    np.save(str(mask_path), mask)
                else:
                    raise ValueError(f"Formato sconosciuto: {save_format}")
                
                results.append({
                    'success': True,
                    'img_id': img_id,
                    'filename': filename,
                    'mask_path': str(mask_path),
                    'mask_shape': mask.shape,
                    'mask_coverage': float(mask.sum() / mask.size)  # % di pixel mascherati
                })

                
                
            except Exception as e:
                results.append({
                    'success': False,
                    'img_id': img_id,
                    'filename': filename,
                    'error': str(e)
                })
        
        return results


def generate_all_masks(
    dataset_root: str,
    output_dir: str,
    checkpoint_path: str,
    model_type: str = "vit_h",
    method: str = 'automatic',
    batch_size: int = 4,
    num_workers: int = 4,
    preserve_structure: bool = True,
    save_format: str = 'png',
    save_stats: bool = True,
    SAM_parameters = None,
    verbose: bool = True
):
    """
    Generates mask for the entire dataset.
    It creates the blacj and white masks using SAM
    
    Args:
        dataset_root: dataset root directory
        output_dir: directory to save masks
        checkpoint_path: path checkpoint SAM
        model_type: model SAM type
        method: segmentation method ('automatic', 'center_point', 'center_box')
        batch_size: sixe of the batch for DataLoader
        num_workers: number of worker for DataLoader
        preserve_structure: preserve original data structure
        save_format: 'png' or 'npy'
        save_stats: save statistics in a JSON
        SAM_parameters: parameter to SAM model
        verbose: if Ture, abilitates the print on the standard out
    """
    if verbose:
        print("="*80)
        print("MASK GENERATION SAM")
        print("="*80)
        print("\n[1/4] Initialize dataset...")

    # Create dataset
    dataset = PapyrusDataset(root_dir=dataset_root)
    
    # statistics
    stats = dataset.get_stats()
    if verbose:
        print(f"\nDataset statistics:")
        print(f"  - Num of Images: {stats['total_images']}")
        print(f"  - Num of folders (TM): {stats['num_img_ids']}")
        print(f"  - mean images for TM: {stats['avg_images_per_id']:.1f}")
        print(f"  - Range: [{stats['min_images_per_id']}, {stats['max_images_per_id']}]")
    
    # DataLoader
        print(f"\n[2/4] Buolding DataLoader (batch_size={batch_size})...")
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # Mask Generator
    if verbose:
        print(f"\n[3/4] Load SAM ({model_type})...")
    mask_generator = SAMMaskGenerator(
        model_type=model_type,
        checkpoint_path=checkpoint_path
    )
    
    # Process batch
    if verbose:
        print(f"\n[4/4] Generate Masks (method: {method})...")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    success_count = 0
    fail_count = 0
    
    with tqdm(total=len(dataset), desc="Processing") as pbar:
        for batch_idx, batch in enumerate(dataloader):
            batch_results = mask_generator.process_batch(
                batch=batch,
                output_dir=output_dir,
                method=method,
                preserve_structure=preserve_structure,
                save_format=save_format,
                SAM_parameters=SAM_parameters
            )
            
            # update
            for result in batch_results:
                all_results.append(result)
                if result['success']:
                    success_count += 1
                else:
                    fail_count += 1
            
            pbar.update(len(batch['images']))
    
    # Save Statistics
    if verbose:
        print("\n" + "="*80)
        print("RESULTS")
        print("="*80)
        print(f"Generated Masks: {success_count}/{len(dataset)}")
        print(f"Errors: {fail_count}/{len(dataset)}")
        
    if save_stats:
        stats_file = output_dir / 'generation_stats.json'
        stats_data = {
            'dataset_root': str(dataset_root),
            'output_dir': str(output_dir),
            'model_type': model_type,
            'method': method,
            'total_images': len(dataset),
            'success_count': success_count,
            'fail_count': fail_count,
            'dataset_stats': stats,
            'results': all_results
        }
        
        with open(stats_file, 'w') as f:
            json.dump(stats_data, f, indent=2)

    if verbose:  
        # Display errors
        if fail_count > 0:
            print("\nErrors:")
            for result in all_results:
                if not result['success']:
                    print(f"  - {result['img_id']}/{result['filename']}: {result['error']}")
        
        print("\n" + "="*80)
        print("DONE!")
        print("="*80)
    
    return all_results

