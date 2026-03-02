"""
Script to apply masks to image and generates segmented images
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Literal
from tqdm import tqdm
import json


def apply_mask_to_image(
    image: np.ndarray,
    mask: np.ndarray,
    background_color: Tuple[int, int, int] = (255, 255, 255),
    background_type: Literal['solid', 'transparent', 'blur', 'original'] = 'solid',
    blur_kernel_size: int = 51
) -> np.ndarray:
    """
    Apply mask to one image
    
    Args:
        image: image RGB as numpy array
        mask: mask (True/False o 0/255)
        background_color: RGB color for background (default: white)
        background_type: type of background
            - 'solid': solid color
            - 'transparent': PNG alpha channel
            - 'blur': blurred background
            - 'original': keep original background (overlay)
        blur_kernel_size: kernel size for blur
    
    Returns:
        masked image
    """
    # normalize mask
    if mask.dtype == np.uint8:
        mask = mask > 127
    
    if background_type == 'solid':
        output = np.full_like(image, background_color, dtype=np.uint8)
        output[mask] = image[mask]
        return output
    
    elif background_type == 'transparent':
        output = np.zeros((*image.shape[:2], 4), dtype=np.uint8)
        output[..., :3] = image
        output[..., 3] = (mask * 255).astype(np.uint8)
        return output
    
    elif background_type == 'blur':
        blurred = cv2.GaussianBlur(image, (blur_kernel_size, blur_kernel_size), 0)
        output = blurred.copy()
        output[mask] = image[mask]
        return output
    
    elif background_type == 'original':
        # Overlay semi-trasparente 
        output = image.copy()
        # make background darker
        output[~mask] = (output[~mask] * 0.3).astype(np.uint8)
        return output
    
    else:
        raise ValueError(f"Unknown background_type: {background_type}")


def crop_to_mask(
    image: np.ndarray,
    mask: np.ndarray,
    padding: int = 0
) -> Tuple[np.ndarray, dict]:
    """
    Crop image to the mask
    
    Args:
        image: RGB image
        mask: inary mask
        padding: pixel to add as padding
    
    Returns:
        (cropped_image, info_crop)
    """

    if mask.dtype == np.uint8:
        mask = mask > 127
    
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    
    if not rows.any() or not cols.any():
        # empty mask
        return image, {'empty': True}
    
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    
    # Padding
    h, w = image.shape[:2]
    y_min = int(max(0, y_min - padding))
    y_max = int(min(h, y_max + padding + 1))
    x_min = int(max(0, x_min - padding))
    x_max = int(min(w, x_max + padding + 1))
    
    # Crop
    cropped = image[y_min:y_max, x_min:x_max]
    
    crop_info = {
        'empty': False,
        'bbox': (x_min, y_min, x_max, y_max),
        'original_size': (w, h),
        'cropped_size': (x_max - x_min, y_max - y_min)
    }
    
    return cropped, crop_info


def apply_masks_to_dataset(
    images_dir: str,
    masks_dir: str,
    output_dir: str,
    background_type: Literal['solid', 'transparent', 'blur', 'original'] = 'solid',
    background_color: Tuple[int, int, int] = (255, 255, 255),
    crop_to_content: bool = False,
    crop_padding: int = 10,
    preserve_structure: bool = True,
    output_format: str = 'png',
    mask_suffix: str = '_mask',
    save_stats: bool = True
):
    """
    Apply masks to all images in dataset.
    It generates a folder with all the images of the dataset with the application of the mask.
    The background is handeled by the parameter 'background_type'
    
    Args:
        images_dir: Directory with original images (IMG_ID/filename.jpg)
        masks_dir: Directory with binary masks (IMG_ID/filename_mask.png)
        output_dir: Directory output 
        background_type: ('solid', 'transparent', 'blur', 'original')
        background_color: RGB color dor solid background
        crop_to_content: If True, crop image to mask content
        crop_padding: Padding to add at the cropped image
        preserve_structure: keep directory structure IMG_ID/filename
        output_format: Output ('png', 'jpg')
        mask_suffix: (default: '_mask')
        save_stats: Save statistic in JSON
    
    Returns:
        list of results
    """
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    image_extensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff']
    all_images = []
    
    for img_id_dir in sorted(images_dir.iterdir()):
        if not img_id_dir.is_dir():
            continue
        
        img_id = img_id_dir.name
        
        for img_file in sorted(img_id_dir.iterdir()):
            if img_file.suffix.lower() in image_extensions:
                all_images.append({
                    'path': img_file,
                    'img_id': img_id,
                    'filename': img_file.name,
                    'stem': img_file.stem
                })
    
    results = []
    success_count = 0
    no_mask_count = 0
    error_count = 0
    
    for item in tqdm(all_images, desc="Appling Masks"):
        try:
            image = cv2.imread(str(item['path']))
            if image is None:
                results.append({
                    'success': False,
                    'img_id': item['img_id'],
                    'filename': item['filename'],
                    'error': 'Impossibile caricare immagine'
                })
                error_count += 1
                continue
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # find mask
            if preserve_structure:
                mask_path = masks_dir / item['img_id'] / f"{item['stem']}{mask_suffix}.png"
            else:
                mask_path = masks_dir / f"{item['img_id']}_{item['stem']}{mask_suffix}.png"
            
            if not mask_path.exists():
                mask_path = masks_dir / item['img_id'] / f"{item['stem']}{mask_suffix}.png"
            
            if not mask_path.exists():
                results.append({
                    'success': False,
                    'img_id': item['img_id'],
                    'filename': item['filename'],
                    'error': f'Maschera non trovata: {mask_path.name}'
                })
                no_mask_count += 1
                continue
            
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                results.append({
                    'success': False,
                    'img_id': item['img_id'],
                    'filename': item['filename'],
                    'error': 'Impossibile caricare maschera'
                })
                error_count += 1
                continue
            
            # apply mask
            masked_image = apply_mask_to_image(
                image_rgb,
                mask,
                background_color=background_color,
                background_type=background_type
            )
            
            # crop
            crop_info = None
            if crop_to_content:
                # never crop transparent version
                if background_type == 'transparent':
                    img_to_crop = masked_image[..., :3]
                    mask_to_crop = mask
                else:
                    img_to_crop = masked_image
                    mask_to_crop = mask
                
                cropped, crop_info = crop_to_mask(img_to_crop, mask_to_crop, crop_padding)
                
                if not crop_info['empty']:
                    # if trasparent, crop alpha channel
                    if background_type == 'transparent':
                        alpha_cropped = masked_image[..., 3][
                            crop_info['bbox'][1]:crop_info['bbox'][3],
                            crop_info['bbox'][0]:crop_info['bbox'][2]
                        ]
                        masked_image = np.dstack([cropped, alpha_cropped])
                    else:
                        masked_image = cropped
            
            # output path
            if preserve_structure:
                out_dir = output_dir / item['img_id']
                out_dir.mkdir(exist_ok=True)
                out_filename = f"{item['stem']}.{output_format}"
            else:
                out_filename = f"{item['img_id']}_{item['stem']}.{output_format}"
            
            out_path = (out_dir if preserve_structure else output_dir) / out_filename
            
            # Save
            if background_type == 'transparent':
                # PNG alpha channel
                cv2.imwrite(str(out_path), cv2.cvtColor(masked_image, cv2.COLOR_RGBA2BGRA))
            else:
                # BGR
                cv2.imwrite(str(out_path), cv2.cvtColor(masked_image, cv2.COLOR_RGB2BGR))
            
            results.append({
                'success': True,
                'img_id': item['img_id'],
                'filename': item['filename'],
                'output_path': str(out_path),
                'original_size': image_rgb.shape[:2],
                'output_size': masked_image.shape[:2],
                'crop_info': crop_info
            })
            success_count += 1
            
        except Exception as e:
            results.append({
                'success': False,
                'img_id': item['img_id'],
                'filename': item['filename'],
                'error': str(e)
            })
            error_count += 1
    
    # Save statistics
    if save_stats:
        stats_file = output_dir / 'masking_stats.json'
        stats_data = {
            'images_dir': str(images_dir),
            'masks_dir': str(masks_dir),
            'output_dir': str(output_dir),
            'background_type': background_type,
            'crop_to_content': crop_to_content,
            'total_images': len(all_images),
            'success_count': success_count,
            'no_mask_count': no_mask_count,
            'error_count': error_count,
            'results': results
        }
        
        with open(stats_file, 'w') as f:
            json.dump(stats_data, f, indent=2)
    
    return results


def create_comparison_grid(
    images_dir: str,
    masks_dir: str,
    masked_dir: str,
    output_path: str = 'comparison_grid.png',
    n_samples: int = 6,
    mask_suffix: str = '_mask'
):
    """
    create comparative grid:  original | mask | result
    
    Args:
        images_dir: Directory original images
        masks_dir: Directory masks
        masked_dir: Directory masked images
        output_path: output pat to save comparison grid (image)
        n_samples: sample to display
        mask_suffix: mask suffix
    """
    import random
    import matplotlib.pyplot as plt
    
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    masked_dir = Path(masked_dir)
    
    masked_files = []
    for img_id_dir in masked_dir.iterdir():
        if img_id_dir.is_dir():
            for f in img_id_dir.iterdir():
                if f.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                    masked_files.append({
                        'path': f,
                        'img_id': img_id_dir.name,
                        'stem': f.stem
                    })
    
    # select raandom items
    samples = random.sample(masked_files, min(n_samples, len(masked_files)))
    
    # create grid
    fig, axes = plt.subplots(len(samples), 3, figsize=(15, 5*len(samples)))
    if len(samples) == 1:
        axes = axes.reshape(1, -1)
    
    for idx, sample in enumerate(samples):
        # original
        orig_path = images_dir / sample['img_id'] / f"{sample['stem']}.jpg"
        if not orig_path.exists():
            # test other extensions
            for ext in ['.jpeg', '.png', '.tif', '.tiff']:
                test_path = images_dir / sample['img_id'] / f"{sample['stem']}{ext}"
                if test_path.exists():
                    orig_path = test_path
                    break
        
        # Load mask
        mask_path = masks_dir / sample['img_id'] / f"{sample['stem']}{mask_suffix}.png"
        
        # Load masked image
        masked_path = sample['path']
        
        if orig_path.exists():
            orig = cv2.imread(str(orig_path))
            orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
            axes[idx, 0].imshow(orig)
        axes[idx, 0].set_title(f"Original\n{sample['img_id']}/{sample['stem']}")
        axes[idx, 0].axis('off')
        
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            axes[idx, 1].imshow(mask, cmap='gray')
        axes[idx, 1].set_title('Mask')
        axes[idx, 1].axis('off')
        
        masked = cv2.imread(str(masked_path))
        if masked.shape[2] == 4:  # RGBA
            masked = cv2.cvtColor(masked, cv2.COLOR_BGRA2RGBA)
        else:
            masked = cv2.cvtColor(masked, cv2.COLOR_BGR2RGB)
        axes[idx, 2].imshow(masked)
        axes[idx, 2].set_title('Masked Image')
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
