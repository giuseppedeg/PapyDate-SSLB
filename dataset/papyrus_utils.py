"""
Script utility for PapyrusDataset
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from papyrus_dataset_pytorch import PapyrusDataset, generate_all_masks
import json


def explore_dataset(dataset_root: str):
    """explore dataset structure"""
    print("\n" + "="*80)
    print("EXPLORING DATASET")
    print("="*80)
    
    dataset = PapyrusDataset(root_dir=dataset_root)
    stats = dataset.get_stats()
    
    print(f"\n📊 GENERAL STATS")
    print(f"  Num of Images: {stats['total_images']}")
    print(f"  Number of TMs: {stats['num_img_ids']}")
    print(f"  Mean images for TM: {stats['avg_images_per_id']:.2f}")
    print(f"  Min imagea for TM: {stats['min_images_per_id']}")
    print(f"  Max images for TM: {stats['max_images_per_id']}")
    
    print(f"\n📁 DISTRIBUTION MTs")
    images_per_id = stats['images_per_id']
    for img_id in sorted(images_per_id.keys())[:10]:  # Mostra primi 10
        count = images_per_id[img_id]
        bar = "█" * min(count, 50)
        print(f"  {img_id}: {bar} ({count})")
    
    if len(images_per_id) > 10:
        print(f"  ... and other {len(images_per_id) - 10} TMs")
    
    return dataset, stats


def visualize_samples(dataset: PapyrusDataset, n_samples: int = 6):
    """dislapr random items of dataset"""
    import random
    
    indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
    
    n_cols = 3
    n_rows = (len(indices) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for idx, ax in enumerate(axes):
        if idx < len(indices):
            sample = dataset[indices[idx]]
            
            ax.imshow(sample['image'])
            title = f"{sample['img_id']}/{sample['filename']}\n"
            title += f"Shape: {sample['image'].shape}"
            ax.set_title(title, fontsize=10)
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=150, bbox_inches='tight')
    plt.close()


def check_image_sizes(dataset: PapyrusDataset):
    """Check images shape in dataset"""
    print("\n📐 IMAGES SHAPE ANALYSIS")
    
    sizes = []
    for i in range(len(dataset)):
        sample = dataset[i]
        h, w = sample['image'].shape[:2]
        sizes.append((w, h))
    
    sizes = np.array(sizes)
    
    print(f"  width - Min: {sizes[:, 0].min()}, Max: {sizes[:, 0].max()}, Media: {sizes[:, 0].mean():.1f}")
    print(f"  Heigh   - Min: {sizes[:, 1].min()}, Max: {sizes[:, 1].max()}, Media: {sizes[:, 1].mean():.1f}")
    

    unique_sizes = np.unique(sizes, axis=0)
    if len(unique_sizes) == 1:
        print(f"  ✓ All images have same dimension: {unique_sizes[0]}")
    else:
        print(f"  ⚠ {len(unique_sizes)} different shapes")
        print(f"    most common:")
        unique, counts = np.unique(sizes, axis=0, return_counts=True)
        sorted_idx = np.argsort(counts)[::-1]
        for i in sorted_idx[:5]:
            print(f"      {unique[i]} - {counts[i]} images")


def test_dataloader(dataset_root: str, batch_size: int = 4):
    """Test DataLoader"""
    from torch.utils.data import DataLoader
    from papyrus_dataset_pytorch import collate_fn
    
    print(f"\n🔄 TEST DATALOADER (batch_size={batch_size})")
    
    dataset = PapyrusDataset(root_dir=dataset_root)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn
    )
    
    batch = next(iter(dataloader))
    
    print(f"  Batch loaded!")
    print(f"  Num of images in the batch: {len(batch['images'])}")
    print(f"  TMs: {batch['img_ids']}")
    print(f"  Filenames: {batch['filenames']}")
    
    for idx, img in enumerate(batch['images']):
        print(f"  Image {idx}: shape={img.shape}, dtype={img.dtype}")


def preview_mask_generation(
    dataset_root: str,
    checkpoint_path: str,
    n_samples: int = 3,
    method: str = 'automatic'
):
    """Preview mask generation on few items"""
    from papyrus_dataset_pytorch import SAMMaskGenerator
    import random
    
    print(f"\n🎭 PREVIEW MASK GENERATION ({method})")
    
    dataset = PapyrusDataset(root_dir=dataset_root)
    mask_generator = SAMMaskGenerator(
        model_type="vit_h",
        checkpoint_path=checkpoint_path
    )
    
    indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
    
    fig, axes = plt.subplots(n_samples, 3, figsize=(15, 5*n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx, sample_idx in enumerate(indices):
        sample = dataset[sample_idx]
        image = sample['image']
        
        if method == 'automatic':
            mask = mask_generator.generate_mask_automatic(image)
        elif method == 'center_point':
            mask = mask_generator.generate_mask_with_point(image)
        elif method == 'center_box':
            mask = mask_generator.generate_mask_with_box(image)
        
        # Show
        axes[idx, 0].imshow(image)
        axes[idx, 0].set_title(f"{sample['img_id']}/{sample['filename']}")
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(mask, cmap='gray')
        axes[idx, 1].set_title(f"Maschera ({mask.sum()/mask.size*100:.1f}% coverage)")
        axes[idx, 1].axis('off')
        
        # Overlay
        overlay = image.copy()
        overlay[mask] = overlay[mask] * 0.7 + np.array([0, 255, 0]) * 0.3
        axes[idx, 2].imshow(overlay.astype(np.uint8))
        axes[idx, 2].set_title('Overlay')
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('mask_generation_preview.png', dpi=150, bbox_inches='tight')
    print(f"\n✅ Preview saved: mask_generation_preview.png")
    plt.close()

