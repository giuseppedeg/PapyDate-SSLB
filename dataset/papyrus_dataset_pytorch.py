"""
PyTorch Dataset per papiri egiziani con struttura gerarchica
Genera maschere di segmentazione usando SAM attraverso DataLoader
"""

from torch.utils.data import Dataset
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict


class PapyrusDataset(Dataset):
    """
    Dataset structure:
    img/
       | --- TM_ID/
       |           | --- 0000.jpg
       |           | --- 0001.jpg
    """
    
    def __init__(
        self,
        root_dir: str,
        image_extensions: List[str] = ['.jpg', '.jpeg', '.png', '.tif', '.tiff'],
        transform=None,
        return_path: bool = True,
        verbose: bool = True
    ):
        """
        Args:
            root_dir: Rood directory (e.g. 'img/')
            image_extensions: List of image extansion to consider
            transform: Transforms
            return_path: If True, returns the image path
            verbose: abilitates the print on the standard out
        """
        self.root_dir = Path(root_dir)
        self.img_idr = self.root_dir / "imgs"
        self.transform = transform
        self.return_path = return_path
        self.verbose = verbose
        self.image_extensions = [ext.lower() for ext in image_extensions]
        
        # Find images
        self.image_paths = self._scan_images()
        
        if self.verbose:
            print(f"Dataset initialized:")
            print(f"  - Root: {self.root_dir}")
            print(f"  - Num of images: {len(self.image_paths)}")
            print(f"  - Num of TM directories: {len(self._get_img_ids())}")
    
    def _scan_images(self) -> List[Dict[str, any]]:
        """recursively find all images"""
        image_paths = []

        for img_id_dir in sorted(self.img_idr.iterdir()):
            if not img_id_dir.is_dir():
                continue
            
            img_id = img_id_dir.name
            
            for img_file in sorted(img_id_dir.iterdir()):
                if img_file.suffix.lower() in self.image_extensions:
                    image_paths.append({
                        'path': img_file,
                        'img_id': img_id,
                        'filename': img_file.name,
                        'relative_path': img_file.relative_to(self.img_idr)
                    })
        
        return image_paths
    
    def _get_img_ids(self) -> List[str]:
        """Returns the list of all unics TM""" 
        return sorted(list(set([item['img_id'] for item in self.image_paths])))
    
    def get_images_by_id(self, img_id: str) -> List[Dict]:
        """Returns all images for a given TM"""
        return [item for item in self.image_paths if item['img_id'] == img_id]
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Returns:
            dict con keys:
                - 'image': numpy array RGB
                - 'path': absolute path of the image (if self.return_path)
                - 'img_id': ID of directory (TM)
                - 'filename': file name
                - 'relative_path': path relativo alla root
        """
        item = self.image_paths[idx]
        
        image = cv2.imread(str(item['path']))
        if image is None:
            raise ValueError(f"Impossibile caricare: {item['path']}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            image = self.transform(image)
        
        result = {
            'image': image,
            'img_id': item['img_id'],
            'filename': item['filename'],
            'relative_path': str(item['relative_path'])
        }
        
        if self.return_path:
            result['path'] = str(item['path'])
        
        return result
    
    def get_stats(self) -> Dict:
        """Returns stats on dataset"""
        img_ids = self._get_img_ids()
        images_per_id = {}
        
        for img_id in img_ids:
            images_per_id[img_id] = len(self.get_images_by_id(img_id))
        
        return {
            'total_images': len(self.image_paths),
            'num_img_ids': len(img_ids),
            'images_per_id': images_per_id,
            'avg_images_per_id': np.mean(list(images_per_id.values())),
            'min_images_per_id': min(images_per_id.values()),
            'max_images_per_id': max(images_per_id.values())
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate function
    does not stack the images because of different possible dimensions
    """
    return {
        'images': [item['image'] for item in batch],
        'paths': [item['path'] for item in batch],
        'img_ids': [item['img_id'] for item in batch],
        'filenames': [item['filename'] for item in batch],
        'relative_paths': [item['relative_path'] for item in batch]
    }

