import os
from sam.mask_generator import generate_all_masks
from sam.apply_masks import apply_masks_to_dataset, create_comparison_grid

if __name__ == "__main__":
    masks_test_root = '__masks_test/'
    config = {
        'dataset_root': 'data_papydate',             # Directory Dataset
        'output_dir': 'data_papydate/masks/',        # output Directory
        'checkpoint_path': 'sam_vit_h_4b8939.pth',  # Path checkpoint SAM
        'model_type': 'vit_h',                      # 'vit_h', 'vit_l', or 'vit_b'
        'method': 'automatic',                      # 'automatic', 'center_point', or 'center_box'
        'batch_size': 1,                            # 
        'num_workers': 1,                           # 
        'preserve_structure': True,                 # Keep structure IMG_ID/filename
        'save_format': 'png',                       # 'png' o 'npy'
        'save_stats': True,                         # Save statistics in JSON
        'verbose': True, 
        ## SAM Config
        'SAM_parameters':
            {
            'points_per_side': 2, #32
            'pred_iou_thresh': 0.86,
            'stability_score_thresh': 0.92,
            'crop_n_layers': 1,
            'crop_n_points_downscale_factor': 2,
            'min_mask_region_area': 100,
        }
    }
    
    ## Create BN masks using SAM
    results = generate_all_masks(**config)

    ## Apply masks to dataset images 
    # results_test = apply_masks_to_dataset(
    #     images_dir=os.path.join(config['dataset_root'], "imgs"),
    #     masks_dir=config['output_dir'],
    #     output_dir=masks_test_root,
    #     background_type='original', # ['solid', 'transparent', 'blur', 'original']
    #     background_color=(255, 255, 255),  # Bianco
    #     preserve_structure=True,
    #     output_format='png',
    #     crop_to_content = True,
    #     crop_padding = 10,
    # )


    ## creates grid comparison images
    ## The comparison images contain the original image, the mask, and the applyed mask image 
    # create_comparison_grid(
    #     images_dir=os.path.join(config['dataset_root'], "imgs"),
    #     masks_dir=config['output_dir'],
    #     masked_dir=masks_test_root,
    #     output_path='comparison_before_after.png',
    #     n_samples=9  # 3x3 grid
    # )
    
    print(f"\nMasks saved in: {config['output_dir']}")
