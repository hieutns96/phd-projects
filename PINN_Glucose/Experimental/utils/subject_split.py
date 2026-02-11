"""
Subject-level train/val/test splitting for ShanghaiT1DM dataset.
Ensures all recordings from same subject stay in same split.
"""

import os
import glob
from typing import Dict, List

# Fixed subject split (8:2:2)
TRAIN_SUBJECTS = ['1011', '1010', '1001', '1009', '1006', '1003', '1002', '1012']
VAL_SUBJECTS = ['1005', '1008']
TEST_SUBJECTS = ['1004', '1007']


def extract_subject_id(filename: str) -> str:
    """
    Extract subject ID from filename.
    Example: '1004_0_20210730.xlsx' -> '1004'
    """
    basename = os.path.basename(filename)
    return basename.split('_')[0]

def load_subject_files(data_dir: str) -> Dict[str, List[str]]:
    """
    Group all Excel files by subject ID.
    
    Returns:
        Dict mapping subject_id -> list of file paths
        Example: {'1004': ['/path/1004_0_20210730.xlsx', '/path/1004_1_20210805.xlsx'], ...}
    """
    all_files = []
    for ext in ["*.xlsx", "*.xls", "*.csv"]:
        all_files.extend(glob.glob(os.path.join(data_dir, ext)))
    all_files = [f for f in all_files if not f.endswith('Summary.xlsx')]
    
    subject_files = {}
    for filepath in all_files:
        subject_id = extract_subject_id(filepath)
        if subject_id not in subject_files:
            subject_files[subject_id] = []
        subject_files[subject_id].append(filepath)
    
    return subject_files

def get_split_files(data_dir: str) -> Dict[str, List[str]]:
    """
    Get train/val/test file lists based on subject split.
    
    Returns:
        Dict with keys 'train', 'val', 'test' mapping to file path lists
    """
    subject_files = load_subject_files(data_dir)
    
    splits = {
        'train': [],
        'val': [],
        'test': []
    }
    
    # Assign files to splits based on subject
    for subject_id, files in subject_files.items():
        if subject_id in TRAIN_SUBJECTS:
            splits['train'].extend(files)
        elif subject_id in VAL_SUBJECTS:
            splits['val'].extend(files)
        elif subject_id in TEST_SUBJECTS:
            splits['test'].extend(files)
        else:
            print(f"[WARN] Unknown subject {subject_id} - skipping")
    
    # Summary
    print(f"\nSubject Split Summary:")
    print(f"  Train: {len(TRAIN_SUBJECTS)} subjects, {len(splits['train'])} files")
    print(f"  Val:   {len(VAL_SUBJECTS)} subjects, {len(splits['val'])} files")
    print(f"  Test:  {len(TEST_SUBJECTS)} subjects, {len(splits['test'])} files")
    
    return splits


