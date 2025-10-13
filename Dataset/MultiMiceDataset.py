import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict, Any, List
from sklearn.metrics import accuracy_score, f1_score, classification_report
import math
import warnings

class MultiMiceDatasetLazy(Dataset):
    """
    Dataset that handles multiple mice sequences simultaneously with positional encoding.
    Zero-padded tokens do not receive positional encoding.
    For each video frame, it creates tokens for all mice including their previous n frames.
    Handles cases where not all mice are present in every frame by zero-padding.
    """

    DEFAULT_POSE_COLUMNS = [
        'ear_left_x', 'ear_right_x', 'hip_left_x', 'hip_right_x',
        'neck_x', 'nose_x', 'tail_base_x',
        'ear_left_y', 'ear_right_y', 'hip_left_y', 'hip_right_y',
        'neck_y', 'nose_y', 'tail_base_y'
    ]

    def __init__(
        self,
        mice_dfs: Dict[int, pd.DataFrame],
        sequence_length: int = 32,
        frame_interval: int = 2,
        pose_columns: Optional[List[str]] = None,
        label_column: str = 'action',
        video_size: Optional[Tuple[float, float]] = None,
        normalize_mode: str = 'video',
        d_model: int = 128,  # Dimension of the model for positional encoding
        dtype: torch.dtype = torch.float32,
        sampling_technique: str = 'oversample',  # New parameter for sampling technique
    ):
        """
        Args:
            mice_dfs: Dictionary of dataframes for each mouse {mouse_id: dataframe}
            sequence_length: Number of frames in each sequence
            frame_interval: Interval between frames in sequence
            pose_columns: List of pose column names to use
            label_column: Name of the label column
            video_size: Tuple of (width, height) for video normalization
            normalize_mode: One of ['video', 'dataset', 'none']
            d_model: Dimension for positional encoding
            dtype: Torch data type for tensors
            sampling_technique: Sampling technique for handling class imbalance
        """
        super().__init__()

        self.sequence_length = sequence_length
        self.frame_interval = frame_interval
        self.pose_columns = pose_columns or self.DEFAULT_POSE_COLUMNS
        self.label_column = label_column
        self.video_size = video_size
        self.normalize_mode = normalize_mode.lower() if normalize_mode else 'none'
        self.d_model = d_model
        self.dtype = dtype

        # New attributes for sampling technique
        self.sampling_technique = sampling_technique.lower() if sampling_technique else 'none'
        if self.sampling_technique not in ['oversample', 'undersample', 'none']:
            raise ValueError("Invalid sampling technique. Choose from 'oversample', 'undersample', or 'none'.")

        # Store mouse IDs and their data
        self.mouse_ids = sorted(mice_dfs.keys())
        self.num_mice = len(self.mouse_ids)

        # Initialize positional encoding
        self._init_positional_encoding()
        
        # Prepare data for each mouse
        self._prepare_data(mice_dfs)
        self._init_normalization()
        self._create_label_mappings()
        self._find_valid_frames()

        # Track x/y indices for normalization
        self.x_idx = [i for i, c in enumerate(self.pose_columns) if c.endswith('_x')]
        self.y_idx = [i for i, c in enumerate(self.pose_columns) if c.endswith('_y')]

        print(f"MultiMiceDatasetLazy initialized:")
        print(f"  Number of mice: {self.num_mice}")
        print(f"  Mouse IDs: {self.mouse_ids}")
        print(f"  Valid frames: {len(self.valid_frames)}")
        print(f"  Sequence length: {sequence_length}")
        print(f"  Frame interval: {frame_interval}")

    def _prepare_data(self, mice_dfs: Dict[int, pd.DataFrame]):
        """Prepare data arrays and maps for each mouse."""
        self.mice_data = {}
        all_frames = set()

        for mouse_id, df in mice_dfs.items():
            # Sort by frame
            df_sorted = df.sort_values('video_frame').reset_index(drop=True)
            
            # Extract arrays
            frames = df_sorted['video_frame'].to_numpy()
            features = df_sorted[self.pose_columns].to_numpy(dtype=np.float32)
            labels = df_sorted[self.label_column].to_numpy()
            target_ids = df_sorted['target_id'].to_numpy()
            
            # Create frame to index mapping
            frame_to_idx = {fr: i for i, fr in enumerate(frames)}
            
            # Store data
            self.mice_data[mouse_id] = {
                'frames': frames,
                'features': features,
                'labels': labels,
                'target_ids': target_ids,
                'frame_to_idx': frame_to_idx
            }
            
            all_frames.update(frames)
        
        # Store sorted unique frames
        self.all_frames = np.array(sorted(all_frames))

    def _init_normalization(self):
        """Initialize normalization parameters."""
        if self.normalize_mode == 'video':
            if self.video_size is None:
                raise ValueError("normalize_mode='video' requires video_size=(W,H)")
            self.vw, self.vh = self.video_size
            self.min_vec = None
            self.range_vec = None
        elif self.normalize_mode == 'dataset':
            # Stack all features from all mice
            all_features = np.vstack([data['features'] for data in self.mice_data.values()])
            mins = all_features.min(axis=0)
            maxs = all_features.max(axis=0)
            self.min_vec = mins
            self.range_vec = np.where((maxs - mins) == 0, 1.0, (maxs - mins))
            self.vw = self.vh = None
        else:
            self.vw = self.vh = None
            self.min_vec = self.range_vec = None

    def _create_label_mappings(self):
        """Create label mappings for actions."""
        # Get all unique actions from all mice
        all_labels = np.concatenate([data['labels'] for data in self.mice_data.values()])
        unique_labels = sorted(np.unique(all_labels))
        
        # Create label mappings
        self.label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        
        print(f"Action mapping: {self.label_to_idx}")

    def _find_valid_frames(self):
        """Find frames where we can extract valid sequences and apply sampling technique considering all mice."""
        required_offsets = np.array([k * self.frame_interval for k in range(self.sequence_length)])

        valid_frames = []
        frame_labels = {mouse_id: [] for mouse_id in self.mouse_ids}  # To store labels for each mouse

        for frame in self.all_frames:
            sequence_frames = frame + required_offsets
            valid = False
            labels_per_mouse = {}

            for mouse_id, mouse_data in self.mice_data.items():
                if all(fr in mouse_data['frame_to_idx'] for fr in sequence_frames):
                    valid = True
                    last_frame_idx = mouse_data['frame_to_idx'][sequence_frames[-1]]
                    labels_per_mouse[mouse_id] = mouse_data['labels'][last_frame_idx]
                else:
                    labels_per_mouse[mouse_id] = None

            if valid:
                valid_frames.append(frame)
                for mouse_id, label in labels_per_mouse.items():
                    frame_labels[mouse_id].append(label)

        if len(valid_frames) == 0:
            raise ValueError("No valid sequences found")

        # Apply sampling technique considering all mice
        sampled_frames = []
        for mouse_id, labels in frame_labels.items():
            labels = np.array(labels)
            unique_labels, counts = np.unique(labels[labels != None], return_counts=True)

            if self.sampling_technique == 'oversample':
                max_count = counts.max()
                for label in unique_labels:
                    label_frames = [valid_frames[i] for i in range(len(valid_frames)) if frame_labels[mouse_id][i] == label]
                    sampled_frames.extend(np.random.choice(label_frames, size=max_count, replace=True))
            elif self.sampling_technique == 'undersample':
                min_count = counts.min()
                for label in unique_labels:
                    label_frames = [valid_frames[i] for i in range(len(valid_frames)) if frame_labels[mouse_id][i] == label]
                    sampled_frames.extend(np.random.choice(label_frames, size=min_count, replace=False))
            else:
                sampled_frames.extend(valid_frames)

        self.valid_frames = np.array(sampled_frames)

        print("Class distribution after sampling:")
        for mouse_id, labels in frame_labels.items():
            unique_labels, counts = np.unique(labels[labels != None], return_counts=True)
            print(f"Mouse {mouse_id}:")
            for label, count in zip(unique_labels, counts):
                print(f"  Label {label}: {count}")

    def _normalize_sequence(self, seq: np.ndarray):
        """Normalize sequence in-place."""
        if seq is None:
            return None
            
        if self.normalize_mode == 'video':
            if self.x_idx:
                seq[:, self.x_idx] = seq[:, self.x_idx] / self.vw
            if self.y_idx:
                seq[:, self.y_idx] = seq[:, self.y_idx] / self.vh
        elif self.normalize_mode == 'dataset':
            seq[:] = (seq - self.min_vec) / self.range_vec
        
        return seq

    def _init_positional_encoding(self):
        """Initialize positional encoding table."""
        pe = torch.zeros(self.sequence_length, self.d_model)
        position = torch.arange(0, self.sequence_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, self.d_model, 2).float() * (-math.log(10000.0) / self.d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe


    # Remove positional encoding: just return the actual pose features

    def _get_mouse_sequence(self, mouse_id: int, start_frame: int) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Get sequence and validity mask for a specific mouse, with zero padding if needed."""
        mouse_data = self.mice_data[mouse_id]
        sequence_frames = start_frame + np.array([k * self.frame_interval for k in range(self.sequence_length)])
        
        # Initialize sequence with zeros
        sequence = np.zeros((self.sequence_length, len(self.pose_columns)), dtype=np.float32)
        valid_mask = np.zeros(self.sequence_length, dtype=bool)
        
        # Fill available frames
        for i, frame in enumerate(sequence_frames):
            if frame in mouse_data['frame_to_idx']:
                idx = mouse_data['frame_to_idx'][frame]
                sequence[i] = mouse_data['features'][idx]
                valid_mask[i] = True
        
        # Get label and target_id from the last available frame
        last_valid_idx = np.where(valid_mask)[0][-1] if valid_mask.any() else -1
        if last_valid_idx >= 0:
            frame_idx = mouse_data['frame_to_idx'][sequence_frames[last_valid_idx]]
            label = mouse_data['labels'][frame_idx]
            target_id = mouse_data['target_ids'][frame_idx]
            label_idx = self.label_to_idx[label]
        else:
            label_idx = -1  # Invalid label
            target_id = -1  # Invalid target
        
        return sequence, valid_mask, label_idx, target_id

    def __len__(self):
        return len(self.valid_frames)

    def __getitem__(self, idx: int):
        """Get sequences with positional encoding for all mice at a given frame index."""
        if idx >= len(self.valid_frames):
            raise IndexError(f"Index {idx} out of range")
        
        start_frame = self.valid_frames[idx]
        
        # Get sequences, validity masks, labels, and target_ids for all mice
        sequences = []
        labels = []
        target_ids = []
        
        for mouse_id in self.mouse_ids:
            seq, valid_mask, label_idx, target_id = self._get_mouse_sequence(mouse_id, start_frame)
            if seq is not None:
                # Normalize sequence
                seq = self._normalize_sequence(seq)
                # Convert to tensor
                seq_tensor = torch.as_tensor(seq, dtype=self.dtype)
                valid_mask_tensor = torch.as_tensor(valid_mask, dtype=torch.bool)
                # Only use actual pose features (no positional encoding)
                sequences.append(seq_tensor)
                labels.append(label_idx)
                target_ids.append(target_id)
            else:
                # Create zero tensor with same shape as sequences with positional encoding
                zero_tensor = torch.zeros((self.sequence_length, len(self.pose_columns) + self.d_model), dtype=self.dtype)
                sequences.append(zero_tensor)
                labels.append(-1)  # Invalid label
                target_ids.append(-1)  # Invalid target
        
        # Ensure target_ids are valid integers (replace NaN or invalid with -1)
        target_ids_int = [int(t) if isinstance(t, (int, np.integer)) and not (isinstance(t, float) and np.isnan(t)) else -1 for t in target_ids]
        return (
            sequences,  # List of tensors with positional encoding
            torch.tensor(labels, dtype=torch.long),  # Labels for all mice
            torch.tensor(target_ids_int, dtype=torch.long)  # Target IDs for all mice
        )

    def get_num_classes(self):
        """Return number of action classes."""
        return len(self.label_to_idx)

    def get_class_distribution(self):
        """Get distribution of action classes across all mice."""
        distribution = {}
        for mouse_id, data in self.mice_data.items():
            mouse_dist = {}
            labels = data['labels']
            for label in labels:
                mouse_dist[label] = mouse_dist.get(label, 0) + 1
            distribution[f'mouse_{mouse_id}'] = mouse_dist
        return distribution


def create_multi_mouse_dataloader(
    mice_dfs: Dict[int, pd.DataFrame],
    sequence_length: int = 32,
    frame_interval: int = 2,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    **dataset_kwargs
) -> DataLoader:
    """
    Create DataLoader with multi-mouse dataset.
    
    Args:
        mice_dfs: Dictionary of dataframes for each mouse
        sequence_length: Number of frames per sequence
        frame_interval: Frame spacing
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of data loading workers
        pin_memory: Pin memory for GPU transfer
        **dataset_kwargs: Additional arguments for dataset
        
    Returns:
        DataLoader instance
    """
    dataset = MultiMiceDatasetLazy(
        mice_dfs=mice_dfs,
        sequence_length=sequence_length,
        frame_interval=frame_interval,
        **dataset_kwargs
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )

    return dataloader