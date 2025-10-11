import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict, Any, List
from sklearn.metrics import accuracy_score, f1_score, classification_report
import warnings

class DualMouseDataset(Dataset):
    """
    Dataset that provides sequences from both mouse_id=1 and mouse_id=2 simultaneously.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        sequence_length: int = 32,
        frame_interval: int = 2,
        pose_columns: Optional[List[str]] = None,
        label_column: str = 'action',
        video_size: Optional[Tuple[float, float]] = None,
        normalize_mode: str = 'video',
        min_overlap_frames: int = 16,  # Minimum overlapping frames required
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()

        self.sequence_length = sequence_length
        self.frame_interval = frame_interval
        self.label_column = label_column
        self.video_size = video_size
        self.normalize_mode = normalize_mode
        self.dtype = dtype

        if pose_columns is None:
            self.pose_columns = [
                'ear_left_x', 'ear_right_x', 'hip_left_x', 'hip_right_x',
                'neck_x', 'nose_x', 'tail_base_x',
                'ear_left_y', 'ear_right_y', 'hip_left_y', 'hip_right_y',
                'neck_y', 'nose_y', 'tail_base_y'
            ]
        else:
            self.pose_columns = pose_columns

        # Split data by mouse
        self.mouse1_df = df[df['mouse_id'] == 1].sort_values('video_frame').reset_index(drop=True)
        self.mouse2_df = df[df['mouse_id'] == 2].sort_values('video_frame').reset_index(drop=True)

        if len(self.mouse1_df) == 0 or len(self.mouse2_df) == 0:
            raise ValueError("Both mouse_id=1 and mouse_id=2 must be present in the dataset")

        # Create frame mappings
        self.mouse1_frames = self.mouse1_df['video_frame'].to_numpy()
        self.mouse2_frames = self.mouse2_df['video_frame'].to_numpy()

        self.mouse1_frame_to_idx = {fr: i for i, fr in enumerate(self.mouse1_frames)}
        self.mouse2_frame_to_idx = {fr: i for i, fr in enumerate(self.mouse2_frames)}

        # Prepare features
        self.mouse1_features = self.mouse1_df[self.pose_columns].to_numpy(dtype=np.float32)
        self.mouse2_features = self.mouse2_df[self.pose_columns].to_numpy(dtype=np.float32)

        # Prepare labels (using mouse1 as primary, but could be combined)
        self.mouse1_labels = self.mouse1_df[self.label_column].to_numpy()

        # Create label mapping
        unique_labels = np.unique(self.mouse1_labels)
        self.label_to_idx = {label: idx for idx, label in enumerate(sorted(unique_labels))}
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        self.mouse1_labels_idx = np.array([self.label_to_idx[l] for l in self.mouse1_labels])

        # Initialize normalization
        self._init_normalization()

        # Find valid sequence pairs
        self._find_valid_pairs(min_overlap_frames)

        # Track x/y column indices for normalization
        self.x_idx = [i for i, c in enumerate(self.pose_columns) if c.endswith('_x')]
        self.y_idx = [i for i, c in enumerate(self.pose_columns) if c.endswith('_y')]

    def _init_normalization(self):
        """Initialize normalization parameters."""
        if self.normalize_mode == 'video':
            if self.video_size is None:
                raise ValueError("normalize_mode='video' requires video_size=(W,H)")
            self.vw, self.vh = self.video_size
            self.min_vec = None
            self.range_vec = None
        elif self.normalize_mode == 'dataset':
            # Compute min-max across both mice
            all_features = np.vstack([self.mouse1_features, self.mouse2_features])
            mins = all_features.min(axis=0)
            maxs = all_features.max(axis=0)
            self.min_vec = mins
            self.range_vec = np.where((maxs - mins) == 0, 1.0, (maxs - mins))
            self.vw = self.vh = None
        else:  # 'none'
            self.vw = self.vh = None
            self.min_vec = self.range_vec = None

    def _normalize_sequence(self, seq: np.ndarray) -> None:
        """Normalize sequence in-place."""
        if self.normalize_mode == 'video':
            seq[:, self.x_idx] = seq[:, self.x_idx] / self.vw
            seq[:, self.y_idx] = seq[:, self.y_idx] / self.vh
        elif self.normalize_mode == 'dataset':
            seq[:] = (seq - self.min_vec) / self.range_vec

    def _find_valid_pairs(self, min_overlap: int):
        """Find valid sequence pairs with sufficient temporal overlap."""
        valid_pairs = []

        # Required offsets for sequence
        offsets = np.array([k * self.frame_interval for k in range(self.sequence_length)])

        # Find overlapping time windows
        mouse1_valid_starts = []
        for i, start_frame in enumerate(self.mouse1_frames):
            required_frames = start_frame + offsets
            if all(fr in self.mouse1_frame_to_idx for fr in required_frames):
                mouse1_valid_starts.append((i, start_frame, required_frames))

        for m1_idx, m1_start, m1_frames in mouse1_valid_starts:
            # Find mouse2 sequences that overlap sufficiently
            for j, m2_start_frame in enumerate(self.mouse2_frames):
                m2_required = m2_start_frame + offsets
                if all(fr in self.mouse2_frame_to_idx for fr in m2_required):
                    # Check overlap
                    m1_set = set(m1_frames)
                    m2_set = set(m2_required)
                    overlap = len(m1_set.intersection(m2_set))

                    if overlap >= min_overlap:
                        valid_pairs.append((m1_idx, j, m1_frames, m2_required))

        self.valid_pairs = valid_pairs
        print(f"Found {len(valid_pairs)} valid sequence pairs with overlap >= {min_overlap}")

    def __len__(self):
        return len(self.valid_pairs)

    def __getitem__(self, idx: int):
        """
        Returns:
            mouse1_seq: (sequence_length, num_features)
            mouse2_seq: (sequence_length, num_features)  
            label: scalar label from mouse1
        """
        m1_start_idx, m2_start_idx, m1_frames, m2_frames = self.valid_pairs[idx]

        # Get row indices for required frames
        m1_row_indices = [self.mouse1_frame_to_idx[fr] for fr in m1_frames]
        m2_row_indices = [self.mouse2_frame_to_idx[fr] for fr in m2_frames]

        # Extract sequences
        mouse1_seq = self.mouse1_features[m1_row_indices].copy()
        mouse2_seq = self.mouse2_features[m2_row_indices].copy()

        # Normalize
        self._normalize_sequence(mouse1_seq)
        self._normalize_sequence(mouse2_seq)

        # Get label from last frame of mouse1 sequence
        label_idx = self.mouse1_labels_idx[m1_row_indices[-1]]

        return (
            torch.as_tensor(mouse1_seq, dtype=self.dtype),
            torch.as_tensor(mouse2_seq, dtype=self.dtype),
            torch.as_tensor(label_idx, dtype=torch.long)
        )

    def get_num_classes(self):
        return len(self.label_to_idx)

    def get_class_distribution(self):
        labels = [self.mouse1_labels_idx[self.valid_pairs[i][0]] for i in range(len(self.valid_pairs))]
        unique, counts = np.unique(labels, return_counts=True)
        return {self.idx_to_label[int(u)]: int(c) for u, c in zip(unique, counts)}


class DualMouseDatasetLazy(Dataset):
    """
    Dual mouse dataset that properly handles labels for BOTH mice.
    This addresses the NaN issue that could arise from training on only one mouse's labels
    while the model sees both mice.
    """

    DEFAULT_POSE_COLUMNS = [
        'ear_left_x', 'ear_right_x', 'hip_left_x', 'hip_right_x',
        'neck_x', 'nose_x', 'tail_base_x',
        'ear_left_y', 'ear_right_y', 'hip_left_y', 'hip_right_y',
        'neck_y', 'nose_y', 'tail_base_y'
    ]

    def __init__(
        self,
        df: pd.DataFrame,
        sequence_length: int = 32,
        frame_interval: int = 2,
        pose_columns: Optional[List[str]] = None,
        label_column: str = 'action',
        video_size: Optional[Tuple[float, float]] = None,
        normalize_mode: str = 'video',
        min_overlap_frames: int = 16,
        max_frame_gap: int = 5,
        label_strategy: str = 'dual_output',  # 'dual_output', 'joint_labels', 'mouse1_only'
        dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            label_strategy: How to handle labels from both mice:
                - 'dual_output': Predict both mouse actions separately (2 outputs)
                - 'joint_labels': Create combined action labels (mouse1_action + mouse2_action)
                - 'mouse1_only': Original behavior (only mouse1 labels)
        """
        super().__init__()

        self.sequence_length = sequence_length
        self.frame_interval = frame_interval
        self.pose_columns = pose_columns or self.DEFAULT_POSE_COLUMNS
        self.label_column = label_column
        self.video_size = video_size
        self.normalize_mode = normalize_mode.lower()
        self.min_overlap_frames = min_overlap_frames
        self.max_frame_gap = max_frame_gap
        self.label_strategy = label_strategy
        self.dtype = dtype

        # Prepare data
        self._prepare_data(df)
        self._init_normalization()
        self._create_label_mappings()
        self._compute_valid_starts()

        # Track x/y indices for normalization
        self.x_idx = [i for i, c in enumerate(self.pose_columns) if c.endswith('_x')]
        self.y_idx = [i for i, c in enumerate(self.pose_columns) if c.endswith('_y')]

        print(f"DualMouseDatasetDualLabels initialized:")
        print(f"  Mouse 1: {len(self.mouse1_df)} frames")
        print(f"  Mouse 2: {len(self.mouse2_df)} frames") 
        print(f"  Valid sequences: {len(self.valid_start_indices)}")
        print(f"  Label strategy: {label_strategy}")
        if label_strategy == 'dual_output':
            print(f"  Classes per mouse: {len(self.action_to_idx)}")
        elif label_strategy == 'joint_labels':
            print(f"  Joint classes: {len(self.joint_label_to_idx)}")

    def _prepare_data(self, df: pd.DataFrame):
        """Filter and sort data for both mice."""
        # Split by mouse and sort
        self.mouse1_df = df[df['mouse_id'] == 1].sort_values('video_frame').reset_index(drop=True)
        self.mouse2_df = df[df['mouse_id'] == 2].sort_values('video_frame').reset_index(drop=True)

        if len(self.mouse1_df) == 0 or len(self.mouse2_df) == 0:
            raise ValueError("Both mouse_id=1 and mouse_id=2 must be present")

        # Extract arrays for fast access
        self.mouse1_frames = self.mouse1_df['video_frame'].to_numpy()
        self.mouse2_frames = self.mouse2_df['video_frame'].to_numpy()

        self.mouse1_features = self.mouse1_df[self.pose_columns].to_numpy(dtype=np.float32)
        self.mouse2_features = self.mouse2_df[self.pose_columns].to_numpy(dtype=np.float32)

        self.mouse1_labels = self.mouse1_df[self.label_column].to_numpy()
        self.mouse2_labels = self.mouse2_df[self.label_column].to_numpy()

        # Build frame->index maps
        self.mouse1_frame_to_idx = {fr: i for i, fr in enumerate(self.mouse1_frames)}
        self.mouse2_frame_to_idx = {fr: i for i, fr in enumerate(self.mouse2_frames)}

    def _create_label_mappings(self):
        """Create label mappings based on strategy."""
        # Get all unique actions from both mice
        all_actions = np.concatenate([self.mouse1_labels, self.mouse2_labels])
        unique_actions = sorted(np.unique(all_actions))

        # Create action->index mapping (FIXED: start from 0, not 1)
        self.action_to_idx = {action: idx for idx, action in enumerate(unique_actions)}
        self.idx_to_action = {idx: action for action, idx in self.action_to_idx.items()}

        print(f"Action mapping (0-indexed): {self.action_to_idx}")

        # Convert string labels to integer indices
        self.mouse1_labels_idx = np.array([self.action_to_idx[a] for a in self.mouse1_labels])
        self.mouse2_labels_idx = np.array([self.action_to_idx[a] for a in self.mouse2_labels])

        if self.label_strategy == 'joint_labels':
            self._create_joint_labels()

    def _create_joint_labels(self):
        """Create joint action labels (mouse1_action + mouse2_action)."""
        unique_actions = list(self.action_to_idx.keys())

        # Create all possible combinations
        joint_labels = []
        for a1 in unique_actions:
            for a2 in unique_actions:
                joint_labels.append(f"{a1}_{a2}")

        # Create joint label mapping
        self.joint_label_to_idx = {label: idx for idx, label in enumerate(joint_labels)}
        self.idx_to_joint_label = {idx: label for label, idx in self.joint_label_to_idx.items()}

        print(f"Joint labels created: {len(joint_labels)} combinations")
        print(f"Examples: {list(self.joint_label_to_idx.keys())[:5]}")

    def _init_normalization(self):
        """Initialize normalization parameters."""
        if self.normalize_mode == 'video':
            if self.video_size is None:
                raise ValueError("normalize_mode='video' requires video_size=(W,H)")
            self.vw, self.vh = self.video_size
            self.min_vec = None
            self.range_vec = None
        elif self.normalize_mode == 'dataset':
            all_features = np.vstack([self.mouse1_features, self.mouse2_features])
            mins = all_features.min(axis=0)
            maxs = all_features.max(axis=0)
            self.min_vec = mins
            self.range_vec = np.where((maxs - mins) == 0, 1.0, (maxs - mins))
            self.vw = self.vh = None
        else:
            self.vw = self.vh = None
            self.min_vec = self.range_vec = None

    def _normalize_sequence(self, seq: np.ndarray):
        """Normalize sequence in-place."""
        if self.normalize_mode == 'video':
            if self.x_idx:
                seq[:, self.x_idx] = seq[:, self.x_idx] / self.vw
            if self.y_idx:
                seq[:, self.y_idx] = seq[:, self.y_idx] / self.vh
        elif self.normalize_mode == 'dataset':
            seq[:] = (seq - self.min_vec) / self.range_vec

    def _compute_valid_starts(self):
        """Compute valid start positions for mouse1 sequences."""
        self.required_offsets = np.array([k * self.frame_interval for k in range(self.sequence_length)])

        valid_starts = []
        for i in range(len(self.mouse1_frames)):
            start_frame = self.mouse1_frames[i]
            mouse1_frames_needed = start_frame + self.required_offsets

            if all(fr in self.mouse1_frame_to_idx for fr in mouse1_frames_needed):
                valid_starts.append(i)

        self.valid_start_indices = np.array(valid_starts)

        if len(self.valid_start_indices) == 0:
            raise ValueError("No valid sequences found")

    def _find_mouse2_sequence(self, mouse1_start_frame: int) -> Optional[np.ndarray]:
        """Find corresponding mouse2 sequence."""
        mouse1_frames = mouse1_start_frame + self.required_offsets

        for gap in range(-self.max_frame_gap, self.max_frame_gap + 1):
            mouse2_start_frame = mouse1_start_frame + gap
            mouse2_frames = mouse2_start_frame + self.required_offsets

            if all(fr in self.mouse2_frame_to_idx for fr in mouse2_frames):
                # Check overlap
                overlap = len(set(mouse1_frames).intersection(set(mouse2_frames)))
                if overlap >= self.min_overlap_frames:
                    return np.array([self.mouse2_frame_to_idx[fr] for fr in mouse2_frames])
        return None

    def __len__(self):
        return len(self.valid_start_indices)

    def __getitem__(self, idx: int):
        """Get dual mouse sequence with proper labels."""
        if idx >= len(self.valid_start_indices):
            raise IndexError(f"Index {idx} out of range")

        mouse1_start_idx = self.valid_start_indices[idx]
        mouse1_start_frame = self.mouse1_frames[mouse1_start_idx]

        # Get mouse1 sequence
        mouse1_frames_needed = mouse1_start_frame + self.required_offsets
        mouse1_row_indices = [self.mouse1_frame_to_idx[fr] for fr in mouse1_frames_needed]
        mouse1_seq = self.mouse1_features[mouse1_row_indices].copy()

        # Get mouse2 sequence
        mouse2_row_indices = self._find_mouse2_sequence(mouse1_start_frame)
        if mouse2_row_indices is None:
            # Fallback: use closest frames
            closest_idx = np.argmin(np.abs(self.mouse2_frames - mouse1_start_frame))
            closest_frame = self.mouse2_frames[closest_idx]
            mouse2_frames_needed = closest_frame + self.required_offsets
            mouse2_row_indices = []
            for fr in mouse2_frames_needed:
                if fr in self.mouse2_frame_to_idx:
                    mouse2_row_indices.append(self.mouse2_frame_to_idx[fr])
                else:
                    closest = np.argmin(np.abs(self.mouse2_frames - fr))
                    mouse2_row_indices.append(closest)
            mouse2_row_indices = np.array(mouse2_row_indices)

        mouse2_seq = self.mouse2_features[mouse2_row_indices].copy()

        # Normalize both sequences
        self._normalize_sequence(mouse1_seq)
        self._normalize_sequence(mouse2_seq)

        # Get labels based on strategy
        mouse1_label = self.mouse1_labels_idx[mouse1_row_indices[-1]]  # Last frame
        mouse2_label = self.mouse2_labels_idx[mouse2_row_indices[-1]]  # Last frame

        if self.label_strategy == 'dual_output':
            # Return both labels
            labels = torch.tensor([mouse1_label, mouse2_label], dtype=torch.long)
        elif self.label_strategy == 'joint_labels':
            # Create joint label
            mouse1_action = self.idx_to_action[mouse1_label]
            mouse2_action = self.idx_to_action[mouse2_label]
            joint_label_str = f"{mouse1_action}_{mouse2_action}"
            joint_label = self.joint_label_to_idx[joint_label_str]
            labels = torch.tensor(joint_label, dtype=torch.long)
        else:  # 'mouse1_only'
            labels = torch.tensor(mouse1_label, dtype=torch.long)

        # Add debugging checks for NaN values in features and labels
        if np.isnan(mouse1_seq).any() or np.isnan(mouse2_seq).any():
            print(f"NaN detected in features at index {idx}")
        if np.isnan(labels).any():
            print(f"NaN detected in labels at index {idx}")

        return (
            torch.as_tensor(mouse1_seq, dtype=self.dtype),
            torch.as_tensor(mouse2_seq, dtype=self.dtype),
            labels
        )

    def get_num_classes(self):
        """Return number of classes based on strategy."""
        if self.label_strategy == 'dual_output':
            return len(self.action_to_idx)
        elif self.label_strategy == 'joint_labels':
            return len(self.joint_label_to_idx)
        else:  # 'mouse1_only'
            return len(self.action_to_idx)

    def get_class_distribution(self):
        """Get class distribution."""
        if self.label_strategy == 'dual_output':
            # Return distribution for both mice
            mouse1_dist = {}
            mouse2_dist = {}

            # Sample a subset for efficiency
            sample_size = min(100, len(self))
            indices = np.random.choice(len(self), sample_size, replace=False)

            for idx in indices:
                _, _, labels = self[idx]
                m1_label, m2_label = labels.numpy()

                m1_action = self.idx_to_action[m1_label]
                m2_action = self.idx_to_action[m2_label]

                mouse1_dist[m1_action] = mouse1_dist.get(m1_action, 0) + 1
                mouse2_dist[m2_action] = mouse2_dist.get(m2_action, 0) + 1

            return {'mouse1': mouse1_dist, 'mouse2': mouse2_dist}

        elif self.label_strategy == 'joint_labels':
            joint_dist = {}
            sample_size = min(50, len(self))
            indices = np.random.choice(len(self), sample_size, replace=False)

            for idx in indices:
                _, _, label = self[idx]
                joint_action = self.idx_to_joint_label[label.item()]
                joint_dist[joint_action] = joint_dist.get(joint_action, 0) + 1
            return joint_dist

        else:  # 'mouse1_only'
            mouse1_dist = {}
            sample_size = min(100, len(self))
            indices = np.random.choice(len(self), sample_size, replace=False)

            for idx in indices:
                _, _, label = self[idx]
                action = self.idx_to_action[label.item()]
                mouse1_dist[action] = mouse1_dist.get(action, 0) + 1
            return mouse1_dist


def create_dual_mouse_dataloader_lazy(
    df: pd.DataFrame,
    primary_mouse_id: int = 1,
    secondary_mouse_id: int = 2,
    sequence_length: int = 32,
    frame_interval: int = 2,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    **dataset_kwargs
) -> DataLoader:
    """
    Create DataLoader with lazy dual mouse dataset.

    Args:
        df: DataFrame with mouse pose data
        primary_mouse_id: ID of primary mouse (used for labels)
        secondary_mouse_id: ID of secondary mouse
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
    dataset = DualMouseDatasetLazy(
        df=df,
        primary_mouse_id=primary_mouse_id,
        secondary_mouse_id=secondary_mouse_id,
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


# Example usage and testing
if __name__ == "__main__":
    # Test with sample data
    import pandas as pd
    import numpy as np

    def create_test_data():
        np.random.seed(42)
        data = []

        for mouse_id in [1, 2]:
            for frame in range(100):
                base_x = 400 + mouse_id * 100 + np.random.normal(0, 20)
                base_y = 300 + mouse_id * 50 + np.random.normal(0, 15)

                row = {
                    'video_frame': frame,
                    'mouse_id': mouse_id,
                    'ear_left_x': base_x - 10 + np.random.normal(0, 5),
                    'ear_right_x': base_x + 10 + np.random.normal(0, 5),
                    'hip_left_x': base_x - 15 + np.random.normal(0, 5),
                    'hip_right_x': base_x + 15 + np.random.normal(0, 5),
                    'neck_x': base_x + np.random.normal(0, 5),
                    'nose_x': base_x + 5 + np.random.normal(0, 5),
                    'tail_base_x': base_x - 20 + np.random.normal(0, 5),
                    'ear_left_y': base_y - 8 + np.random.normal(0, 3),
                    'ear_right_y': base_y - 8 + np.random.normal(0, 3),
                    'hip_left_y': base_y + 10 + np.random.normal(0, 3),
                    'hip_right_y': base_y + 10 + np.random.normal(0, 3),
                    'neck_y': base_y - 5 + np.random.normal(0, 3),
                    'nose_y': base_y - 12 + np.random.normal(0, 3),
                    'tail_base_y': base_y + 15 + np.random.normal(0, 3),
                    'target_id': 1,
                    'action': np.random.choice(['walking', 'sitting', 'grooming', 'exploring'])
                }
                data.append(row)

        return pd.DataFrame(data)

    # Test the lazy dataset
    print("Testing DualMouseDatasetLazy...")
    df = create_test_data()

    dataset = DualMouseDatasetLazy(
        df=df,
        sequence_length=16,  # Smaller for test
        frame_interval=2,
        video_size=(800, 600),
        normalize_mode='video',
        min_overlap_frames=8
    )

    print(f"Dataset length: {len(dataset)}")
    print(f"Classes: {dataset.get_num_classes()}")
    print(f"Distribution: {dataset.get_class_distribution()}")

    # Test a few samples
    for i in range(3):
        mouse1, mouse2, label = dataset[i]
        print(f"Sample {i}: shapes=({mouse1.shape}, {mouse2.shape}), label={label}")

    # Test dataloader
    print("\\nTesting DataLoader...")
    loader = create_dual_mouse_dataloader_lazy(df, batch_size=4, num_workers=0)

    for batch_idx, (m1, m2, labels) in enumerate(loader):
        print(f"Batch {batch_idx}: m1={m1.shape}, m2={m2.shape}, labels={labels.shape}")
        if batch_idx >= 2:
            break

    print("Test completed successfully!")
