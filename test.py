import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
from torch.utils.data import DataLoader
from Dataset.ReadData import split_data, load_data
from Model.DualPoseTransformer import DualPoseTransformer
from Model.DualPoseTransformer_pl import DualPoseTransformerLightning
import json
from Dataset.MultiMiceDataset import MultiMiceDatasetLazy


def test_dual_mouse_model(df, model, config=None):
    """
    Test dual mouse transformer model.

    Args:
        df: pandas DataFrame with mouse pose data
        model: trained model (SelfContainedDualPoseTransformer)
        config: optional config dict

    Returns:
        dict: test results
    """
    if config is None:
        config = {
            'sequence_length': 32,
            'frame_interval': 2,
            'video_size': (1280, 720),
            'normalize_mode': 'video',
            'batch_size': 16,
            'num_workers': 0
        }

    # Disable logging and checkpointing during testing
    config['log_dir'] = None
    config['checkpoint_dir'] = None

    try:
        # Use MultiMiceDatasetLazy for compatibility with new training loop
        mice_dfs = split_data(df)
        dataset = MultiMiceDatasetLazy(
            mice_dfs=mice_dfs,
            sequence_length=config['sequence_length'],
            frame_interval=config['frame_interval'],
            pose_columns=[
                'ear_left_x', 'ear_right_x', 'hip_left_x', 'hip_right_x',
                'neck_x', 'nose_x', 'tail_base_x',
                'ear_left_y', 'ear_right_y', 'hip_left_y', 'hip_right_y',
                'neck_y', 'nose_y', 'tail_base_y'
            ],
            video_size=config['video_size'],
            normalize_mode=config['normalize_mode'],
            sampling_technique=None  # No sampling during testing
        )

        print(f"Dataset: {len(dataset)} sequences, {dataset.get_num_classes()} classes")

        dataloader = DataLoader(
            dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=config['num_workers'],
            pin_memory=config.get('pin_memory', False),
            persistent_workers=True if config.get('num_workers', 0) > 0 else False
        )

        model.eval()
        device = next(model.parameters()).device

        all_mouse_preds = [[] for _ in range(dataset.num_mice)]
        all_mouse_labels = [[] for _ in range(dataset.num_mice)]
        all_mouse_probs = [[] for _ in range(dataset.num_mice)]

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Testing"):
                mouse_seqs, labels = batch[0], batch[1]
                mouse_seqs = [seq.to(device) for seq in mouse_seqs]
                labels = labels.to(device)

                outputs = model(mouse_seqs)
                # outputs: tuple of logits for each mouse
                for i, logits in enumerate(outputs):
                    probs = torch.softmax(logits, dim=1)
                    preds = torch.argmax(logits, dim=1)
                    all_mouse_preds[i].extend(preds.cpu().numpy())
                    all_mouse_labels[i].extend(labels[:, i].cpu().numpy())
                    all_mouse_probs[i].extend(probs.cpu().numpy())

        # Calculate metrics for each mouse
        mouse_accs = []
        mouse_confs = []
        for i in range(dataset.num_mice):
            preds = np.array(all_mouse_preds[i])
            labels_arr = np.array(all_mouse_labels[i])
            probs_arr = np.array(all_mouse_probs[i])
            acc = (preds == labels_arr).mean()
            conf = probs_arr.max(axis=1).mean()
            mouse_accs.append(acc)
            mouse_confs.append(conf)
            print(f"Mouse {i+1} accuracy: {acc:.4f}")
            print(f"Mouse {i+1} confidence: {conf:.3f}")

        overall_acc = np.mean(mouse_accs)
        print(f"Overall accuracy: {overall_acc:.4f}")

        results = {
            'mouse_accuracies': mouse_accs,
            'overall_accuracy': overall_acc,
            'mouse_confidences': mouse_confs,
            'mouse_predictions': all_mouse_preds,
            'mouse_labels': all_mouse_labels,
            'label_mapping': dataset.idx_to_label
        }

        return results

    except Exception as e:
        print(f"Test failed: {e}")
        return None


if __name__ == "__main__":
    # Load model

    PATH  = '/mnt/d/ML/Kaggle/MABe/Dataset/MABe-mouse-behavior-detection'
    meta_df = pd.read_csv(os.path.join(PATH, 'train.csv'))

    lab = 'CautiousGiraffe'
    lab_meta = meta_df[meta_df['lab_id'] == lab]


    print('Loading data...')
    PATH  = '/mnt/d/ML/Kaggle/MABe/Dataset/MABe-mouse-behavior-detection'
    lab = 'CautiousGiraffe'
    train_df, test_df = load_data(PATH, lab, split=0.7)
    # test_df = load_data(PATH, lab, split=None)  # Load full test data
    print("Data loaded")

    # Update the model loading logic to use the specified checkpoint and hyperparameters
    # checkpoint_path = 'checkpoints/2025-10-11_14-27-12/pose-transformer-epoch=09-val_acc=0.789.ckpt'
    # hyperparameters_path = 'checkpoints/2025-10-11_14-27-12/hyperparameters.json'
    # checkpoint_path = 'checkpoints/2025-10-12_19-06-19/pose-transformer-epoch=29-val_acc=0.974.ckpt'
    # hyperparameters_path = 'checkpoints/2025-10-12_19-06-19/hyperparameters.json'
    checkpoint_path = 'checkpoints/2025-10-12_22-53-09/pose-transformer-epoch=01-val_acc=0.802.ckpt'
    hyperparameters_path = 'checkpoints/2025-10-12_22-53-09/hyperparameters.json'

    # Load hyperparameters
    if os.path.exists(hyperparameters_path):
        with open(hyperparameters_path, 'r') as f:
            config = json.load(f)
        print(f"Loaded hyperparameters from: {hyperparameters_path}")
    else:
        raise FileNotFoundError(f"Hyperparameters file not found at: {hyperparameters_path}")

    # Load model checkpoint
    if os.path.exists(checkpoint_path):
        print(f"Loading model from checkpoint: {checkpoint_path}")
        model = DualPoseTransformerLightning.load_from_checkpoint(checkpoint_path, config=config)
    else:
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    print("Model created")

    # Test the model
    results = test_dual_mouse_model(test_df, model, config)

    if results:
        print("Test completed successfully")

        # Plot predicted and actual label distributions for all mice
        import matplotlib.pyplot as plt
        label_mapping = results['label_mapping']
        num_mice = len(results['mouse_predictions'])
        plt.figure(figsize=(6 * num_mice, 5))
        for i in range(num_mice):
            preds = results['mouse_predictions'][i]
            actuals = results['mouse_labels'][i]  # Assuming actual labels are available in results

            plt.subplot(1, num_mice, i+1)

            # Predicted labels
            labels_pred, counts_pred = np.unique(preds, return_counts=True)
            label_names_pred = [label_mapping[l] if l in label_mapping else str(l) for l in labels_pred]

            # Actual labels
            labels_actual, counts_actual = np.unique(actuals, return_counts=True)
            label_names_actual = [label_mapping[l] if l in label_mapping else str(l) for l in labels_actual]

            # Plot histograms
            width = 0.4
            x_pred = np.arange(len(labels_pred))
            x_actual = np.arange(len(labels_actual)) + width

            plt.bar(x_pred, counts_pred, width=width, label='Predicted', align='center')
            plt.bar(x_actual, counts_actual, width=width, label='Actual', align='center')

            plt.xticks(ticks=x_pred, labels=label_names_pred, rotation=45, ha='right')
            plt.xlabel('Label')
            plt.ylabel('Count')
            plt.title(f'Mouse {i+1} Label Distribution')
            plt.legend()

        plt.tight_layout()
        plt.show()
    else:
        print("Test failed")
