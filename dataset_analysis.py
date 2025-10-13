import pandas as pd
import os
from Dataset.ReadData import load_data, split_data
from Dataset.MultiMiceDataset import MultiMiceDatasetLazy
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Load dataset as in train.py
PATH = '/mnt/d/ML/Kaggle/MABe/Dataset/MABe-mouse-behavior-detection'
meta_df = pd.read_csv(os.path.join(PATH, 'train.csv'))

lab = 'CautiousGiraffe'
lab_meta = meta_df[meta_df['lab_id'] == lab]

print('Loading data...')
train_df, test_df = load_data(PATH, lab, split=0.8)
# train_df_list = split_data(train_df)
print(train_df.keys())
pose_cols = [
        'ear_left_x', 'ear_right_x', 'hip_left_x', 'hip_right_x',
        'neck_x', 'nose_x', 'tail_base_x',
        'ear_left_y', 'ear_right_y', 'hip_left_y', 'hip_right_y',
        'neck_y', 'nose_y', 'tail_base_y'
    ]

video_size = (600, 600)
data = MultiMiceDatasetLazy(split_data(test_df), video_size=video_size, pose_columns=pose_cols)
loader = DataLoader(data, batch_size=4, shuffle=True)

# Inspect a batch
batch = next(iter(loader))

print(len(batch))
mouse_seqs, labels = batch[0], batch[1]

mouse1_seq = mouse_seqs[0]
mouse2_seq = mouse_seqs[1]

print(mouse1_seq.shape, mouse2_seq.shape, labels.shape)
print(len(data))
# sequences, labels, targets = batch

# print(sequences[0].shape, labels.shape, targets.shape)
# # print(len(batch))

# print(data[0][0][0].shape)  # Shape of the first sequence
# nan_percentage = df.isna().mean() * 100
# print("Percentage of NaN values in each column:")
# print(nan_percentage)

# pd.set_option('display.max_columns', None)
# print(df.describe())

# Analyze label distribution for both mice in the whole dataset
labels_mouse1 = []
labels_mouse2 = []
for i in range(len(data)):
    _, labels, _ = data[i]
    labels_mouse1.append(labels[0].item())
    labels_mouse2.append(labels[1].item())

# Map label indices to names
label_names = [data.idx_to_label[i] for i in range(data.get_num_classes())]

import collections
count1 = collections.Counter(labels_mouse1)
count2 = collections.Counter(labels_mouse2)

# Prepare data for plotting
labels_sorted = sorted(set(labels_mouse1 + labels_mouse2))
names_sorted = [data.idx_to_label[i] for i in labels_sorted]
freq1 = [count1.get(i, 0) for i in labels_sorted]
freq2 = [count2.get(i, 0) for i in labels_sorted]

# Plot side by side
fig, ax = plt.subplots(figsize=(10, 5))
bar_width = 0.35
index = range(len(labels_sorted))
ax.bar(index, freq1, bar_width, label='Mouse 1')
ax.bar([i + bar_width for i in index], freq2, bar_width, label='Mouse 2')
ax.set_xlabel('Action Label')
ax.set_ylabel('Count')
ax.set_title('Label Distribution for Both Mice')
ax.set_xticks([i + bar_width / 2 for i in index])
ax.set_xticklabels(names_sorted, rotation=45)
ax.legend()
plt.tight_layout()
plt.show()