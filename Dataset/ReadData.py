import pandas as pd 
import numpy as np 
import warnings
import os
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm 
warnings.filterwarnings('ignore')


def read_annot(index, meta_df, path):
    row = meta_df.iloc[index]
    lab_id = row['lab_id']
    video_id =  row['video_id']

    df = pd.read_parquet(
        os.path.join(path, 'train_annotation', lab_id, f'{video_id}.parquet'))
    return df
    
def read_track(index, meta_df, path,  wide=False):
    row = meta_df.iloc[index]
    lab_id = row['lab_id']
    video_id =  row['video_id']

    df = pd.read_parquet(
        os.path.join(path, 'train_tracking', lab_id, f'{video_id}.parquet'))

    body_parts = df['bodypart'].unique()
    
    if wide:
        df_wide = df.pivot_table(
            index=['video_frame', 'mouse_id'],
            columns='bodypart',
            values=['x', 'y'],
            aggfunc='mean'  # or 'first' depending on your context
        )
        df_wide.columns = [f"{body}_{dim}" for dim, body in df_wide.columns]
        df_wide = df_wide.reset_index()
        return df_wide, body_parts
    return df, body_parts

def split_data(df):
    """
    Split the dataframe into separate dataframes for each mouse.
    
    Args:
        df (pd.DataFrame): Input dataframe containing mouse tracking data
        
    Returns:
        dict: A dictionary where keys are mouse_ids and values are corresponding dataframes
        
    Example:
        >>> mouse_dfs = split_data(df)
        >>> mouse1_df = mouse_dfs[1]  # Get data for mouse 1
        >>> mouse2_df = mouse_dfs[2]  # Get data for mouse 2
    """
    # Get unique mouse IDs
    mouse_ids = df['mouse_id'].unique()
    
    # Create a dictionary to store separate dataframes
    mouse_dfs = {}
    
    # Split the data for each mouse
    for mouse_id in mouse_ids:
        mouse_dfs[mouse_id] = df[df['mouse_id'] == mouse_id].copy()
        
    return mouse_dfs

def load_data(PATH, lab, split=None):

    meta_df = pd.read_csv(os.path.join(PATH, 'train.csv'))
    
    lab_meta = meta_df[meta_df['lab_id'] == lab]

    print('Loading data...')
    if split is None:
        df, body_parts = create_df(lab_meta.index, meta_df, path=PATH)
        df.fillna({'action': 'nothing'}, inplace=True)
        x_columns = [col for col in df.columns if col.endswith('_x')]
        y_columns = [col for col in df.columns if col.endswith('_y')]

        # Calculate the median for x and y columns for each row
        overall_x_median = df[x_columns].median(axis=1)
        overall_y_median = df[y_columns].median(axis=1)

        # Fill NaN values in x and y columns using NumPy for faster computation
        df[x_columns] = df[x_columns].where(~df[x_columns].isna(), overall_x_median, axis=0)
        df[y_columns] = df[y_columns].where(~df[y_columns].isna(), overall_y_median, axis=0)

        return df
    else:
        split_idx = int(len(lab_meta.index) * split)
        train_df, body_parts = create_df(lab_meta.index[:split_idx], meta_df, path=PATH)

        test_df, body_parts = create_df(lab_meta.index[split_idx:], meta_df, path=PATH)

        train_df.fillna({'action': 'nothing'}, inplace=True)
        test_df.fillna({'action': 'nothing'}, inplace=True)

        x_columns = [col for col in train_df.columns if col.endswith('_x')]
        y_columns = [col for col in train_df.columns if col.endswith('_y')]

        # Calculate the median for x and y columns for each row
        overall_x_median = train_df[x_columns].median(axis=1)
        overall_y_median = train_df[y_columns].median(axis=1)

        # Fill NaN values in x and y columns using NumPy for faster computation
        train_df[x_columns] = train_df[x_columns].where(~train_df[x_columns].isna(), overall_x_median, axis=0)
        train_df[y_columns] = train_df[y_columns].where(~train_df[y_columns].isna(), overall_y_median, axis=0)
        test_df[x_columns] = test_df[x_columns].where(~test_df[x_columns].isna(), overall_x_median, axis=0)
        test_df[y_columns] = test_df[y_columns].where(~test_df[y_columns].isna(), overall_y_median, axis=0)
        
        return train_df, test_df
    

def summary_df(df):
    summary = []
    for col in df.columns:
        col_data = df[col]
        nan_ct = col_data.isna().sum()
        nan_pct = 100 * nan_ct / len(df)
        if col_data.dtype == 'object':
            unique_ct = col_data.nunique(dropna=True)
            summary.append({
                'column': col,
                'dtype': 'object',
                'unique_values': unique_ct,
                'min': None,
                'max': None,
                'nan_count': nan_ct,
                'nan_percent': nan_pct
            })
        elif np.issubdtype(col_data.dtype, np.number):
            rng_min = col_data.min()
            rng_max = col_data.max()
            summary.append({
                'column': col,
                'dtype': 'numeric',
                'unique_values': None,
                'min': rng_min,
                'max': rng_max,
                'nan_count': nan_ct,
                'nan_percent': nan_pct
            })
        else:
            # treat other types (dates, categoricals) as needed
            summary.append({
                'column': col,
                'dtype': str(col_data.dtype),
                'unique_values': col_data.nunique(dropna=True),
                'min': None,
                'max': None,
                'nan_count': nan_ct,
                'nan_percent': nan_pct
            })

    return pd.DataFrame(summary)

def merge_annot(df, annot):
    agent_idx = list(range(1, annot['agent_id'].max() + 1))
    
    df['target_id'] = np.nan
    df['action'] = np.nan
    
    for i in agent_idx: 
        temp = annot[annot['agent_id'] == i]
        #iterate through all rows 
        for j in temp.index:
            agent_id, target_id, action, start_frame, stop_frame = annot.iloc[j]
            mask = (df['mouse_id'] == agent_id) & \
                   (df['video_frame'] >= start_frame) & \
                   (df['video_frame'] <= stop_frame)
    
            df.loc[mask, 'action'] = action 
            df.loc[mask, 'target_id'] = target_id
    return df
    
def create_df(index, meta_df, path):
    df_list = [] 
    for i in tqdm(index):
        try:
            df, body_parts =read_track(i, meta_df=meta_df, wide=True, path=path)        
            annot = read_annot(i, meta_df=meta_df, path=path)
            df = merge_annot(df, annot)
    
            df_list.append(df)

        except Exception as e:
            print(f'could not load index {i} error {e}')

    df = pd.concat(df_list, ignore_index = True)     
    return df, body_parts



def plot_action_counts(df, lab=None):
    action_counts = df.groupby('action')['action'].value_counts().sort_values(ascending=True)
    action_counts.plot(kind='barh', color='skyblue')
    plt.xlabel('Count')
    plt.ylabel('action')
    plt.title(f'Action Count {lab}')
    plt.tight_layout()
    plt.show()

def action_type(df):
    self_act = df[df['mouse_id'] == df['target_id']]
    social_act = df[df['mouse_id'] != df['target_id']]
    
    return self_act['action'].unique(),  social_act['action'].unique()
