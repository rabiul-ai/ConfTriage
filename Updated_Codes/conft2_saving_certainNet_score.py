'''
Load the saved score pickle (patient-wise 5-fold CV) and save
patient ID, nodule ID, true class, predicted class, predicted prob to Excel.

Order logic:
In training, for each fold the test nodules were taken in test_idx order,
and Image_score['y_true_all'/'y_pred_all'/'y_proba_all'] were extended fold by fold.
The fold split CSV saved by the training code lists test nodules in exactly
the same order (fold 1 test_idx, fold 2 test_idx, ...), so row i of the CSV
matches element i of the *_all lists.
'''

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

n_nodule = '955'
model_tag = 'Eff'        # 'Eff' for EfficientNetV2B0, 'Res' for ResNet50
code_no = 'c10'          # same code_no used in the training code
RANDOM_STATE_RABIUL = 63
n_fold = 5

input_folder = f'code outputs/conft1_certainNet_training_patient_CV {n_nodule}'
output_folder = 'code outputs/conft2_saving_certainNet_score'

pkl_file = f'{input_folder}/Image_score_{model_tag}_{n_nodule}.pkl'
split_csv = f'{input_folder}/{code_no} patient_wise_fold_split_{n_nodule}.csv'
excel_file = f'{output_folder}/Certain_Net prediction with image {n_nodule}.xlsx'


"""========================= Load pickle ==================================="""
with open(pkl_file, 'rb') as f:
    Image_score = pickle.load(f)

y_true_all = Image_score['y_true_all']
y_pred_all = Image_score['y_pred_all']
y_proba_all = Image_score['y_proba_all']
fold_sizes = [len(fold) for fold in Image_score['y_true_fold']]
print(f'Total predictions = {len(y_true_all)}, fold sizes = {fold_sizes}')


"""=============== Get nodule order (same as training) ====================="""
if os.path.exists(split_csv):
    # Saved by the training code: test nodules in exact training order
    split_df = pd.read_csv(split_csv)
else:
    # Rebuild the same split (same data filtering, same random state)
    df = pd.read_excel("LIDC-IDRI nodule metadata.xlsx")
    df = df[df['malignancy'] != 3]
    if n_nodule == '955':
        df = df[df['nodule selected'] != 'No']
    df['label'] = df['malignancy'].apply(lambda x: 1 if x >= 4 else 0)

    y = df['label'].values
    nodule_ids = [str(i) for i in df['nodule ID'].to_numpy()]
    patient_ids = df['patient ID'].astype(str).to_numpy()

    kf = StratifiedGroupKFold(n_splits=n_fold, shuffle=True, random_state=RANDOM_STATE_RABIUL)
    folds = list(kf.split(np.zeros(len(nodule_ids)), y, groups=patient_ids))

    rows = []
    for fold, (train_idx, test_idx) in enumerate(folds):
        for i in test_idx:
            rows.append({'fold': fold + 1, 'nodule ID': nodule_ids[i],
                         'patient ID': patient_ids[i], 'label': int(y[i])})
    split_df = pd.DataFrame(rows)


"""========================= Sanity checks ================================="""
assert len(split_df) == len(y_true_all), 'Number of nodules does not match the pickle.'
assert split_df.groupby('fold', sort=True).size().tolist() == fold_sizes, 'Fold sizes do not match.'
assert (split_df['label'].to_numpy() == np.array(y_true_all)).all(), 'True labels do not match -> order is wrong.'
print('Order check passed: every prediction is matched to the correct nodule.')


"""========================= Build and save Excel =========================="""
result_df = pd.DataFrame({
    'patient_id': split_df['patient ID'].astype(str),
    'nodule_id': split_df['nodule ID'].astype(int),
    'true_class': y_true_all,
    'predicted_class': y_pred_all,
    'predicted_prob': y_proba_all,    # probability of malignant (class 1)
})

result_df.to_excel(excel_file, index=False)
print(f'Saved: {excel_file}')
print(result_df.head())
