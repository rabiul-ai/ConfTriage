'''
=============================== ABOUT CODING ==================================
conft3_certain_gemini_platt.py

NOTE:
This code makes an Excel file where we merge the Certain_Net (image) prediction
and the Gemini (text) prediction, and do Platt calibration on the Gemini prediction.

Steps:
1. Load Certain_Net prediction and Gemini prediction (both 955 nodules).
2. Merge both predictions by matching nodule ID.
3. Platt calibration of Gemini probability with patient-wise 5-fold CV
   (StratifiedGroupKFold, groups = patient ID, random state = 63).
   For each fold, the calibrator is fitted only on the training patients and
   applied to the test patients, so every calibrated probability is out-of-fold.
4. Save the final Excel file.
________________________________________________________
'''

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

RANDOM_STATE_RABIUL = 63
n_fold = 5

gemini_pred_file = r"C:\Rabiul\1. PhD Research\14. Fall 2026\ConfTriage Coding and Paper\Code\dataset\Gemini prediction with text 955.xlsx"
certainNet_pred_file = r"C:\Rabiul\1. PhD Research\14. Fall 2026\ConfTriage Coding and Paper\Code\code outputs\conft2_saving_certainNet_score\Certain_Net prediction with image 955.xlsx"

output_folder = r"code outputs\conft3_certain_gemini_platt"
output_file = os.path.join(output_folder, "Certain_Gemin_GeminiPlatt_preds.xlsx")

# Column names in the Gemini Excel file (change here if your file uses different names)
GEMINI_NID_COL = 'nodule ID'
GEMINI_TRUE_COL = 'true_label'
GEMINI_CLASS_COL = 'pred_label'
GEMINI_PROB_COL = 'pred_prob'          # Gemini probability of malignant (0 to 1)


"""======================= 1. Load both predictions ========================"""
certain_df = pd.read_excel(certainNet_pred_file)
gemini_df = pd.read_excel(gemini_pred_file)
print(f'Certain_Net rows = {len(certain_df)}, Gemini rows = {len(gemini_df)}')

certain_df = certain_df.rename(columns={
    'predicted_class': 'certainnet_pred_class',
    'predicted_prob': 'certainnet_prob',
})

gemini_df = gemini_df[[GEMINI_NID_COL, GEMINI_TRUE_COL, GEMINI_CLASS_COL, GEMINI_PROB_COL]].rename(columns={
    GEMINI_NID_COL: 'nodule_id',
    GEMINI_TRUE_COL: 'gemini_true_label',
    GEMINI_CLASS_COL: 'gemini_pred_class',
    GEMINI_PROB_COL: 'gemini_prob',
})

certain_df['nodule_id'] = certain_df['nodule_id'].astype(int)
gemini_df['nodule_id'] = gemini_df['nodule_id'].astype(int)


"""======================= 2. Merge by nodule ID ==========================="""
merged_df = pd.merge(certain_df, gemini_df, on='nodule_id', how='inner')
merged_df = merged_df.sort_values('nodule_id').reset_index(drop=True)
print(f'Merged rows = {len(merged_df)}')

missing = set(certain_df['nodule_id']) - set(gemini_df['nodule_id'])
if missing:
    print(f'WARNING: {len(missing)} Certain_Net nodules not found in Gemini file: {sorted(missing)[:20]}')
assert merged_df['nodule_id'].is_unique, 'Duplicate nodule IDs after merge, check the input files.'

# True label of both files must be the same for every nodule
n_mismatch = (merged_df['true_class'] != merged_df['gemini_true_label']).sum()
assert n_mismatch == 0, f'{n_mismatch} nodules have different true labels in Certain_Net and Gemini files.'
print('True label check passed: Certain_Net and Gemini labels match for all nodules.')


"""============ 3. Platt calibration (patient-wise 5-fold CV) =============="""
y = merged_df['true_class'].to_numpy()
groups = merged_df['patient_id'].astype(str).to_numpy()

# Platt scaling on the log-odds of the Gemini probability
eps = 1e-6
p = np.clip(merged_df['gemini_prob'].to_numpy(dtype=float), eps, 1 - eps)
X = np.log(p / (1 - p)).reshape(-1, 1)

platt_prob = np.zeros(len(merged_df))
fold_no = np.zeros(len(merged_df), dtype=int)

kf = StratifiedGroupKFold(n_splits=n_fold, shuffle=True, random_state=RANDOM_STATE_RABIUL)
for fold, (train_idx, test_idx) in enumerate(kf.split(X, y, groups=groups)):
    # no patient in both train and test
    assert not set(groups[train_idx]) & set(groups[test_idx]), f'Patient leakage in fold {fold + 1}'

    platt = LogisticRegression(C=1e10)   # almost no regularization = classic Platt scaling
    platt.fit(X[train_idx], y[train_idx])
    platt_prob[test_idx] = platt.predict_proba(X[test_idx])[:, 1]
    fold_no[test_idx] = fold + 1

    print(f'Fold {fold + 1}: train = {len(train_idx)}, test = {len(test_idx)} nodules, '
          f'A = {platt.coef_[0][0]:.4f}, B = {platt.intercept_[0]:.4f}')

merged_df['gemini_platt_prob'] = np.round(platt_prob, 4)
merged_df['gemini_platt_pred_class'] = (merged_df['gemini_platt_prob'] >= 0.5).astype(int)
merged_df['platt_fold'] = fold_no


"""======================= Quick check (before vs after) ==================="""
for name, prob in [('Gemini raw', p), ('Gemini Platt', platt_prob)]:
    print(f'{name:13s} AUC = {roc_auc_score(y, prob):.4f}, '
          f'Brier = {brier_score_loss(y, prob):.4f}, LogLoss = {log_loss(y, prob):.4f}')


"""======================= 4. Save final Excel ============================="""
final_cols = ['patient_id', 'nodule_id', 'true_class',
              'certainnet_pred_class', 'certainnet_prob',
              'gemini_pred_class', 'gemini_prob',
              'gemini_platt_pred_class', 'gemini_platt_prob', 'platt_fold']
final_df = merged_df[final_cols]

os.makedirs(output_folder, exist_ok=True)
final_df.to_excel(output_file, index=False)
print(f'Saved: {output_file}')
print(final_df.head())
