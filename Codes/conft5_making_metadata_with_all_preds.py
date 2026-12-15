# Dec 3, 2026; Md Rabiul Islam, ECEN, TAMU, rabiul.kuet.bd@gmail.com
# Task: Make a single excel file which contains metadata and all models (certainNet, Gemini, Gemini-Platt, ConfTriage) predictions

import os
import pandas as pd


'''-----------------Loading Inputs--------------------'''
nodule_metadata = pd.read_excel("dataset/LIDC-IDRI nodule metadata 955.xlsx")
preds_certainNet_gemini_platt = pd.read_excel("code outputs/conft3_certain_gemini_platt/Certain_Gemin_GeminiPlatt_preds.xlsx")
preds_conftriage_tau = pd.read_excel("code outputs/conft4_nested_calibration_threshold_hoeffding/nested_oof_predictions.xlsx")


'''-----------------Merging Files--------------------'''
# match key names with metadata; drop label columns that are already in metadata
preds_certainNet_gemini_platt = preds_certainNet_gemini_platt.rename(columns={"patient_id": "patient ID", "nodule_id": "nodule ID"}).drop(columns=["true_class", "platt_fold"])
preds_conftriage_tau = preds_conftriage_tau.rename(columns={"patient_id": "patient ID", "nodule_id": "nodule ID", "test_fold": "fold"}).drop(columns=["true_label"])

merged_df = nodule_metadata.merge(preds_certainNet_gemini_platt, on=["patient ID", "nodule ID"])
merged_df = merged_df.merge(preds_conftriage_tau, on=["patient ID", "nodule ID"])

assert len(merged_df) == len(nodule_metadata), "Some patient ID / nodule ID did not match!"


# saving merged output file
output_folder = "code outputs/conft5_making_metadata_with_all_preds"
os.makedirs(output_folder, exist_ok=True)
merged_df.to_excel(os.path.join(output_folder, "LIDC-IDRI FINAL Metadata and Predictions.xlsx"), index=False)



# # Long code with more checking______________________________________________________

# import os
# import pandas as pd
# import numpy as np


# '''-----------------Loading Inputs--------------------'''
# nodule_metadata = pd.read_excel("dataset/LIDC-IDRI nodule metadata 955.xlsx")
# preds_certainNet_gemini_platt = pd.read_excel("code outputs/conft3_certain_gemini_platt/Certain_Gemin_GeminiPlatt_preds.xlsx")
# preds_conftriage_tau = pd.read_excel("code outputs/conft4_nested_calibration_threshold_hoeffding/nested_oof_predictions.xlsx")


# '''-----------------Preparing Keys--------------------'''
# KEYS = ["patient ID", "nodule ID"]          # key names used in the metadata file

# # rename prediction-file keys so they match the metadata column names
# preds_certainNet_gemini_platt = preds_certainNet_gemini_platt.rename(columns={"patient_id": "patient ID", "nodule_id": "nodule ID"})
# preds_conftriage_tau = preds_conftriage_tau.rename(columns={"patient_id": "patient ID", "nodule_id": "nodule ID"})

# # same data type and no extra spaces, so the keys match exactly
# for df in [nodule_metadata, preds_certainNet_gemini_platt, preds_conftriage_tau]:
#     df["patient ID"] = df["patient ID"].astype(str).str.strip()
#     df["nodule ID"] = df["nodule ID"].astype(int)

# # each (patient ID, nodule ID) pair must appear only once in every file
# for name, df in [("metadata", nodule_metadata),
#                  ("certainNet/Gemini/Platt", preds_certainNet_gemini_platt),
#                  ("ConfTriage", preds_conftriage_tau)]:
#     n_dup = df.duplicated(KEYS).sum()
#     assert n_dup == 0, f"{name}: {n_dup} duplicated (patient ID, nodule ID) pairs"


# '''-----------------Selecting & Renaming Prediction Columns--------------------'''
# preds1 = preds_certainNet_gemini_platt[KEYS + [
#     "platt_fold", "true_class",
#     "certainnet_pred_class", "certainnet_prob",
#     "gemini_pred_class", "gemini_prob",
#     "gemini_platt_pred_class", "gemini_platt_prob",
# ]]

# preds2 = preds_conftriage_tau[KEYS + [
#     "test_fold", "true_label",
#     "llm_prob_used", "tau_used", "kept_by_llm", "final_pred", "final_prob",
# ]].rename(columns={
#     "llm_prob_used": "conftriage_llm_prob",
#     "tau_used":      "conftriage_tau",
#     "kept_by_llm":   "conftriage_kept_by_llm",
#     "final_pred":    "conftriage_pred_class",
#     "final_prob":    "conftriage_prob",
# })


# '''-----------------Merging Files--------------------'''
# # validate="one_to_one" -> error if any key repeats; indicator -> shows which rows did not match
# merged_df = nodule_metadata.merge(preds1, on=KEYS, how="left", validate="one_to_one", indicator="_m1")
# merged_df = merged_df.merge(preds2, on=KEYS, how="left", validate="one_to_one", indicator="_m2")

# # every metadata row must have found its predictions in BOTH files
# unmatched = merged_df[(merged_df["_m1"] != "both") | (merged_df["_m2"] != "both")]
# assert len(unmatched) == 0, f"{len(unmatched)} metadata rows did not match:\n{unmatched[KEYS]}"
# assert len(merged_df) == len(nodule_metadata), "row count changed after merge"

# # safety checks: both files must agree on fold and true label
# assert (merged_df["platt_fold"] == merged_df["test_fold"]).all(), "fold mismatch between the two prediction files"
# assert (merged_df["true_class"] == merged_df["true_label"]).all(), "true label mismatch between the two prediction files"
# assert (merged_df["true_class"] == (merged_df["cancer label"] == "Y").astype(int)).all(), "true label does not match metadata 'cancer label'"

# # keep only one fold column and one label column
# merged_df = merged_df.drop(columns=["_m1", "_m2", "platt_fold", "true_label"])
# merged_df = merged_df.rename(columns={"test_fold": "fold", "true_class": "true_label"})


# '''-----------------Ordering Columns--------------------'''
# # full metadata first (original order), then fold, label, and all model predictions
# pred_cols = [
#     "fold", "true_label",
#     "certainnet_pred_class", "certainnet_prob",
#     "gemini_pred_class", "gemini_prob",
#     "gemini_platt_pred_class", "gemini_platt_prob",
#     "conftriage_llm_prob", "conftriage_tau", "conftriage_kept_by_llm",
#     "conftriage_pred_class", "conftriage_prob",
# ]
# merged_df = merged_df[list(nodule_metadata.columns) + pred_cols]

# print("Merged shape:", merged_df.shape)
# print(merged_df[KEYS + pred_cols].head())


# '''-----------------Saving Output--------------------'''
# output_folder = "code outputs/conft5_making_metadata_with_all_preds"
# os.makedirs(output_folder, exist_ok=True)
# merged_df.to_excel(os.path.join(output_folder, "LIDC-IDRI FINAL Metadata and Predictions.xlsx"), index=False)
# print("Saved to:", output_folder)