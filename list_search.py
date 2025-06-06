import pandas as pd
import os
import uuid
from sklearn.model_selection import train_test_split
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score, accuracy_score, roc_auc_score
from autogluon.multimodal import MultiModalPredictor
from IPython.display import Image as IPImage, display # For displaying images if in a notebook

# --- Configuration ---
TRAIN_CSV_PATH = './argumented_train_gt.csv' # Your CSV with absolute image paths 
TEST_CSV_PATH = './test_split_gt.csv'
# Column names in your CSV
ORIGINAL_IMAGE_COL = 'Image' # Column with absolute image paths
TARGET_COL = 'Hypertensive'  # Column with the labels (e.g., 0 or 1)

# Define the positive class label (e.g., 1 if 'Hypertensive' is 1, 0 if 'Normal' is 0)
# This is important for metrics like F1, AUC, and recall (sensitivity).
# Assuming '1' is the positive class for 'Hypertensive'.
POSITIVE_CLASS_LABEL = 1
NEGATIVE_CLASS_LABEL = 0 # Assuming '0' is the negative class

train_df = pd.read_csv(TRAIN_CSV_PATH)
val_df = pd.read_csv(TEST_CSV_PATH)

print(f"Training data shape: {train_df.shape}")
print(f"Validation data shape: {val_df.shape}")

if train_df.empty or val_df.empty:
    print("Error: Training or validation DataFrame is empty. Check data and paths.")
    exit()

# Verify target column and its unique values
if TARGET_COL not in train_df.columns or TARGET_COL not in val_df.columns:
    print(f"Error: Target column '{TARGET_COL}' not found in CSVs.")
    exit()

print(f"Unique labels in training data target column '{TARGET_COL}': {train_df[TARGET_COL].unique()}")
print(f"Unique labels in validation data target column '{TARGET_COL}': {val_df[TARGET_COL].unique()}")

# --- Models to Explore ---
# List of checkpoint names for the models you want to explore
models_to_explore = [
    "vit_large_patch14_dinov2",
    # "vit_large_patch14_reg4_dinov2",
    # "vit_large_patch16_siglip_384",
    # "vit_large_patch16_384"
]

# Base directory for models
model_path_base = "./larger_models_with_origin_data"
os.makedirs(model_path_base, exist_ok=True)

# Dictionary to store results for each model
all_model_results = {}

for model_name in models_to_explore:
    print(f"\n{'='*70}")
    print(f"--- Starting training and evaluation for model: {model_name} ---")
    print(f"{'='*70}\n")

    model_path = os.path.join(model_path_base, f"model_{model_name}_{uuid.uuid4().hex}") # Unique path for this model
    print(f"Model will be saved to: {model_path}")

    predictor = MultiModalPredictor(
        label=TARGET_COL,
        path=model_path,
        problem_type='binary', # Explicitly set for binary classification
        # hyperparameters={"model.timm_image.checkpoint_name": model_name,"optim.peft": "lora"}
        hyperparameters={"model.timm_image.checkpoint_name": model_name}
    )

    print("\nStarting model training with AutoGluon...")
    predictor.fit(
        train_data=train_df,
        tuning_data=val_df, # AutoGluon uses this as validation data during training
        time_limit= 10800, # Example: 3 hours. Adjust as needed.
    )
    print("Model training complete.")

    # --- Evaluate on Validation Set (AutoGluon's built-in evaluation) ---
    print("\n--- AutoGluon's Built-in Evaluation on Validation Set ---")
    eval_metrics_autogluon = ["accuracy", "roc_auc", "f1", "precision", "recall"]
    try:
        scores_autogluon = predictor.evaluate(data=val_df, metrics=eval_metrics_autogluon)
        print("AutoGluon evaluation scores:")
        for metric, score in scores_autogluon.items():
            print(f"- {metric}: {score:.4f}")
    except Exception as e:
        print(f"Error during AutoGluon's predictor.evaluate(): {e}")
        scores_autogluon = {metric: float('nan') for metric in eval_metrics_autogluon} # Set to NaN if error

    # --- Get Predictions for the Entire Validation Set ---
    print("\n--- Generating Predictions for the Entire Validation Set ---")
    all_val_predictions = predictor.predict(val_df)
    all_val_probabilities = predictor.predict_proba(val_df)

    # Prepare results DataFrame
    results_df = val_df.copy()
    results_df['predicted_label'] = all_val_predictions

    if POSITIVE_CLASS_LABEL in all_val_probabilities.columns:
        results_df[f'proba_{POSITIVE_CLASS_LABEL}'] = all_val_probabilities[POSITIVE_CLASS_LABEL]
    else:
        print(f"Warning: Positive class label {POSITIVE_CLASS_LABEL} not found in probability columns: {all_val_probabilities.columns.tolist()}")
        if len(all_val_probabilities.columns) == 2:
            print(f"Attempting to assign probability columns by order. Column 0 as proba_{all_val_probabilities.columns[0]}, Column 1 as proba_{all_val_probabilities.columns[1]}")
            results_df[f'proba_{all_val_probabilities.columns[0]}'] = all_val_probabilities.iloc[:, 0]
            results_df[f'proba_{all_val_probabilities.columns[1]}'] = all_val_probabilities.iloc[:, 1]
            if POSITIVE_CLASS_LABEL not in all_val_probabilities.columns:
                 print(f"Could not confidently assign probability for positive class {POSITIVE_CLASS_LABEL}")

    if NEGATIVE_CLASS_LABEL in all_val_probabilities.columns:
          results_df[f'proba_{NEGATIVE_CLASS_LABEL}'] = all_val_probabilities[NEGATIVE_CLASS_LABEL]
    elif len(all_val_probabilities.columns) == 2 and POSITIVE_CLASS_LABEL in all_val_probabilities.columns:
        other_col = [col for col in all_val_probabilities.columns if col != POSITIVE_CLASS_LABEL][0]
        results_df[f'proba_{other_col}'] = all_val_probabilities[other_col]
        print(f"Assigned proba_{other_col} as probability for the other class.")

    # Save results to CSV
    output_predictions_csv = os.path.join(os.path.dirname(TEST_CSV_PATH), f"validation_results_with_predictions_{model_name}.csv")
    results_df.to_csv(output_predictions_csv, index=False)
    print(f"\nValidation results with predictions saved to: {output_predictions_csv}")
    print(results_df.head())

    # --- Manually Calculate Metrics ---
    print("\n--- Manual Metrics Calculation on Validation Set ---")
    all_targets_np = val_df[TARGET_COL].values
    all_preds_np = all_val_predictions.values

    if POSITIVE_CLASS_LABEL not in all_val_probabilities.columns:
        print(f"Error: Cannot calculate AUC. Probabilities for positive class '{POSITIVE_CLASS_LABEL}' not found in prediction outputs.")
        val_auc = float('nan')
    else:
        all_proba_positive_np = all_val_probabilities[POSITIVE_CLASS_LABEL].values
        try:
            val_auc = roc_auc_score(all_targets_np, all_proba_positive_np)
        except ValueError as e:
            print(f"Warning: Could not calculate AUC: {e}. This might happen if only one class is present in true labels.")
            val_auc = float('nan')

    val_acc = accuracy_score(all_targets_np, all_preds_np)
    val_kappa = cohen_kappa_score(all_targets_np, all_preds_np)
    val_f1 = f1_score(all_targets_np, all_preds_np, pos_label=POSITIVE_CLASS_LABEL, zero_division=0)
    val_specificity = recall_score(all_targets_np, all_preds_np, pos_label=NEGATIVE_CLASS_LABEL, zero_division=0)
    val_sensitivity = recall_score(all_targets_np, all_preds_np, pos_label=POSITIVE_CLASS_LABEL, zero_division=0)

    print(f"Total Samples: {len(all_targets_np)}")
    print(f"True Label Distribution:\n{pd.Series(all_targets_np).value_counts(normalize=True)}")
    print(f"Predicted Label Distribution:\n{pd.Series(all_preds_np).value_counts(normalize=True)}")
    print("---")
    print(f"Accuracy:         {val_acc:.4f}")
    if not pd.isna(val_auc):
        print(f"AUC:              {val_auc:.4f}")
    else:
        print("AUC:              N/A")
    print(f"Cohen's Kappa:    {val_kappa:.4f}")
    print(f"F1-Score (P):     {val_f1:.4f} (Positive Class: {POSITIVE_CLASS_LABEL})")
    print(f"Specificity (N):  {val_specificity:.4f} (Negative Class: {NEGATIVE_CLASS_LABEL})")
    print(f"Sensitivity (P):  {val_sensitivity:.4f} (Recall for Positive Class: {POSITIVE_CLASS_LABEL})")

    avg_kappa_f1_spec = (val_kappa + val_f1 + val_specificity) / 3
    print(f"\nAverage (Kappa, F1, Specificity): {avg_kappa_f1_spec:.4f}")

    # Store results for this model
    all_model_results[model_name] = {
        "AutoGluon Metrics": scores_autogluon,
        "Manual Metrics": {
            "Accuracy": val_acc,
            "AUC": val_auc,
            "Cohen's Kappa": val_kappa,
            "F1-Score (Positive)": val_f1,
            "Specificity (Negative)": val_specificity,
            "Sensitivity (Positive)": val_sensitivity,
            "Average (Kappa, F1, Specificity)": avg_kappa_f1_spec
        },
        "Model Path": model_path
    }

    # --- Save and Load Predictor (AutoGluon saves automatically during .fit) ---
    print(f"\nPredictor was saved during fit to: {model_path}")
    print("Loading the predictor from the saved path for verification...")
    try:
        loaded_predictor = MultiModalPredictor.load(path=model_path)
        print("Predictor loaded successfully. ✅")
    except Exception as e:
        print(f"Error loading predictor for {model_name}: {e}")

print(f"\n{'='*70}")
print("--- Exploration Summary ---")
print(f"{'='*70}\n")

for model_name, results in all_model_results.items():
    print(f"Model: **{model_name}**")
    print("  Manual Metrics:")
    for metric, value in results["Manual Metrics"].items():
        print(f"    - {metric}: {value:.4f}")
    print(f"  Model Save Path: {results['Model Path']}\n")

print("\nAutoGluon exploration process finished.")