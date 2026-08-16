"""
experiment_summary.py

Regenerate experiment markdown summaries in results/ from the existing CSV files
and chart files, without retraining.

Usage:
    poetry run python experiment_summary.py
"""

from pathlib import Path
import pandas as pd

from experiment_utils import BASE_CONFIG


RESULTS_DIR = Path("results")


def prettify_name(folder_name: str) -> str:
    mapping = {
        "2.1lr": "Learning Rate Experiment",
        "2.2loss": "Loss Function Experiment",
        "2.3dropout": "Dropout Experiment",
        "2.4batch_size": "Batch Size Experiment",
        "2.5patience": "Patience Experiment",
        "3seed": "Seed Stability Experiment",
        "4model_compare": "Model Compare Experiment",
    }
    return mapping.get(folder_name, folder_name.replace("_", " ").title())


def format_value(value):
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return str(value)


def pretty_label(folder_name: str, value):
    text = format_value(value)
    if folder_name == "2.1lr":
        try:
            num = float(text)
            return f"{num:.0e}".replace("e-0", "e-").replace("e+0", "e+")
        except ValueError:
            return text
    return text


def df_to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    align = []
    for column in headers:
        if pd.api.types.is_numeric_dtype(df[column]):
            align.append("---:")
        else:
            align.append("---")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]

    for _, row in df.iterrows():
        values = [format_value(row[col]) for col in headers]
        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def metric_exists(df: pd.DataFrame, name: str) -> bool:
    return name in df.columns


def validation_auc_tie_candidates(df: pd.DataFrame):
    if "Best Validation AUC" not in df.columns:
        return None
    auc = df["Best Validation AUC"].astype(float)
    rounded_auc = auc.round(4)
    max_rounded_auc = rounded_auc.max()
    return df.loc[rounded_auc == max_rounded_auc]


def preferred_tie_label(folder_name: str):
    config_key_by_folder = {
        "2.1lr": "lr",
        "2.2loss": "use_weighted_bce",
        "2.3dropout": "dropout",
        "2.4batch_size": "batch_size",
        "2.5patience": "patience",
        "3seed": "seed",
        "4model_compare": "variant",
    }
    config_key = config_key_by_folder.get(folder_name)
    if config_key is None or config_key not in BASE_CONFIG:
        return None

    value = BASE_CONFIG[config_key]
    if folder_name == "2.1lr":
        try:
            return pretty_label(folder_name, value)
        except Exception:
            return str(value)
    if folder_name == "2.2loss":
        return "Weighted BCE" if bool(value) else "BCE"
    return str(value)


def best_row(df: pd.DataFrame, metric: str, folder_name: str | None = None):
    if metric not in df.columns:
        return None
    if metric == "Best Validation AUC":
        candidates = validation_auc_tie_candidates(df)

        if len(candidates) > 1 and "Best Validation F1" in df.columns:
            val_f1 = candidates["Best Validation F1"].astype(float)
            rounded_val_f1 = val_f1.round(4)
            max_rounded_val_f1 = rounded_val_f1.max()
            candidates = candidates.loc[rounded_val_f1 == max_rounded_val_f1]

            if len(candidates) > 1:
                preferred_label = preferred_tie_label(folder_name or "")
                if preferred_label is not None:
                    label_col = first_label_column(candidates)
                    preferred_candidates = candidates.loc[
                        candidates[label_col].astype(str) == str(preferred_label)
                    ]
                    if len(preferred_candidates) > 0:
                        candidates = preferred_candidates

            if len(candidates) > 1:
                candidate_auc = candidates[metric].astype(float)
                candidates = candidates.loc[candidate_auc == candidate_auc.max()]

        return candidates.iloc[0]

    idx = df[metric].astype(float).idxmax()
    return df.loc[idx]


def raw_best_row(df: pd.DataFrame, metric: str):
    if metric not in df.columns:
        return None
    idx = df[metric].astype(float).idxmax()
    return df.loc[idx]


def first_non_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def first_label_column(df: pd.DataFrame) -> str:
    return df.columns[0]


def make_conclusion_lines(folder_name: str, df: pd.DataFrame, chart_files: list[str]) -> list[str]:
    label_col = first_label_column(df)
    lines = []
    validation_only_folders = {"2.1lr", "2.2loss", "2.3dropout", "2.4batch_size", "2.5patience", "4model_compare"}
    validation_only = folder_name in validation_only_folders
    val_auc_candidates = validation_auc_tie_candidates(df) if metric_exists(df, "Best Validation AUC") else None
    val_auc_tie = val_auc_candidates is not None and len(val_auc_candidates) > 1
    full_validation_tie = False
    if val_auc_tie and metric_exists(df, "Best Validation F1"):
        full_validation_tie = (
            df["Best Validation AUC"].astype(float).round(4).nunique() == 1
            and df["Best Validation F1"].astype(float).round(4).nunique() == 1
        )

    metric_names = [
        "Best Validation AUC",
        "Best Validation F1",
        "Test AUC",
        "Test F1",
    ]
    raw_best_rows = {
        metric: raw_best_row(df, metric)
        for metric in metric_names
        if metric_exists(df, metric)
    }
    best_rows = {
        metric: best_row(df, metric, folder_name)
        for metric in metric_names
        if metric_exists(df, metric)
    }

    for _, row in df.iterrows():
        label = pretty_label(folder_name, row[label_col])
        pieces = [f"- `{label}`:"]
        if metric_exists(df, "Best Validation AUC"):
            pieces.append(f"Best Val AUC = {format_value(row['Best Validation AUC'])}")
        if metric_exists(df, "Best Validation F1"):
            pieces.append(f"Best Val F1 = {format_value(row['Best Validation F1'])}")
        if not validation_only and metric_exists(df, "Test AUC"):
            pieces.append(f"Test AUC = {format_value(row['Test AUC'])}")
        if not validation_only and metric_exists(df, "Test F1"):
            pieces.append(f"Test F1 = {format_value(row['Test F1'])}")

        markers = []
        if not full_validation_tie:
            for metric, best in raw_best_rows.items():
                if validation_only and metric in {"Test AUC", "Test F1"}:
                    continue
                if best is not None and row[label_col] == best[label_col]:
                    short = {
                        "Best Validation AUC": "best val_auc",
                        "Best Validation F1": "best val_f1",
                        "Test AUC": "best test_auc",
                        "Test F1": "best test_f1",
                    }[metric]
                    markers.append(f"**({short})**")

        selected_val_auc_row = best_rows.get("Best Validation AUC")
        raw_val_auc_row = raw_best_rows.get("Best Validation AUC")
        if (
            not full_validation_tie
            and not (val_auc_tie and "Best Validation F1" in df.columns and df["Best Validation F1"].astype(float).round(4).nunique() == 1)
            and
            selected_val_auc_row is not None
            and raw_val_auc_row is not None
            and row[label_col] == selected_val_auc_row[label_col]
            and row[label_col] != raw_val_auc_row[label_col]
        ):
            markers.append("**(selected by tie-break)**")

        line = ", ".join(pieces)
        if markers:
            line += " " + " ".join(markers)
        lines.append(line)

    lines.extend(["", "Analysis:", ""])

    if metric_exists(df, "Best Validation AUC"):
        raw_row = raw_best_rows["Best Validation AUC"]
        selected_row = best_rows["Best Validation AUC"]
        if full_validation_tie:
            lines.append(
                f"- Validation AUC and validation F1 are fully tied at 4 decimal places across all settings, "
                f"so the default setting `{preferred_tie_label(folder_name)}` is retained."
            )
        elif val_auc_tie:
            candidate_labels = ", ".join(
                f"`{format_value(item)}`" for item in val_auc_candidates[label_col].tolist()
            )
            rounded_auc = round(float(selected_row["Best Validation AUC"]), 4)
            lines.append(
                f"- Raw highest validation AUC: `{format_value(raw_row[label_col])}` "
                f"({format_value(raw_row['Best Validation AUC'])})."
            )
            val_f1_candidates = None
            val_f1_tie = False
            if "Best Validation F1" in df.columns:
                val_f1_values = val_auc_candidates["Best Validation F1"].astype(float).round(4)
                max_val_f1 = val_f1_values.max()
                val_f1_candidates = val_auc_candidates.loc[val_f1_values == max_val_f1]
                val_f1_tie = len(val_f1_candidates) > 1

            if val_f1_tie and preferred_tie_label(folder_name) is not None:
                lines.append(
                    f"- Validation AUC is effectively tied at 4 decimal places ({rounded_auc:.4f}) "
                    f"between {candidate_labels}, and validation F1 is also tied at 4 decimal places; "
                    f"the default setting `{preferred_tie_label(folder_name)}` is therefore retained."
                )
            else:
                lines.append(
                    f"- Validation AUC is effectively tied at 4 decimal places ({rounded_auc:.4f}) "
                    f"between {candidate_labels}; validation F1 is therefore used as the tie-breaker."
                )
        else:
            lines.append(
                f"- Highest validation AUC: `{format_value(raw_row[label_col])}` "
                f"({format_value(raw_row['Best Validation AUC'])})."
            )
    if metric_exists(df, "Best Validation F1"):
        if not full_validation_tie:
            row = best_rows["Best Validation F1"]
            lines.append(
                f"- Highest validation F1: `{format_value(row[label_col])}` "
                f"({format_value(row['Best Validation F1'])})."
            )
    if not validation_only and metric_exists(df, "Test AUC"):
        row = best_rows["Test AUC"]
        lines.append(
            f"- Highest test AUC: `{format_value(row[label_col])}` "
            f"({format_value(row['Test AUC'])})."
        )
    if not validation_only and metric_exists(df, "Test F1"):
        row = best_rows["Test F1"]
        lines.append(
            f"- Highest test F1: `{format_value(row[label_col])}` "
            f"({format_value(row['Test F1'])})."
        )

    if any("val_auc_curve" in name for name in chart_files):
        lines.append("- The validation AUC curve can be used to compare convergence speed and stability across settings.")
    if any("train_loss_curve" in name for name in chart_files):
        lines.append("- The training loss curve shows how quickly each setting fits the training data.")
    if any("val_loss_curve" in name for name in chart_files):
        lines.append("- The validation loss curve helps inspect overfitting or underfitting behaviour.")
    if not validation_only and any("test_auc_bar" in name for name in chart_files):
        lines.append("- The test AUC bar chart summarizes final ranking performance on unseen data.")
    if not validation_only and any("test_f1_bar" in name for name in chart_files):
        lines.append("- The test F1 bar chart summarizes threshold-based classification balance.")

    lines.append("")

    if folder_name == "4model_compare":
        selected = first_non_none(
            best_rows.get("Best Validation AUC"),
        )
        if selected is not None:
            if full_validation_tie:
                lines.append(
                    f"Selected `{format_value(selected[label_col])}` as the recommended model "
                    f"because both validation AUC and validation F1 are tied at 4 decimal places, "
                    f"so the default setting is retained."
                )
            elif val_auc_tie:
                lines.append(
                    f"Selected `{format_value(selected[label_col])}` as the recommended model "
                    f"because validation AUC is tied at 4 decimal places, so validation F1 is used as the tie-breaker."
                )
            else:
                lines.append(
                    f"Selected `{format_value(selected[label_col])}` as the recommended model "
                    f"(primary selection metric: validation AUC)."
                )
    elif folder_name == "3seed":
        if metric_exists(df, "Test AUC") and len(df) > 1:
            test_auc_std = float(df["Test AUC"].astype(float).std(ddof=0))
            lines.append(
                f"The seed-to-seed test AUC variation is small (std = {test_auc_std:.6f}), "
                "suggesting stable training under the fixed configuration."
            )
    else:
        selected = first_non_none(best_rows.get("Best Validation AUC"))
        if selected is not None:
            val_f1_tie = False
            if val_auc_tie and "Best Validation F1" in df.columns:
                val_f1_values = val_auc_candidates["Best Validation F1"].astype(float).round(4)
                max_val_f1 = val_f1_values.max()
                val_f1_tie = len(val_auc_candidates.loc[val_f1_values == max_val_f1]) > 1

            if full_validation_tie and preferred_tie_label(folder_name) is not None:
                lines.append(
                    f"Selected `{format_value(selected[label_col])}` as the recommended setting "
                    f"because both validation AUC and validation F1 are tied at 4 decimal places, "
                    f"so the default setting is retained."
                )
            elif val_auc_tie:
                lines.append(
                    f"Selected `{format_value(selected[label_col])}` as the recommended setting "
                    f"because validation AUC is tied at 4 decimal places, so validation F1 is used as the tie-breaker."
                )
            else:
                lines.append(
                    f"Selected `{format_value(selected[label_col])}` as the recommended setting."
                )

    return lines


def build_summary(folder: Path, csv_path: Path):
    df = pd.read_csv(csv_path)
    label_col = first_label_column(df)
    df = df.copy()
    df[label_col] = df[label_col].map(lambda x: pretty_label(folder.name, x))
    chart_files = sorted(path.name for path in folder.glob("*.png"))
    source_files = sorted(path.name for path in folder.glob("*.csv"))

    lines = [
        f"# {prettify_name(folder.name)}",
        "",
        "Source files:",
        "",
    ]
    for name in source_files:
        lines.append(f"- `{name}`")

    lines.extend(["", "Charts:", ""])
    for name in chart_files:
        lines.append(f"- `{name}`")

    lines.extend([
        "",
        "### Result Table",
        "",
        df_to_markdown(df),
        "",
        "### Conclusion",
        "",
    ])
    lines.extend(make_conclusion_lines(folder.name, df, chart_files))
    lines.append("")

    md_name = csv_path.stem + ".md"
    md_path = folder / md_name
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  MD: {md_path}")


def main():
    print("Regenerating experiment markdown summaries...")
    for folder in sorted(path for path in RESULTS_DIR.iterdir() if path.is_dir()):
        summary_csvs = [
            path for path in sorted(folder.glob("*_results.csv"))
            if path.name != "README.csv"
        ]
        for csv_path in summary_csvs:
            build_summary(folder, csv_path)
    print("All markdown summaries refreshed.")


if __name__ == "__main__":
    main()
