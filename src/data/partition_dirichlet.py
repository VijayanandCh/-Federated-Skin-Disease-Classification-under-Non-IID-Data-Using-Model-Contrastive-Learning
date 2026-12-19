

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

# --------------------------------------------------
# 1. CONSTANTS
# --------------------------------------------------

DEFAULT_BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")
)

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

REQUIRED_COLUMNS = ["image_id", "lesion_id", "dx", "label", "image_path"]


# --------------------------------------------------
# 2. LOADING
# --------------------------------------------------

def load_split_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run prepare_data.py first.")

    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    df["image_id"] = df["image_id"].astype(str)
    df["lesion_id"] = df["lesion_id"].astype(str)
    df["dx"] = df["dx"].astype(str).str.strip().str.lower()

    unknown = set(df["dx"]) - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"{path} has unknown diagnosis labels: {sorted(unknown)}")

    if df["image_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate image_id values.")

    return df


def normalise_image_paths(df, name):
    df = df.copy()
    backslashes = df["image_path"].str.contains("\\", regex=False).sum()
    if backslashes:
        print(f"  {name}: converted {backslashes} backslash paths to '/'")
    df["image_path"] = df["image_path"].str.replace("\\", "/", regex=False)
    return df


def build_lesion_table(df):
    labels_per_lesion = df.groupby("lesion_id")["dx"].nunique()
    if (labels_per_lesion > 1).any():
        raise ValueError("Some lesion_id values have more than one diagnosis label.")

    return (
        df.groupby("lesion_id")
        .agg(dx=("dx", "first"), n_images=("image_id", "size"))
        .reset_index()
    )


# --------------------------------------------------
# 3. VALIDATION SPLIT
# --------------------------------------------------

def split_validation(train_df, val_size, seed):
    if not 0.0 < val_size < 0.5:
        raise ValueError("val_size must be between 0 and 0.5")

    lesions = build_lesion_table(train_df)

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_size, random_state=seed
    )
    pool_idx, val_idx = next(
        splitter.split(lesions[["lesion_id"]], lesions["dx"])
    )

    pool_lesions = set(lesions.iloc[pool_idx]["lesion_id"])
    val_lesions = set(lesions.iloc[val_idx]["lesion_id"])

    pool_df = train_df[train_df["lesion_id"].isin(pool_lesions)].copy()
    val_df = train_df[train_df["lesion_id"].isin(val_lesions)].copy()

    if pool_lesions & val_lesions:
        raise RuntimeError("Lesion overlap between train_pool and validation.")
    if len(pool_df) + len(val_df) != len(train_df):
        raise RuntimeError("Images lost during the validation split.")

    return pool_df, val_df


# --------------------------------------------------
# 4. PARTITIONING
# --------------------------------------------------

def partition_iid(lesions, num_clients, rng):
    assignment = {}

    for _, group in lesions.groupby("dx"):
        ids = rng.permutation(group["lesion_id"].to_numpy())
        client_order = rng.permutation(num_clients)

        for chunk, client in zip(np.array_split(ids, num_clients), client_order):
            for lesion_id in chunk:
                assignment[str(lesion_id)] = int(client)

    return assignment


def partition_dirichlet(lesions, num_clients, alpha, rng, min_images, max_attempts,
                        min_classes=3):
    if alpha <= 0:
        raise ValueError("alpha must be > 0")
    if not 1 <= min_classes <= lesions["dx"].nunique():
        raise ValueError("min_classes must be between 1 and the number of classes")

    classes = sorted(lesions["dx"].unique())
    ids_by_class = {
        c: lesions.loc[lesions["dx"] == c, "lesion_id"].to_numpy() for c in classes
    }
    images_of = lesions.set_index("lesion_id")["n_images"]
    dx_of = lesions.set_index("lesion_id")["dx"]
    fair_share = len(lesions) / num_clients

    for attempt in range(1, max_attempts + 1):
        buckets = [[] for _ in range(num_clients)]

        for cls in rng.permutation(classes):
            ids = rng.permutation(ids_by_class[cls])

            proportions = rng.dirichlet(np.full(num_clients, alpha))
            if not np.all(np.isfinite(proportions)):
                proportions = np.full(num_clients, 1.0 / num_clients)

            # clients that already hold their share of lesions stop receiving more
            still_open = np.array(
                [len(b) < fair_share for b in buckets], dtype=float
            )
            proportions = proportions * still_open
            if proportions.sum() <= 0:
                proportions = np.ones(num_clients)
            proportions = proportions / proportions.sum()

            cut_points = (np.cumsum(proportions) * len(ids)).astype(int)[:-1]
            for client, chunk in enumerate(np.split(ids, cut_points)):
                buckets[client].extend(chunk.tolist())

        sizes = [int(images_of.loc[b].sum()) if b else 0 for b in buckets]
        n_classes = [int(dx_of.loc[b].nunique()) if b else 0 for b in buckets]
        if min(sizes) >= min_images and min(n_classes) >= min_classes:
            assignment = {
                str(lesion_id): client
                for client, bucket in enumerate(buckets)
                for lesion_id in bucket
            }
            return assignment, attempt

    raise RuntimeError(
        f"No partition with at least {min_images} images and {min_classes} classes "
        f"per client found in {max_attempts} attempts (alpha={alpha}, "
        f"clients={num_clients}). Lower --min-images or --min-classes, raise alpha, "
        "or use fewer clients."
    )


def make_client_frames(pool_df, assignment, num_clients):
    client_of_image = pool_df["lesion_id"].map(assignment)
    if client_of_image.isna().any():
        raise RuntimeError("Some lesions were not assigned to a client.")

    return [
        pool_df[client_of_image == k].reset_index(drop=True)
        for k in range(num_clients)
    ]


# --------------------------------------------------
# 5. VERIFICATION AND SUMMARY
# --------------------------------------------------

def verify_partition(clients, pool_df, val_df, test_df):
    seen_lesions = set()
    seen_images = set()

    for k, client_df in enumerate(clients):
        if len(client_df) == 0:
            raise RuntimeError(f"Client {k} is empty.")

        lesions = set(client_df["lesion_id"])
        images = set(client_df["image_id"])

        if lesions & seen_lesions:
            raise RuntimeError(f"Client {k} shares a lesion with another client.")
        if images & seen_images:
            raise RuntimeError(f"Client {k} shares an image with another client.")

        seen_lesions |= lesions
        seen_images |= images

    if seen_lesions != set(pool_df["lesion_id"]):
        raise RuntimeError("Clients do not cover the training pool exactly.")
    if sum(len(c) for c in clients) != len(pool_df):
        raise RuntimeError("Client image counts do not match the training pool.")
    if seen_lesions & set(val_df["lesion_id"]):
        raise RuntimeError("A client lesion also appears in validation.")
    if seen_lesions & set(test_df["lesion_id"]):
        raise RuntimeError("A client lesion also appears in the global test set.")
    if set(val_df["lesion_id"]) & set(test_df["lesion_id"]):
        raise RuntimeError("Validation and global test share a lesion.")


def class_count_matrix(clients):
    return np.array(
        [[int((c["dx"] == name).sum()) for name in CLASS_NAMES] for c in clients]
    )


def mean_tv_distance(counts):
    global_p = counts.sum(axis=0) / counts.sum()
    client_p = counts / counts.sum(axis=1, keepdims=True)
    return float(np.mean(0.5 * np.abs(client_p - global_p).sum(axis=1)))


def build_summary(clients, name, alpha, num_clients, seed, attempts, min_images,
                  min_classes):
    counts = class_count_matrix(clients)
    percent = 100.0 * counts / counts.sum(axis=1, keepdims=True)

    per_client = []
    for k, client_df in enumerate(clients):
        present = counts[k][counts[k] > 0]
        per_client.append({
            "client": k,
            "images": int(len(client_df)),
            "lesions": int(client_df["lesion_id"].nunique()),
            "class_counts": {n: int(v) for n, v in zip(CLASS_NAMES, counts[k])},
            "class_percent": {
                n: round(float(v), 2) for n, v in zip(CLASS_NAMES, percent[k])
            },
            "classes_missing": [
                n for n, v in zip(CLASS_NAMES, counts[k]) if v == 0
            ],
            "imbalance_ratio": round(float(present.max() / present.min()), 2),
        })

    return {
        "name": name,
        "mode": "iid" if alpha is None else "dirichlet",
        "alpha": alpha,
        "num_clients": num_clients,
        "seed": seed,
        "attempts_needed": attempts,
        "min_images_required": min_images,
        "min_classes_required": min_classes,
        "total_images": int(counts.sum()),
        "mean_tv_distance_from_global": round(mean_tv_distance(counts), 4),
        "clients": per_client,
    }


def plot_partition(clients, title, path):
    counts = class_count_matrix(clients)
    percent = 100.0 * counts / counts.sum(axis=1, keepdims=True)
    num_clients = len(clients)
    labels = [f"Client {k}" for k in range(num_clients)]

    fig, (ax_bar, ax_heat) = plt.subplots(1, 2, figsize=(14, 4.8))

    colors = plt.get_cmap("tab10")(np.arange(len(CLASS_NAMES)))
    bottom = np.zeros(num_clients)
    for j, name in enumerate(CLASS_NAMES):
        ax_bar.bar(labels, counts[:, j], bottom=bottom, label=name, color=colors[j])
        bottom += counts[:, j]
    ax_bar.set_ylim(0, bottom.max() * 1.08)
    ax_bar.set_ylabel("Number of images")
    ax_bar.set_title("Images per client by class")
    ax_bar.legend(title="class", fontsize=8, loc="upper right")

    image = ax_heat.imshow(percent, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax_heat.set_xticks(range(len(CLASS_NAMES)))
    ax_heat.set_xticklabels(CLASS_NAMES)
    ax_heat.set_yticks(range(num_clients))
    ax_heat.set_yticklabels(labels)
    for i in range(num_clients):
        for j in range(len(CLASS_NAMES)):
            ax_heat.text(
                j, i, f"{percent[i, j]:.0f}", ha="center", va="center",
                color="white" if percent[i, j] > 55 else "black", fontsize=9
            )
    ax_heat.set_title("Class share within each client (%)")
    fig.colorbar(image, ax=ax_heat, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------
# 6. COMMAND LINE
# --------------------------------------------------

def parse_alpha(text):
    if text.lower() == "iid":
        return None
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("alpha must be > 0 or 'iid'")
    return value


def partition_name(alpha, num_clients, seed):
    prefix = "iid" if alpha is None else f"alpha{alpha:g}"
    return f"{prefix}_k{num_clients}_seed{seed}"


def rng_for(alpha, seed):
    key = 0 if alpha is None else int(round(alpha * 1000))
    return np.random.default_rng([seed, key])


def save_validation_files(pool_df, val_df, processed_dir):
    val_path = os.path.join(processed_dir, "val.csv")

    if os.path.exists(val_path):
        existing = set(pd.read_csv(val_path)["image_id"].astype(str))
        if existing != set(val_df["image_id"]):
            raise RuntimeError(
                f"{val_path} already exists and differs from the new validation "
                "split. Use the same --seed and --val-size, or delete the file "
                "first if you really want a new one."
            )

    pool_df.to_csv(os.path.join(processed_dir, "train_pool.csv"), index=False)
    val_df.to_csv(val_path, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validation split and Dirichlet client partitions for HAM10000"
    )
    parser.add_argument("--alphas", nargs="+", type=parse_alpha,
                        default=[0.1, 0.5, 1.0, None], metavar="ALPHA",
                        help="Dirichlet alphas and/or 'iid' (default: 0.1 0.5 1.0 iid)")
    parser.add_argument("--num-clients", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.125,
                        help="fraction of training lesions used for validation")
    parser.add_argument("--min-images", type=int, default=200,
                        help="minimum images per client")
    parser.add_argument("--min-classes", type=int, default=3,
                        help="minimum number of different classes per client")
    parser.add_argument("--max-attempts", type=int, default=2000)
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR,
                        help="project root (default: two levels above this file)")
    args = parser.parse_args(argv)

    if args.num_clients < 2:
        parser.error("--num-clients must be at least 2")

    processed_dir = os.path.join(args.base_dir, "data", "processed")
    results_dir = os.path.join(args.base_dir, "results", "m2")
    os.makedirs(results_dir, exist_ok=True)

    print("\n========== LOADING SPLITS ==========")

    train_df = normalise_image_paths(
        load_split_csv(os.path.join(processed_dir, "train.csv")), "train.csv"
    )
    test_df = normalise_image_paths(
        load_split_csv(os.path.join(processed_dir, "global_test.csv")), "global_test.csv"
    )

    if set(train_df["lesion_id"]) & set(test_df["lesion_id"]):
        raise RuntimeError("train.csv and global_test.csv share lesions.")

    print(f"train: {len(train_df)} images, {train_df['lesion_id'].nunique()} lesions")
    print(f"global test: {len(test_df)} images, {test_df['lesion_id'].nunique()} lesions")

    print("\n========== VALIDATION SPLIT ==========")

    pool_df, val_df = split_validation(train_df, args.val_size, args.seed)
    save_validation_files(pool_df, val_df, processed_dir)

    print(f"train_pool: {len(pool_df)} images, {pool_df['lesion_id'].nunique()} lesions")
    print(f"validation: {len(val_df)} images, {val_df['lesion_id'].nunique()} lesions")
    print(
        pd.DataFrame({
            "train_pool": pool_df["dx"].value_counts(),
            "val": val_df["dx"].value_counts(),
            "global_test": test_df["dx"].value_counts(),
        })
        .reindex(CLASS_NAMES).fillna(0).astype(int).to_string()
    )

    lesions = build_lesion_table(pool_df)

    for alpha in args.alphas:
        name = partition_name(alpha, args.num_clients, args.seed)
        label = "IID control" if alpha is None else f"Dirichlet alpha={alpha:g}"

        print(f"\n========== {label}, {args.num_clients} clients ({name}) ==========")

        rng = rng_for(alpha, args.seed)
        if alpha is None:
            assignment, attempts = partition_iid(lesions, args.num_clients, rng), 1
        else:
            assignment, attempts = partition_dirichlet(
                lesions, args.num_clients, alpha, rng,
                args.min_images, args.max_attempts, args.min_classes
            )

        clients = make_client_frames(pool_df, assignment, args.num_clients)
        verify_partition(clients, pool_df, val_df, test_df)

        out_dir = os.path.join(processed_dir, "clients", name)
        os.makedirs(out_dir, exist_ok=True)
        for k, client_df in enumerate(clients):
            client_df.to_csv(os.path.join(out_dir, f"client_{k}.csv"), index=False)

        summary = build_summary(
            clients, name, alpha, args.num_clients, args.seed, attempts,
            args.min_images, args.min_classes
        )
        with open(os.path.join(out_dir, "partition_summary.json"), "w") as handle:
            json.dump(summary, handle, indent=2)

        counts = class_count_matrix(clients)
        print(
            pd.DataFrame(
                counts, columns=CLASS_NAMES,
                index=[f"client_{k}" for k in range(args.num_clients)]
            ).assign(total=counts.sum(axis=1)).to_string()
        )
        print(
            f"mean TV distance from global distribution: "
            f"{summary['mean_tv_distance_from_global']}  attempts: {attempts}"
        )
        print("Verification passed.")

        plot_partition(
            clients,
            f"{label}: {args.num_clients} clients (seed {args.seed})",
            os.path.join(results_dir, f"{name}_distribution.png"),
        )

    print("\nDone.")
    return 0


if __name__ == "__main__":
    sys.exit(main())