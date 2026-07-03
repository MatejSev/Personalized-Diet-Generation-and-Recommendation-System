import os
import ast
import json
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

DATA_DIR = "data"
OUT_DIR = "baseline_output"
os.makedirs(OUT_DIR, exist_ok=True)

def safe_parse_list(val):
    """Converts string representation to a Python list."""
    if isinstance(val, list):
        return val
    try:
        result = ast.literal_eval(val)
        return result if isinstance(result, list) else []
    except Exception:
        return []

def parse_nutrition_fast(df):
    """Rapidly extracts nutritional values into separate columns."""
    parsed = df["nutrition"].apply(safe_parse_list)
    mask = parsed.apply(len) == 7
    dropped = (~mask).sum()
    if dropped > 0:
        print(f"  [!] parse_nutrition: dropped {dropped} records with invalid nutrition length")
    cols = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "sat_fat_pdv", "carbs_pdv"]
    nut_df = pd.DataFrame(parsed[mask].tolist(), columns=cols, index=parsed[mask].index)
    return pd.concat([df, nut_df], axis=1)

def get_popular_recommendations(n, history_rids, popular_rids):
    """Returns Top N most popular recipes that the user hasn't seen in history."""
    seen = set(history_rids)
    recs = []
    for rid in popular_rids:
        if rid not in seen:
            recs.append(rid)
        if len(recs) == n:
            break
    return recs

def greedy_diet_generator(recipes_df, target_kcal, tolerance=0.15):
    """Constructs a diet using greedy selection of popular recipes within the specified limit."""
    meal_fracs = {"breakfast": 0.25, "snack": 0.10, "lunch": 0.35, "dinner": 0.30}
    plan = {}
    used = set()

    sorted_df = recipes_df.sort_values("pop_score", ascending=False)

    for slot, frac in meal_fracs.items():
        slot_kcal = target_kcal * frac
        cands = sorted_df[~sorted_df["id"].isin(used)]
        cands = cands[(cands["calories"] >= slot_kcal * (1 - tolerance)) &
                      (cands["calories"] <= slot_kcal * (1 + tolerance))]

        if not cands.empty:
            best = cands.iloc[0]
            used.add(best["id"])
            plan[slot] = {
                "recipe_id": int(best["id"]),
                "name": str(best.get("name", "Unknown")),
                "calories": round(float(best["calories"]), 1),
                "protein_pdv": round(float(best["protein_pdv"]), 1),
                "fat_pdv": round(float(best["total_fat_pdv"]), 1),
                "pop_score": round(float(best["pop_score"]), 2)
            }
        else:
            plan[slot] = None

    return plan

def precision_at_k(rec_ids, relevant, k):
    """Calculates Precision metric for Top-K recommendations."""
    if k == 0:
        return 0.0
    return sum(1 for r in rec_ids[:k] if r in relevant) / k

def recall_at_k(rec_ids, relevant, k):
    """Calculates Recall metric for Top-K recommendations."""
    if not relevant:
        return 0.0
    return sum(1 for r in rec_ids[:k] if r in relevant) / len(relevant)

def ndcg_at_k(rec_ids, relevant, k):
    """Calculates NDCG metric for Top-K recommendations."""
    dcg = sum(1.0 / np.log2(i + 2) for i, r in enumerate(rec_ids[:k]) if r in relevant)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


print("1. DATA LOADING AND PREPARATION")

recipes = pd.read_csv(os.path.join(DATA_DIR, "RAW_recipes.csv"), low_memory=False)
inter = pd.read_csv(os.path.join(DATA_DIR, "RAW_interactions.csv"))

recipes = parse_nutrition_fast(recipes)
recipes["id"] = pd.to_numeric(recipes["id"], errors="coerce")
inter["recipe_id"] = pd.to_numeric(inter["recipe_id"], errors="coerce")
inter["user_id"] = pd.to_numeric(inter["user_id"], errors="coerce")
inter["rating"] = pd.to_numeric(inter["rating"], errors="coerce")

recipes = recipes.dropna(subset=["id", "calories", "protein_pdv", "total_fat_pdv", "carbs_pdv"])
inter = inter.dropna(subset=["user_id", "recipe_id", "rating"])
recipes["id"] = recipes["id"].astype(int)
inter["recipe_id"] = inter["recipe_id"].astype(int)
inter["user_id"] = inter["user_id"].astype(int)

recipes = recipes[(recipes["calories"].between(50, 3000)) & (recipes["minutes"] <= 600)]
inter = inter[inter["rating"].between(1, 5)]

inter["date"] = pd.to_datetime(inter["date"], errors="coerce")
inter = inter.dropna(subset=["date"]).sort_values("date")

print("Data densification (K-core pruning)...")
for _ in range(5):
    before = len(inter)
    uc = inter["user_id"].value_counts()
    inter = inter[inter["user_id"].isin(uc[uc >= 5].index)]
    rc = inter["recipe_id"].value_counts()
    inter = inter[inter["recipe_id"].isin(rc[rc >= 5].index)]
    inter = inter[inter["recipe_id"].isin(recipes["id"].values)]
    if before == len(inter):
        break

recipes = recipes[recipes["id"].isin(inter["recipe_id"].unique())].reset_index(drop=True)
inter = inter.reset_index(drop=True)


print("2. CHRONOLOGICAL TRAIN/TEST SPLIT")

train_rows, test_rows = [], []
for _, grp in inter.groupby("user_id"):
    grp = grp.sort_values("date")
    if len(grp) < 5:
        train_rows.append(grp)
        continue
    n_test = max(1, int(len(grp) * 0.2))
    train_rows.append(grp.iloc[:-n_test])
    test_rows.append(grp.iloc[-n_test:])

train_df = pd.concat(train_rows).reset_index(drop=True)
test_df = pd.concat(test_rows).reset_index(drop=True)


print("3. POPULARITY CALCULATION (TRAIN SET ONLY)")

avg_rating = train_df.groupby("recipe_id")["rating"].agg(["mean", "count"]).reset_index()
recipes = recipes.merge(avg_rating, left_on="id", right_on="recipe_id", how="left")
recipes["pop_score"] = recipes["mean"].fillna(0) * np.log1p(recipes["count"].fillna(0))
recipes = recipes.sort_values(by="pop_score", ascending=False)

popular_rids = recipes[recipes["pop_score"] > 0]["id"].tolist()


print("4. BASELINE MODEL EVALUATION")

qualified = train_df.groupby("user_id").size()[lambda x: x >= 5].index
eval_users = (
    test_df[(test_df["rating"] >= 4.0) & (test_df["user_id"].isin(qualified))]
    .groupby("user_id").size()
    .nlargest(200)
    .index.tolist()
)

metrics = defaultdict(list)
K_VALS = [5, 10, 20]

for uid in tqdm(eval_users, desc="Eval", ncols=70):
    relevant = set(test_df[(test_df["user_id"] == uid) & (test_df["rating"] >= 4.0)]["recipe_id"].values)
    if not relevant:
        continue

    train_history = train_df[train_df["user_id"] == uid]["recipe_id"].tolist()
    rec_ids = get_popular_recommendations(max(K_VALS), train_history, popular_rids)

    for k in K_VALS:
        metrics[f"prec@{k}"].append(precision_at_k(rec_ids, relevant, k))
        metrics[f"rec@{k}"].append(recall_at_k(rec_ids, relevant, k))
        metrics[f"ndcg@{k}"].append(ndcg_at_k(rec_ids, relevant, k))

print("Metrics (Prec, Rec, NDCG) - BASELINE:")
for met in ["prec", "rec", "ndcg"]:
    vals = [np.mean(metrics[f"{met}@{k}"]) for k in K_VALS]
    print(f"{met:8s} | @5: {vals[0]:.4f} | @10: {vals[1]:.4f} | @20: {vals[2]:.4f}")


print("5. DIET GENERATOR (GREEDY SEARCH)")

TARGET_KCAL = 2000
plan = greedy_diet_generator(recipes, target_kcal=TARGET_KCAL)

total_kcal = 0
total_p, total_f = 0, 0
print(f"Greedy plan for {TARGET_KCAL} kcal:")
for slot, data in plan.items():
    if data:
        print(f"{slot:10s} | {data['calories']:5.0f} kcal | {data['name'][:40]}")
        total_kcal += data["calories"]
        total_p += data["protein_pdv"]
        total_f += data["fat_pdv"]
    else:
        print(f"{slot:10s} | No suitable meal found")

print(f"Total calories: {total_kcal:.0f} kcal")
print(f"Proteins: {total_p:.0f} %DV | Fats: {total_f:.0f} %DV")

report_path = os.path.join(OUT_DIR, "baseline_summary.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"BASELINE EVALUATION\n===================\n")
    f.write(f"Precision@10: {np.mean(metrics['prec@10']):.4f}\n")
    f.write(f"Diet Calories: {total_kcal:.0f} kcal (Target {TARGET_KCAL})\n")

print(f"Output saved to {report_path}")