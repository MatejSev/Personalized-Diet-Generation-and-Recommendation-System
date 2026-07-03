import os
import warnings
import ast
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import math

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

DATA_DIR   = "data"
OUTPUT_DIR = "analysis_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 130, "figure.facecolor": "white"})

def load_csv(filename, **kwargs):
    """Loads a CSV file and returns a DataFrame."""
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"File '{path}' not found.")
    df = pd.read_csv(path, **kwargs)
    print(f"Loaded {filename}: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def safe_parse_list(val):
    """Converts string representation to a Python list."""
    if isinstance(val, list):
        return val
    try:
        result = ast.literal_eval(val)
        return result if isinstance(result, list) else []
    except Exception:
        return []

def parse_nutrition(val):
    """Splits the nutrition column into 7 separate nutrients."""
    lst = safe_parse_list(val)
    cols = ["calories", "total_fat_pdv", "sugar_pdv",
            "sodium_pdv", "protein_pdv", "sat_fat_pdv", "carbs_pdv"]
    if len(lst) == 7:
        return pd.Series(lst, index=cols)
    return pd.Series([np.nan] * 7, index=cols)

def count_tags(tag_list, recipes_df):
    """Counts occurrences of specified tags in the dataset."""
    counts = {}
    for tag in tag_list:
        counts[tag] = recipes_df["tags_set"].apply(lambda t: tag in t).sum()
    return pd.DataFrame(list(counts.items()), columns=["Tag", "Count"]).sort_values("Count", ascending=False)

print("\nStarting data analysis...")

recipes = load_csv("RAW_recipes.csv")
interactions = load_csv("RAW_interactions.csv")

recipes["ingredients_list"] = recipes["ingredients"].apply(safe_parse_list)
recipes["steps_list"]       = recipes["steps"].apply(safe_parse_list)
recipes["tags_list"]        = recipes["tags"].apply(safe_parse_list)

nutrition_df = recipes["nutrition"].apply(parse_nutrition)
recipes = pd.concat([recipes, nutrition_df], axis=1)

start_len = len(recipes)
recipes = recipes[recipes["calories"].between(50, 3000)]
recipes = recipes[recipes["minutes"] <= 600]
print(f"Removed {start_len - len(recipes)} recipes with invalid calories or time.")

interactions = interactions[interactions["rating"].between(1, 5)]
interactions["date"] = pd.to_datetime(interactions["date"], errors="coerce")

avg_rating = (interactions.groupby("recipe_id")["rating"]
              .agg(["mean", "count"])
              .rename(columns={"mean": "avg_rating", "count": "n_reviews"}))
recipes = recipes.merge(avg_rating, left_on="id", right_index=True, how="left")

recipes["n_ingredients"] = recipes["ingredients_list"].apply(len)
recipes["n_steps"]       = recipes["steps_list"].apply(len)

fig = plt.figure(figsize=(18, 12))
fig.suptitle("Food.com - Dataset Overview", fontsize=16)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
interactions["rating"].value_counts().sort_index().plot(kind="bar", ax=ax1)
ax1.set_title("Rating Distribution")

ax2 = fig.add_subplot(gs[0, 1])
recipes["calories"].plot(kind="hist", bins=60, ax=ax2)
ax2.set_title("Calories per Recipe")

ax3 = fig.add_subplot(gs[0, 2])
recipes["n_ingredients"].clip(upper=30).plot(kind="hist", bins=30, ax=ax3)
ax3.set_title("Number of Ingredients")

ax4 = fig.add_subplot(gs[1, 0])
recipes["minutes"].clip(upper=120).plot(kind="hist", bins=50, ax=ax4)
ax4.set_title("Preparation Time (max 120 min)")

ax5 = fig.add_subplot(gs[1, 1])
recipes["n_steps"].clip(upper=30).plot(kind="hist", bins=30, ax=ax5)
ax5.set_title("Number of Steps per Recipe")

ax6 = fig.add_subplot(gs[1, 2])
recipes["avg_rating"].dropna().plot(kind="hist", bins=30, ax=ax6)
ax6.set_title("Average Recipe Rating")

ax7 = fig.add_subplot(gs[2, :])
monthly = interactions.set_index("date").resample("ME").size()
monthly.plot(ax=ax7)
ax7.set_title("Number of Reviews over Time")

fig.savefig(os.path.join(OUTPUT_DIR, "01_dashboard.png"), bbox_inches="tight")
plt.close(fig)

recipes["tags_set"] = recipes["tags_list"].apply(set)

diet_tags = ["vegan", "vegetarian", "gluten-free", "low-carb", "keto", "dairy-free"]
cuisine_tags = ["italian", "mexican", "asian", "indian", "french", "american"]

df_diets = count_tags(diet_tags, recipes)
df_cuisines = count_tags(cuisine_tags, recipes)

fig_tags, axes_tags = plt.subplots(1, 2, figsize=(16, 5))
sns.barplot(data=df_diets, x="Count", y="Tag", ax=axes_tags[0], color="steelblue")
axes_tags[0].set_title("Representation of Special Diets")
sns.barplot(data=df_cuisines, x="Count", y="Tag", ax=axes_tags[1], color="seagreen")
axes_tags[1].set_title("Representation of World Cuisines")

fig_tags.savefig(os.path.join(OUTPUT_DIR, "02_tags_analysis.png"), bbox_inches="tight")
plt.close(fig_tags)

recipes["fat_kcal"] = (recipes["total_fat_pdv"] / 100) * 585
recipes["protein_kcal"] = (recipes["protein_pdv"] / 100) * 200
recipes["carbs_kcal"] = (recipes["carbs_pdv"] / 100) * 1200

macro_means = recipes[["fat_kcal", "protein_kcal", "carbs_kcal"]].mean()

fig_macro, ax_macro = plt.subplots(figsize=(8, 8))
ax_macro.pie(macro_means, labels=["Fats", "Proteins", "Carbohydrates"], autopct='%1.1f%%', startangle=90, colors=["#ff9999","#66b3ff","#99ff99"])
ax_macro.set_title("Actual Caloric Share of Macronutrients in an Average Recipe")
fig_macro.savefig(os.path.join(OUTPUT_DIR, "03_macro_profile.png"), bbox_inches="tight")
plt.close(fig_macro)

recipes["protein_ratio"] = recipes["protein_pdv"] / (recipes["calories"] + 1)
recipes["carbs_ratio"] = recipes["carbs_pdv"] / (recipes["calories"] + 1)
recipes["fat_ratio"] = recipes["total_fat_pdv"] / (recipes["calories"] + 1)

cluster_features = ["protein_ratio", "carbs_ratio", "fat_ratio", "n_ingredients", "minutes"]
cluster_df = recipes[cluster_features].dropna()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_df)

km_final = KMeans(n_clusters=5, random_state=42, n_init=10)
labels = km_final.fit_predict(X_scaled)
cluster_df["cluster"] = labels

centers = pd.DataFrame(scaler.inverse_transform(km_final.cluster_centers_), columns=cluster_features)
centers.index.name = "cluster"
print("\nCluster centers (original ratio scale):")
print(centers.round(4).to_string())

recipes["cluster"] = np.nan
recipes.loc[cluster_df.index, "cluster"] = labels

categories = ['Proteins', 'Carbohydrates', 'Fats']
N = len(categories)
angles = [n / float(N) * 2 * math.pi for n in range(N)]
angles += angles[:1]

fig6, ax6 = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
ax6.set_theta_offset(math.pi / 2)
ax6.set_theta_direction(-1)
ax6.set_xticks(angles[:-1])
ax6.set_xticklabels(categories, size=11, fontweight="bold")

pal = sns.color_palette("Set2", 5)
for c in range(5):
    subset = recipes[recipes["cluster"] == c]
    if not subset.empty:
        vals = [subset["protein_ratio"].mean() * 100, subset["carbs_ratio"].mean() * 100, subset["fat_ratio"].mean() * 100]
        vals += vals[:1]
        ax6.plot(angles, vals, linewidth=2, linestyle='solid', label=f"Cluster {c}", color=pal[c])
        ax6.fill(angles, vals, alpha=0.1, color=pal[c])

plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
plt.title("Radar Profile of K-Means Clusters", size=14, fontweight="bold", y=1.1)
fig6.tight_layout()
fig6.savefig(os.path.join(OUTPUT_DIR, "04_cluster_radar.png"), bbox_inches="tight")
plt.close(fig6)

fig7, ax7 = plt.subplots(figsize=(10, 5))
plot_data = recipes[recipes["cluster"].notna()]
sns.boxplot(data=plot_data, x="cluster", y="minutes", ax=ax7, palette="Set2", showfliers=False)
ax7.set_title("Cooking Time per Cluster (Excluding Outliers)", fontsize=13, fontweight="bold")
ax7.set_ylabel("Time (minutes)")
ax7.set_xlabel("Cluster ID")
fig7.tight_layout()
fig7.savefig(os.path.join(OUTPUT_DIR, "05_cluster_cooking_time.png"), bbox_inches="tight")
plt.close(fig7)

filtered_inter = interactions.copy()
iteration = 1

print("\nPerforming iterative k-core filtering...")
while True:
    start_len = len(filtered_inter)
    user_counts = filtered_inter["user_id"].value_counts()
    filtered_inter = filtered_inter[filtered_inter["user_id"].isin(user_counts[user_counts >= 5].index)]
    recipe_counts = filtered_inter["recipe_id"].value_counts()
    filtered_inter = filtered_inter[filtered_inter["recipe_id"].isin(recipe_counts[recipe_counts >= 5].index)]
    end_len = len(filtered_inter)
    print(f"Iteration {iteration}: {start_len} -> {end_len} interactions")
    if start_len == end_len:
        break
    iteration += 1

num_users_final = filtered_inter["user_id"].nunique()
num_recipes_final = filtered_inter["recipe_id"].nunique()
num_inter_final = len(filtered_inter)
sparsity = 1 - (num_inter_final / (num_users_final * num_recipes_final)) if num_users_final > 0 else 1

summary = f"""
======================================================================
  DATA ANALYSIS RESULTS
======================================================================
BASIC DATA:
- Number of recipes:              {len(recipes):,}
- Number of interactions:         {len(interactions):,}
- Average rating:                 {interactions['rating'].mean():.2f}
- Average calories per recipe:    {recipes['calories'].mean():.1f} kcal
- Median prep time:               {recipes['minutes'].median():.0f} min

CULTURE AND DIET REPRESENTATION:
- Most popular diet:              {df_diets.iloc[0]['Tag']} ({df_diets.iloc[0]['Count']:,} recipes)
- Most popular cuisine:           {df_cuisines.iloc[0]['Tag']} ({df_cuisines.iloc[0]['Count']:,} recipes)

MODEL MATRIX SIMULATION (K-Core pruning >= 5):
- Interactions after pruning:     {num_inter_final:,}
- Active users:                   {num_users_final:,}
- Rated recipes:                  {num_recipes_final:,}
- Estimated matrix sparsity:      {sparsity * 100:.4f} %
======================================================================
"""

print(summary)
summary_path = os.path.join(OUTPUT_DIR, "analysis_summary.txt")
with open(summary_path, "w", encoding="utf-8") as f:
    f.write(summary)
print(f"Saved to: {summary_path}")