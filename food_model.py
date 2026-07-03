import os
import ast
import json
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
import implicit
import pulp

warnings.filterwarnings("ignore")

DATA_DIR = "data"
OUT_DIR = "model_output"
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
    """Extracts nutritional values into separate columns."""
    parsed = df["nutrition"].apply(safe_parse_list)
    mask = parsed.apply(len) == 7
    cols = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "sat_fat_pdv", "carbs_pdv"]
    nut_df = pd.DataFrame(parsed[mask].tolist(), columns=cols, index=parsed[mask].index)
    return pd.concat([df, nut_df], axis=1)

def cf_score_user(user_id, candidate_item_idxs, user2idx, U_cf, V_cf):
    """Returns an array of CF scores for a given user using matrix multiplication."""
    if user_id not in user2idx:
        return np.zeros(len(candidate_item_idxs), dtype=np.float32)
    uidx = user2idx[user_id]
    u_vec = U_cf[uidx]
    return (V_cf[candidate_item_idxs] @ u_vec).astype(np.float32)

def cb_score_profile(liked_recipe_rids, candidate_row_idxs, rid2row, tfidf_matrix):
    """Returns CB scores using TF-IDF vectors and cosine similarity."""
    seed_rows = [rid2row[r] for r in liked_recipe_rids if r in rid2row]
    if not seed_rows:
        return np.zeros(len(candidate_row_idxs), dtype=np.float32)
    
    profile = tfidf_matrix[seed_rows].mean(axis=0)
    profile = np.asarray(profile).flatten()
    profile_norm = np.linalg.norm(profile)
    if profile_norm > 1e-9:
        profile /= profile_norm
        
    cand_mat = tfidf_matrix[candidate_row_idxs]
    scores = cand_mat.dot(profile)
    return scores.astype(np.float32)

def normalise_scores(s):
    """Performs min-max normalization."""
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 1e-9 else np.zeros_like(s)

def hybrid_recommend(user_id=None, history_rids=None, n=20, w_cf=0.10, w_cb=0.25, w_pop=0.65, exclude_rids=None,
                     user2idx=None, item2idx=None, rid2row=None, all_rids=None,
                     U_cf=None, V_cf=None, tfidf_matrix=None, recipes_df=None):
    """Combines BPR score, TF-IDF score, and Time-Decay popularity."""
    exclude_rids = set(exclude_rids or [])
    is_cold = (user_id is None) or (user_id not in user2idx)

    seen_rids = set(history_rids) if history_rids else set()
    liked_rids = history_rids[-15:] if history_rids else []

    excl = exclude_rids | seen_rids

    cand_rids = np.array([r for r in all_rids if r not in excl and r in item2idx and r in rid2row])
    if len(cand_rids) == 0:
        return []

    cand_item_idxs = np.array([item2idx[r] for r in cand_rids], dtype=np.int32)
    cand_row_idxs = np.array([rid2row[r] for r in cand_rids], dtype=np.int32)

    if is_cold and not liked_rids:
        pop_scores = recipes_df.iloc[cand_row_idxs]["pop_score"].values
        combined = normalise_scores(pop_scores)
    else:
        if is_cold:
            w_cf, w_cb, w_pop = 0.0, 0.30, 0.70
            
        cf_raw = cf_score_user(user_id, cand_item_idxs, user2idx, U_cf, V_cf) if w_cf > 0 else np.zeros(len(cand_item_idxs))
        cb_raw = cb_score_profile(liked_rids, cand_row_idxs, rid2row, tfidf_matrix) if w_cb > 0 else np.zeros(len(cand_row_idxs))
        pop_raw = recipes_df.iloc[cand_row_idxs]["pop_score"].values

        combined = (w_cf * normalise_scores(cf_raw) + 
                    w_cb * normalise_scores(cb_raw) + 
                    w_pop * normalise_scores(pop_raw))

    top_idxs = np.argpartition(combined, -min(n, len(combined)))[-min(n, len(combined)):]
    top_idxs = top_idxs[np.argsort(combined[top_idxs])[::-1]]

    return [(int(cand_rids[i]), float(combined[i])) for i in top_idxs]

def get_meal_candidates(meal_slot, user_id, history_rids, profile, globals_dict, n_candidates=100, already_used=None):
    """Filters candidates for a given meal type with strict tag logic."""
    excl = set(already_used or [])
    recs = hybrid_recommend(
        user_id=user_id, history_rids=history_rids, n=3000,
        exclude_rids=excl, **globals_dict
    )
    if not recs:
        return pd.DataFrame()

    rid_score = dict(recs)
    cands = globals_dict["recipes_df"][globals_dict["recipes_df"]["id"].isin(rid_score.keys())].copy()
    cands["hybrid_score"] = cands["id"].map(rid_score)

    diet_req = profile.get("required_tags", set())
    slot_req = MEAL_TAGS.get(meal_slot, set())

    if diet_req:
        cands = cands[cands["tags_parsed"].apply(lambda t: diet_req.issubset(set(t)))]

    if slot_req:
        cands = cands[cands["tags_parsed"].apply(lambda t: bool(set(t) & slot_req))]

    slot_kcal = profile["kcal"] * MEAL_FRACS[meal_slot]
    cands = cands[(cands["calories"] >= slot_kcal * 0.30) & (cands["calories"] <= slot_kcal * 1.70)]

    return cands.nlargest(n_candidates, "hybrid_score")

def ilp_select_meal_soft(cands, profile, slot):
    """Selects a meal using relative percentage penalization of macronutrients."""
    if cands.empty:
        return None

    target_kcal = profile["kcal"] * MEAL_FRACS[slot]
    target_p = profile.get("target_p", 100) * MEAL_FRACS[slot]
    target_c = profile.get("target_c", 100) * MEAL_FRACS[slot]
    target_f = profile.get("target_f", 100) * MEAL_FRACS[slot]

    target_p_safe = target_p if target_p > 0 else 1.0
    target_c_safe = target_c if target_c > 0 else 1.0
    target_f_safe = target_f if target_f > 0 else 1.0

    scores = cands["hybrid_score"].values
    kcals = cands["calories"].values
    prots = cands["protein_pdv"].values
    carbs = cands["carbs_pdv"].values
    fats = cands["total_fat_pdv"].values
    n = len(cands)

    prob = pulp.LpProblem("meal_soft", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(n)]

    dev_p = pulp.LpVariable("dev_p", lowBound=0)
    dev_c = pulp.LpVariable("dev_c", lowBound=0)
    dev_f = pulp.LpVariable("dev_f", lowBound=0)

    score_max = scores.max() if scores.max() > 0 else 1.0
    norm_scores = scores / score_max

    prob += pulp.lpSum(norm_scores[i] * x[i] for i in range(n)) - 15.0 * (dev_p / target_p_safe + dev_c / target_c_safe + dev_f / target_f_safe)

    prob += pulp.lpSum(x) == 1
    prob += pulp.lpSum(kcals[i] * x[i] for i in range(n)) >= target_kcal * 0.85
    prob += pulp.lpSum(kcals[i] * x[i] for i in range(n)) <= target_kcal * 1.15

    prob += pulp.lpSum(prots[i] * x[i] for i in range(n)) - target_p <= dev_p
    prob += target_p - pulp.lpSum(prots[i] * x[i] for i in range(n)) <= dev_p

    prob += pulp.lpSum(carbs[i] * x[i] for i in range(n)) - target_c <= dev_c
    prob += target_c - pulp.lpSum(carbs[i] * x[i] for i in range(n)) <= dev_c

    prob += pulp.lpSum(fats[i] * x[i] for i in range(n)) - target_f <= dev_f
    prob += target_f - pulp.lpSum(fats[i] * x[i] for i in range(n)) <= dev_f

    prob.solve(pulp.PULP_CBC_CMD(msg=0, options=["-loglevel", "0"], timeLimit=3))

    if pulp.LpStatus[prob.status] == "Optimal":
        chosen_idx = next((i for i, xi in enumerate(x) if pulp.value(xi) > 0.5), None)
        if chosen_idx is not None:
            return cands.iloc[chosen_idx]

    pool = cands.copy()
    pool["kcal_diff"] = (pool["calories"] - target_kcal).abs()
    pool["sort_key"] = pool["hybrid_score"] - 0.5 * pool["kcal_diff"]
    return pool.nlargest(1, "sort_key").iloc[0]

def generate_daily_diet(user_id, history_rids, diet_type, cuisine, already_used, globals_dict):
    """Generates a daily plan using Soft ILP."""
    profile = dict(DIET_PROFILES.get(diet_type, DIET_PROFILES["standard"]))
    if cuisine:
        profile["required_tags"] = profile.get("required_tags", set()) | {cuisine}

    used = set(already_used or [])
    day_plan = {}

    for slot in ["breakfast", "snack", "lunch", "dinner"]:
        cands = get_meal_candidates(slot, user_id, history_rids, profile, globals_dict, n_candidates=500, already_used=used)
        chosen = ilp_select_meal_soft(cands, profile, slot)

        if chosen is not None:
            used.add(int(chosen["id"]))
            day_plan[slot] = {
                "recipe_id":   int(chosen["id"]),
                "name":        str(chosen.get("name", "Unknown")),
                "calories":    round(float(chosen["calories"]), 1),
                "protein_pdv": round(float(chosen["protein_pdv"]), 1),
                "carbs_pdv":   round(float(chosen["carbs_pdv"]), 1),
                "fat_pdv":     round(float(chosen["total_fat_pdv"]), 1),
                "minutes":     int(chosen.get("minutes", 0)),
                "hybrid_score": round(float(chosen["hybrid_score"]), 4),
            }
        else:
            day_plan[slot] = None

    return day_plan, used

def generate_weekly_diet(user_id, history_rids, globals_dict, diet_type="standard", cuisine=None, days=7):
    """Wraps daily plans into a complete weekly plan."""
    full_plan = {}
    used_rids = set()
    for day in range(1, days + 1):
        day_plan, used_rids = generate_daily_diet(user_id, history_rids, diet_type, cuisine, used_rids, globals_dict)
        full_plan[day] = day_plan
    return full_plan

def diet_summary(plan):
    """Calculates the average daily nutritional summary."""
    totals = defaultdict(float)
    n_days = len(plan)
    for day_meals in plan.values():
        for m in day_meals.values():
            if m:
                totals["calories"]    += m["calories"]
                totals["protein_pdv"] += m["protein_pdv"]
                totals["carbs_pdv"]   += m["carbs_pdv"]
                totals["fat_pdv"]     += m["fat_pdv"]
    return {k: round(v / n_days, 1) for k, v in totals.items()}

def precision_at_k(rec_ids, relevant, k):
    """Calculates Precision@k."""
    return sum(1 for r in rec_ids[:k] if r in relevant) / k

def recall_at_k(rec_ids, relevant, k):
    """Calculates Recall@k."""
    if not relevant: return 0.0
    return sum(1 for r in rec_ids[:k] if r in relevant) / len(relevant)

def ndcg_at_k(rec_ids, relevant, k):
    """Calculates NDCG@k."""
    dcg   = sum(1.0 / np.log2(i + 2) for i, r in enumerate(rec_ids[:k]) if r in relevant)
    ideal = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0

print("1. DATA LOADING AND PREPROCESSING")

recipes = pd.read_csv(os.path.join(DATA_DIR, "RAW_recipes.csv"), low_memory=False)
inter   = pd.read_csv(os.path.join(DATA_DIR, "RAW_interactions.csv"))

recipes = parse_nutrition_fast(recipes)
recipes["tags_parsed"] = recipes["tags"].apply(safe_parse_list)
recipes["ingr_parsed"] = recipes["ingredients"].apply(safe_parse_list)

recipes["id"]          = pd.to_numeric(recipes["id"],          errors="coerce")
inter["recipe_id"]     = pd.to_numeric(inter["recipe_id"],     errors="coerce")
inter["user_id"]       = pd.to_numeric(inter["user_id"],       errors="coerce")
inter["rating"]        = pd.to_numeric(inter["rating"],        errors="coerce")

recipes = recipes.dropna(subset=["id", "calories", "protein_pdv", "total_fat_pdv", "carbs_pdv"])
inter   = inter.dropna(subset=["user_id", "recipe_id", "rating"])
recipes["id"]      = recipes["id"].astype(int)
inter["recipe_id"] = inter["recipe_id"].astype(int)
inter["user_id"]   = inter["user_id"].astype(int)

recipes = recipes[(recipes["calories"].between(50, 3000)) & (recipes["minutes"] <= 600)]
inter   = inter[inter["rating"].between(1, 5)]

inter["date"] = pd.to_datetime(inter["date"], errors="coerce")
inter = inter.dropna(subset=["date"]).sort_values("date")

print("Data densification...")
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
inter   = inter.reset_index(drop=True)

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
test_df  = pd.concat(test_rows).reset_index(drop=True)

max_date = train_df["date"].max()
train_df["days_old"] = (max_date - train_df["date"]).dt.days
train_df["decay_weight"] = np.exp(-train_df["days_old"] / 1500)

pop_df = train_df.groupby("recipe_id")["decay_weight"].sum().reset_index()
recipes = recipes.merge(pop_df, left_on="id", right_on="recipe_id", how="left")
recipes["pop_score"] = np.log1p(recipes["decay_weight"].fillna(0))

all_users = np.sort(inter["user_id"].unique())
all_rids  = np.sort(inter["recipe_id"].unique())
user2idx  = {u: i for i, u in enumerate(all_users)}
item2idx  = {r: i for i, r in enumerate(all_rids)}
idx2item  = {i: r for r, i in item2idx.items()}
rid2row   = {rid: i for i, rid in enumerate(recipes["id"].values)}

print("3. TF-IDF AND BPR TRAINING")

texts = [" ".join(r["tags_parsed"] + r["ingr_parsed"]) for _, r in recipes.iterrows()]
vectorizer = TfidfVectorizer(max_features=10000)
tfidf_matrix = vectorizer.fit_transform(texts)

r_cf = train_df["user_id"].map(user2idx).values
c_cf = train_df["recipe_id"].map(item2idx).values
cv = np.ones(len(train_df), dtype=np.float32) 
C_ui = csr_matrix((cv, (r_cf, c_cf)), shape=(len(all_users), len(all_rids)))

bpr = implicit.bpr.BayesianPersonalizedRanking(factors=128, iterations=100, learning_rate=0.05, random_state=42)
bpr.fit(C_ui, show_progress=False)
U_cf = bpr.user_factors
V_cf = bpr.item_factors

print("4. DIET CONFIGURATION")

MEAL_FRACS = {"breakfast": 0.25, "snack": 0.10, "lunch": 0.35, "dinner": 0.30}
MEAL_TAGS = {
    "breakfast": {"breakfast", "brunch", "morning"},
    "snack":     {"snacks", "snack", "appetizers", "desserts"},
    "lunch":     {"lunch", "main-dish", "salads", "sandwiches"},
    "dinner":    {"dinner", "main-dish", "meat", "poultry", "fish-seafood"},
}

DIET_PROFILES = {
    "standard":     {"kcal": 2000, "target_p": 100, "target_c": 100, "target_f": 100},
    "low_carb":     {"kcal": 1800, "target_p": 150, "target_c": 20,  "target_f": 130},
    "high_protein": {"kcal": 2200, "target_p": 200, "target_c": 80,  "target_f": 90},
    "vegetarian":   {"kcal": 1900, "target_p": 100, "target_c": 120, "target_f": 100, "required_tags": {"vegetarian"}},
}

GLOBALS = {
    "user2idx": user2idx, "item2idx": item2idx, "rid2row": rid2row, "all_rids": all_rids,
    "U_cf": U_cf, "V_cf": V_cf, "tfidf_matrix": tfidf_matrix, "recipes_df": recipes
}

print("5. MODEL EVALUATION (FINAL TEST)")

qualified    = train_df.groupby("user_id").size()[lambda x: x >= 5].index
eval_users   = (
    test_df[(test_df["rating"] >= 4.0) & (test_df["user_id"].isin(qualified))]
    .groupby("user_id").size()
    .nlargest(200)
    .index.tolist()
)

metrics = defaultdict(list)
K_VALS  = [5, 10, 20]

for uid in tqdm(eval_users, desc="Eval", ncols=70):
    relevant = set(test_df[(test_df["user_id"] == uid) & (test_df["rating"] >= 4.0)]["recipe_id"].values)
    if not relevant: continue

    history_rids = train_df[train_df["user_id"] == uid]["recipe_id"].tolist()
    recs    = hybrid_recommend(
        user_id=uid, history_rids=history_rids, n=max(K_VALS), 
        **GLOBALS
    )
    rec_ids = [r for r, _ in recs]

    for k in K_VALS:
        metrics[f"prec@{k}"].append(precision_at_k(rec_ids, relevant, k))
        metrics[f"rec@{k}"].append(recall_at_k(rec_ids, relevant, k))
        metrics[f"ndcg@{k}"].append(ndcg_at_k(rec_ids, relevant, k))

for met in ["prec", "rec", "ndcg"]:
    vals = [np.mean(metrics[f"{met}@{k}"]) for k in K_VALS]
    print(f"{met:8s} | @5: {vals[0]:.4f} | @10: {vals[1]:.4f} | @20: {vals[2]:.4f}")

print("6. DIET PLAN GENERATION")

sample_uid     = inter.groupby("user_id").size().nlargest(20).index[5]
history_sample = train_df[train_df["user_id"] == sample_uid]["recipe_id"].tolist()
print(f"ID: {sample_uid}")

all_plans = {}
for dtype in ["standard", "low_carb", "high_protein", "vegetarian"]:
    print(f"Diet: {dtype}...", end=" ", flush=True)
    plan = generate_weekly_diet(sample_uid, history_sample, GLOBALS, diet_type=dtype, days=7)
    all_plans[dtype] = plan
    s = diet_summary(plan)
    print(f"Done. {s['calories']:.0f} kcal, P:{s['protein_pdv']:.0f}% C:{s['carbs_pdv']:.0f}% F:{s['fat_pdv']:.0f}%")

    with open(os.path.join(OUT_DIR, f"diet_plan_{dtype}.json"), "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

print("Testing Cold-Start and Asian cuisine...", end=" ", flush=True)
asian_plan = generate_weekly_diet(None, [], GLOBALS, diet_type="standard", cuisine="asian", days=1)
sa = diet_summary(asian_plan)
print(f"Done. {sa['calories']:.0f} kcal")

print(f"Saved to: {OUT_DIR}/")