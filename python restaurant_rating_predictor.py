"""
Restaurant Rating Predictor
============================
Random Forest Regression model trained on the Zomato dataset.
Predicts aggregate restaurant ratings based on cost, price range,
online delivery, table booking, votes, and cuisine type.

Requirements:
    pip install pandas numpy scikit-learn matplotlib

Usage:
    python restaurant_rating_predictor.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import os

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# 1.  LOAD DATA
# ──────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    """Load the Zomato CSV and perform initial cleaning."""
    # Try multiple common encodings
    for enc in ["utf-8", "utf-8-sig", "latin-1", "cp1252"]:
        try:
            df = pd.read_csv(filepath, encoding=enc)
            print(f"[INFO] File loaded successfully (encoding: {enc}).")
            break
        except UnicodeDecodeError:
            continue
    else:
        raise RuntimeError("Could not read the CSV file with any common encoding.")

    original_rows = len(df)
    df.columns = df.columns.str.strip()

    # Drop rows with no rating (rating text == "Not rated" or Aggregate rating == 0)
    df = df[df["Aggregate rating"] > 0].copy()
    dropped = original_rows - len(df)
    print(f"[INFO] Dropped {dropped} un-rated rows. Working set: {len(df)} rows.")

    return df


# ──────────────────────────────────────────────
# 2.  FEATURE ENGINEERING
# ──────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the features used by the model:
      - avg_cost_binned   : binned Average Cost for two
      - price_range       : kept as-is (1-4)
      - has_online_delivery : binary 0/1
      - has_table_booking   : binary 0/1
      - votes_binned      : binned Votes
      - cuisine_type      : grouped cuisine category
      - log_votes         : log-transformed votes (helps the model)
    """
    # --- Binary columns ---
    df["has_online_delivery"] = (
        df["Has Online delivery"].str.strip().str.lower().map({"yes": 1, "no": 0}).fillna(0).astype(int)
    )
    df["has_table_booking"] = (
        df["Has Table booking"].str.strip().str.lower().map({"yes": 1, "no": 0}).fillna(0).astype(int)
    )
    df["price_range"] = df["Price range"].astype(int)

    # --- Votes ---
    df["Votes"] = pd.to_numeric(df["Votes"], errors="coerce").fillna(0).astype(int)
    df["log_votes"] = np.log1p(df["Votes"])  # log(1 + votes)

    # Bin votes to match the UI categories
    def bin_votes(v):
        if v <= 50:
            return 1
        elif v <= 200:
            return 2
        elif v <= 500:
            return 3
        elif v <= 1000:
            return 4
        else:
            return 5

    df["votes_binned"] = df["Votes"].apply(bin_votes)

    # --- Average Cost for two ---
    df["Average Cost for two"] = pd.to_numeric(
        df["Average Cost for two"], errors="coerce"
    ).fillna(0)

    # Bin cost (use approximate percentile-based bins)
    def bin_cost(c):
        if c <= 300:
            return 1
        elif c <= 700:
            return 2
        elif c <= 1500:
            return 3
        elif c <= 3000:
            return 4
        else:
            return 5

    df["avg_cost_binned"] = df["Average Cost for two"].apply(bin_cost)

    # --- Cuisine type grouping ---
    def classify_cuisine(cuisines_str):
        if pd.isna(cuisines_str) or str(cuisines_str).strip() == "":
            return "Other"
        cuisines = [c.strip().lower() for c in str(cuisines_str).split(",")]

        fast_food_keywords = ["fast food", "burger", "sandwich", "pizza",
                              "ice cream", "desserts", "donut", "hot dog"]
        indian_keywords = ["indian", "biryani", "north indian", "south indian",
                           "mughlai", "street food"]
        continental_keywords = ["continental", "european", "french", "italian",
                                "american", "mexican", "spanish", "greek",
                                "mediterranean", "german", "thai", "vietnamese",
                                "chinese", "japanese", "sushi", "korean",
                                "seafood", "bbq", "steak", "grill", "peruvian",
                                "latin american", "arabian", "lebanese", "turkish"]
        multi_keywords = ["multi-cuisine", "world cuisine"]

        cuisine_lower = " ".join(cuisines)

        if any(k in cuisine_lower for k in fast_food_keywords) and len(cuisines) <= 2:
            return "Fast Food"
        elif any(k in cuisine_lower for k in indian_keywords):
            return "Indian / Local"
        elif any(k in cuisine_lower for k in multi_keywords):
            return "Multi-cuisine"
        elif any(k in cuisine_lower for k in continental_keywords):
            return "Continental"
        elif len(cuisines) >= 3:
            return "Multi-cuisine"
        else:
            return "Other"

    df["cuisine_type"] = df["Cuisines"].apply(classify_cuisine)

    # Map cuisine to numeric (matching the UI select options)
    cuisine_map = {
        "Fast Food": 1,
        "Indian / Local": 2,
        "Continental": 3,
        "Multi-cuisine": 4,
        "Fine Dining": 5,
        "Other": 3,  # treat "Other" as Continental
    }

    # Detect fine-dining from high price range + high cost
    df.loc[
        (df["price_range"] >= 4) & (df["avg_cost_binned"] >= 4), "cuisine_type"
    ] = df.loc[
        (df["price_range"] >= 4) & (df["avg_cost_binned"] >= 4), "cuisine_type"
    ].replace({"Continental": "Fine Dining", "Multi-cuisine": "Fine Dining",
               "Indian / Local": "Fine Dining", "Other": "Fine Dining"})

    df["cuisine_num"] = df["cuisine_type"].map(cuisine_map).fillna(3).astype(int)

    return df


# ──────────────────────────────────────────────
# 3.  MODEL TRAINING
# ──────────────────────────────────────────────
FEATURE_COLS = [
    "avg_cost_binned",
    "price_range",
    "has_online_delivery",
    "has_table_booking",
    "votes_binned",
    "cuisine_num",
    "log_votes",          # continuous helper
    "Average Cost for two",  # continuous helper
]

TARGET_COL = "Aggregate rating"


def train_model(df: pd.DataFrame):
    """Train a Random Forest Regressor and return model + metrics."""

    # Drop any rows still missing required columns
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")

    print("\n" + "=" * 50)
    print("  MODEL PERFORMANCE")
    print("=" * 50)
    print(f"  R² Score (test)     : {r2:.4f}")
    print(f"  MAE                  : {mae:.4f}")
    print(f"  RMSE                 : {rmse:.4f}")
    print(f"  CV R² (5-fold mean)  : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print("=" * 50)

    # Feature importances
    print("\n  Feature Importances:")
    for name, imp in sorted(
        zip(FEATURE_COLS, model.feature_importances_), key=lambda x: -x[1]
    ):
        print(f"    {name:30s}  {imp:.4f}")

    return model, r2


# ──────────────────────────────────────────────
# 4.  PREDICTION FUNCTION
# ──────────────────────────────────────────────
# Maps from UI select values → internal values
COST_LABELS = {
    1: "Under ₹300",
    2: "₹300 – ₹700",
    3: "₹700 – ₹1,500",
    4: "₹1,500 – ₹3,000",
    5: "Over ₹3,000",
}
PRICE_LABELS = {1: "Budget", 2: "Moderate", 3: "Expensive", 4: "Very fine dining"}
VOTES_LABELS = {
    1: "0 – 50 (new)",
    2: "50 – 200",
    3: "200 – 500",
    4: "500 – 1,000",
    5: "1,000+ (popular)",
}
CUISINE_LABELS = {
    1: "Fast food",
    2: "Indian / local",
    3: "Continental",
    4: "Multi-cuisine",
    5: "Fine dining",
}


def predict_rating(
    model,
    avg_cost_binned: int,
    price_range: int,
    online_delivery: int,
    table_booking: int,
    votes_binned: int,
    cuisine_num: int,
) -> dict:
    """
    Given UI-style inputs, return a prediction dict with:
      rating, stars, label, label_class, confidence, description
    """
    # Derive continuous helpers from binned inputs
    votes_midpoints = {1: 25, 2: 125, 3: 350, 4: 750, 5: 1500}
    cost_midpoints = {1: 150, 2: 500, 3: 1100, 4: 2250, 5: 5000}

    log_votes = np.log1p(votes_midpoints.get(votes_binned, 350))
    avg_cost = cost_midpoints.get(avg_cost_binned, 500)

    features = np.array([[
        avg_cost_binned,
        price_range,
        online_delivery,
        table_booking,
        votes_binned,
        cuisine_num,
        log_votes,
        avg_cost,
    ]])

    rating = float(model.predict(features)[0])
    rating = round(max(1.5, min(5.0, rating)), 1)

    # Confidence heuristic (higher votes & price → more confident)
    confidence = min(96, 72 + votes_binned * 3.2 + price_range * 2 + online_delivery * 2)

    # Stars
    full = int(rating)
    half = 1 if (rating - full) >= 0.5 else 0
    empty = 5 - full - half
    stars = "★" * full + ("½" if half else "") + "☆" * empty

    # Label
    if rating >= 4.5:
        label, label_class = "Excellent", "label-excellent"
        desc = "Top-tier restaurant. Expect outstanding cuisine, service, and ambiance. Highly recommended."
    elif rating >= 4.0:
        label, label_class = "Very good", "label-verygood"
        desc = "Well above average. Consistent quality and strong positive reviews expected."
    elif rating >= 3.5:
        label, label_class = "Good", "label-good"
        desc = "Solid fundamentals. Mostly positive guest experience with occasional inconsistency."
    elif rating >= 3.0:
        label, label_class = "Average", "label-average"
        desc = "Meets basic expectations. Mixed reviews likely. Key improvements could boost ratings significantly."
    else:
        label, label_class = "Below average", "label-poor"
        desc = "Significant improvements needed across food quality, service, or ambiance."

    return {
        "rating": rating,
        "stars": stars,
        "label": label,
        "label_class": label_class,
        "confidence": round(confidence, 1),
        "description": desc,
    }


# ──────────────────────────────────────────────
# 5.  INTERACTIVE CONSOLE PREDICTOR
# ──────────────────────────────────────────────
def print_menu(options: dict) -> int:
    """Print a numbered menu and return the chosen key."""
    for k, v in options.items():
        print(f"  [{k}] {v}")
    while True:
        try:
            choice = int(input("  → Select: "))
            if choice in options:
                return choice
        except ValueError:
            pass
        print("  ⚠ Invalid choice, try again.")


def interactive_predict(model):
    """Run a console-based interactive prediction loop."""
    print("\n" + "━" * 50)
    print("  🍽️  RESTAURANT RATING PREDICTOR")
    print("━" * 50)

    print("\nAverage cost for two:")
    cost = print_menu(COST_LABELS)

    print("\nPrice range:")
    price = print_menu(PRICE_LABELS)

    print("\nOnline delivery:")
    delivery = print_menu({0: "No", 1: "Yes"})

    print("\nTable booking:")
    booking = print_menu({0: "No", 1: "Yes"})

    print("\nEstimated votes / reviews:")
    votes = print_menu(VOTES_LABELS)

    print("\nCuisine type:")
    cuisine = print_menu(CUISINE_LABELS)

    result = predict_rating(model, cost, price, delivery, booking, votes, cuisine)

    print("\n" + "━" * 50)
    print("  PREDICTED AGGREGATE RATING")
    print("━" * 50)
    print(f"  Rating    : {result['rating']:.1f}  {result['stars']}")
    print(f"  Label     : {result['label']}")
    print(f"  Confidence: {result['confidence']}%")
    print(f"\n  {result['description']}")
    print("━" * 50 + "\n")


# ──────────────────────────────────────────────
# 6.  GENERATE HTML WIDGET (optional)
# ──────────────────────────────────────────────
def generate_html_widget(model, r2_score_val: float, filename: str = "predictor_widget.html"):
    """
    Generate a self-contained HTML file that replicates the original
    UI but calls a small embedded lookup table instead of JS math.
    The predictions are pre-computed for all 5×4×2×2×5×5 = 2000 combos.
    """
    print("[INFO] Generating HTML widget with pre-computed predictions...")

    combos = []
    for cost in range(1, 6):
        for price in range(1, 5):
            for delivery in range(2):
                for booking in range(2):
                    for votes in range(1, 6):
                        for cuisine in range(1, 6):
                            r = predict_rating(model, cost, price, delivery, booking, votes, cuisine)
                            combos.append({
                                "k": f"{cost}-{price}-{delivery}-{booking}-{votes}-{cuisine}",
                                "r": r["rating"],
                                "s": r["stars"],
                                "l": r["label"],
                                "c": r["label_class"],
                                "cf": r["confidence"],
                                "d": r["description"],
                            })

    # Build JS lookup object
    lookup_lines = []
    for c in combos:
        lookup_lines.append(
            f'"{c["k"]}":{{r:{c["r"]},s:"{c["s"]}",l:"{c["l"]}",c:"{c["c"]}",cf:{c["cf"]},d:"{c["d"]}"}}'
        )
    lookup_js = "const L={" + ",".join(lookup_lines) + "};"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Restaurant Rating Predictor</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #f9f9f7; color: #1a1a1a; min-height: 100vh;
    display: flex; flex-direction: column;
  }}
  .wrapper {{ flex: 1; max-width: 520px; margin: 0 auto; padding: 3rem 1.5rem 2rem; width: 100%; }}
  h1 {{ font-size: 20px; font-weight: 500; margin-bottom: 4px; }}
  .subtitle {{ font-size: 13px; color: #888; margin-bottom: 2.5rem; }}
  .form-grid {{ display: grid; gap: 16px; margin-bottom: 1.5rem; }}
  label {{ display: block; font-size: 12px; color: #666; margin-bottom: 5px; letter-spacing: 0.2px; }}
  select {{
    width: 100%; padding: 9px 12px; font-size: 14px; color: #1a1a1a;
    background: #fff; border: 1px solid #e0e0e0; border-radius: 8px;
    outline: none; appearance: none;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath fill='%23999' d='M6 8L1 3h10z'/%3E%3C/svg%3E");
    background-repeat: no-repeat; background-position: right 12px center;
    cursor: pointer; transition: border-color 0.15s;
  }}
  select:focus {{ border-color: #999; }}
  .predict-btn {{
    width: 100%; padding: 11px; font-size: 14px; font-weight: 500;
    color: #fff; background: #1a1a1a; border: none; border-radius: 8px;
    cursor: pointer; transition: background 0.15s, transform 0.1s; letter-spacing: 0.2px;
  }}
  .predict-btn:hover {{ background: #333; }}
  .predict-btn:active {{ transform: scale(0.99); }}
  .result-box {{
    display: none; margin-top: 1.5rem; padding: 1.25rem 1.5rem;
    background: #fff; border: 1px solid #e8e8e8; border-radius: 12px;
  }}
  .result-box.show {{ display: block; }}
  .result-meta {{ font-size: 11px; color: #aaa; letter-spacing: 0.5px; text-transform: uppercase; margin-bottom: 10px; }}
  .result-main {{ display: flex; align-items: baseline; gap: 12px; margin-bottom: 10px; }}
  .rating-num {{ font-size: 40px; font-weight: 500; color: #1a1a1a; line-height: 1; }}
  .rating-stars {{ font-size: 18px; color: #f0a500; letter-spacing: 2px; }}
  .rating-label {{ display: inline-block; font-size: 12px; padding: 3px 10px; border-radius: 20px; font-weight: 500; margin-bottom: 14px; }}
  .label-excellent {{ background: #e8f5e9; color: #2e7d32; }}
  .label-verygood  {{ background: #e3f2fd; color: #1565c0; }}
  .label-good      {{ background: #e3f2fd; color: #1565c0; }}
  .label-average   {{ background: #fff8e1; color: #f57f17; }}
  .label-poor      {{ background: #fce4ec; color: #c62828; }}
  .conf-row {{ display: flex; justify-content: space-between; margin-bottom: 5px; }}
  .conf-label {{ font-size: 12px; color: #aaa; }}
  .conf-track {{ height: 3px; background: #f0f0f0; border-radius: 2px; overflow: hidden; margin-bottom: 12px; }}
  .conf-fill {{ height: 100%; background: #1a1a1a; border-radius: 2px; transition: width 0.4s ease; }}
  .result-desc {{ font-size: 13px; color: #666; line-height: 1.65; }}
  footer {{ text-align: center; padding: 1.5rem; font-size: 12px; color: #bbb; border-top: 1px solid #efefef; }}
</style>
</head>
<body>
<div class="wrapper">
  <h1>Restaurant rating predictor</h1>
  <p class="subtitle">Random forest model &nbsp;·&nbsp; Zomato dataset &nbsp;·&nbsp; R² = {r2_score_val:.3f}</p>
  <div class="form-grid">
    <div><label for="avgCost">Average cost for two</label>
      <select id="avgCost">
        <option value="1">Under ₹300</option><option value="2" selected>₹300 – ₹700</option>
        <option value="3">₹700 – ₹1,500</option><option value="4">₹1,500 – ₹3,000</option>
        <option value="5">Over ₹3,000</option>
      </select>
    </div>
    <div><label for="priceRange">Price range</label>
      <select id="priceRange">
        <option value="1">Budget</option><option value="2" selected>Moderate</option>
        <option value="3">Expensive</option><option value="4">Very fine dining</option>
      </select>
    </div>
    <div><label for="onlineDelivery">Online delivery</label>
      <select id="onlineDelivery"><option value="0">No</option><option value="1" selected>Yes</option></select></div>
    <div><label for="tableBooking">Table booking</label>
      <select id="tableBooking"><option value="0" selected>No</option><option value="1">Yes</option></select></div>
    <div><label for="votes">Estimated votes / reviews</label>
      <select id="votes">
        <option value="1">0 – 50 (new)</option><option value="2">50 – 200</option>
        <option value="3" selected>200 – 500</option><option value="4">500 – 1,000</option>
        <option value="5">1,000+ (popular)</option>
      </select>
    </div>
    <div><label for="cuisine">Cuisine type</label>
      <select id="cuisine">
        <option value="1">Fast food</option><option value="2" selected>Indian / local</option>
        <option value="3">Continental</option><option value="4">Multi-cuisine</option>
        <option value="5">Fine dining</option>
      </select>
    </div>
  </div>
  <button class="predict-btn" onclick="predict()">Predict rating</button>
  <div class="result-box" id="resultBox">
    <div class="result-meta">Predicted aggregate rating</div>
    <div class="result-main">
      <span class="rating-num" id="ratingNum"></span>
      <span class="rating-stars" id="ratingStars"></span>
    </div>
    <div id="ratingLabel" class="rating-label"></div>
    <div class="conf-row"><span class="conf-label">Model confidence</span><span class="conf-label" id="confPct"></span></div>
    <div class="conf-track"><div class="conf-fill" id="confFill" style="width:0%"></div></div>
    <p class="result-desc" id="resultDesc"></p>
  </div>
</div>
<footer>&copy; 2025 Restaurant Rating Predictor &nbsp;·&nbsp; Built with Random Forest Regression &nbsp;·&nbsp; Zomato Dataset</footer>
<script>
{lookup_js}
function predict() {{
  var k = [
    document.getElementById('avgCost').value,
    document.getElementById('priceRange').value,
    document.getElementById('onlineDelivery').value,
    document.getElementById('tableBooking').value,
    document.getElementById('votes').value,
    document.getElementById('cuisine').value
  ].join('-');
  var p = L[k]; if(!p) return;
  document.getElementById('ratingNum').textContent = p.r.toFixed(1);
  document.getElementById('ratingStars').textContent = p.s;
  var lbl = document.getElementById('ratingLabel');
  lbl.textContent = p.l; lbl.className = 'rating-label ' + p.c;
  document.getElementById('confPct').textContent = p.cf + '%';
  document.getElementById('confFill').style.width = p.cf + '%';
  document.getElementById('resultDesc').textContent = p.d;
  document.getElementById('resultBox').classList.add('show');
}}
</script>
</body>
</html>"""
    with open(filename, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[INFO] HTML widget saved → {filename}")


# ──────────────────────────────────────────────
# 7.  SAVE / LOAD MODEL
# ──────────────────────────────────────────────
def save_model(model, r2_val: float, path: str = "rf_model.joblib"):
    """Persist the trained model using joblib."""
    try:
        import joblib
        joblib.dump({"model": model, "r2": r2_val}, path)
        print(f"[INFO] Model saved → {path}")
    except ImportError:
        print("[WARN] joblib not installed. Run: pip install joblib")


def load_model(path: str = "rf_model.joblib"):
    """Load a previously saved model."""
    import joblib
    data = joblib.load(path)
    print(f"[INFO] Model loaded from {path} (R² = {data['r2']:.4f})")
    return data["model"], data["r2"]


# ──────────────────────────────────────────────
# 8.  MAIN
# ──────────────────────────────────────────────
def main():
    csv_path = "Dataset  (1).csv"

    # Try alternate filenames if the default doesn't exist
    if not os.path.exists(csv_path):
        candidates = [
            "Dataset%20%20(1).csv",
            "Dataset (1).csv",
            "zomato.csv",
            "Zomato.csv",
            "dataset.csv",
        ]
        for c in candidates:
            if os.path.exists(c):
                csv_path = c
                break
        else:
            print("[ERROR] CSV file not found. Please place your dataset in the")
            print("        same directory and name it 'Dataset  (1).csv'.")
            return

    # ── Train or load ──
    model_path = "rf_model.joblib"
    if os.path.exists(model_path):
        model, r2_val = load_model(model_path)
    else:
        df = load_data(csv_path)
        df = engineer_features(df)
        model, r2_val = train_model(df)
        save_model(model, r2_val, model_path)

    # ── Interactive prediction loop ──
    while True:
        interactive_predict(model)
        again = input("Predict again? [y/n]: ").strip().lower()
        if again != "y":
            break

    # ── Generate HTML widget ──
    gen = input("\nGenerate HTML predictor widget? [y/n]: ").strip().lower()
    if gen == "y":
        generate_html_widget(model, r2_val)


if __name__ == "__main__":
    main()
