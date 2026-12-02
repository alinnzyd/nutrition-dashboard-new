"""
Dashboard Food Nutrition Score — Makanan Indonesia
Versi dengan Machine Learning Classification dan Model Evaluation.

Jalankan:
    pip install -r requirements.txt
    streamlit run app.py

Catatan metodologis:
Label Low/Moderate/High dibentuk dari rumus Health Score yang sudah ada.
Model supervised learning di aplikasi ini belajar memprediksi label hasil aturan
tersebut. Ini demonstrasi pipeline classification, bukan validasi standar gizi
klinis atau penemuan label nutrisi yang independen.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import altair as alt
import streamlit as st

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ─────────────────────────────────────────────
# 1. KONFIGURASI
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Food Nutrition Score — Makanan Indonesia",
    page_icon="🍛",
    layout="wide"
)

NUTRIENTS = ["calories", "proteins", "fat", "carbohydrate"]
ML_FEATURES = ["proteins", "fat", "calories"]
CATEGORY_ORDER = ["Low", "Moderate", "High"]
CATEGORY_COLORS = ["#d9534f", "#f0ad4e", "#5cb85c"]


# ─────────────────────────────────────────────
# 2. LOAD & CLEANING DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data(path: str = "nutrition.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    df = df.dropna(subset=NUTRIENTS + ["name"]).copy()

    for col in NUTRIENTS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=NUTRIENTS).copy()

    # Koreksi data yang telah ditandai dalam Data Quality Plan.
    df.loc[df["name"].str.strip().str.casefold() == "pilus", "carbohydrate"] = 64.7
    df["name"] = df["name"].astype(str).str.strip()

    # Nilai nutrisi negatif tidak masuk akal untuk fitur ini.
    for col in NUTRIENTS:
        df = df[df[col] >= 0]

    return df.reset_index(drop=True)


# ─────────────────────────────────────────────
# 3. SCORING YANG SUDAH ADA
# ─────────────────────────────────────────────
def protein_score(p, ref):
    return (p / ref).clip(upper=1) * 100


def limit_score(x, ref):
    return ((ref - x) / ref).clip(lower=0, upper=1) * 100


def categorize(score):
    return pd.cut(
        score,
        bins=[-0.01, 40, 70, 100],
        labels=CATEGORY_ORDER
    )


def compute_scores(df, p_ref, f_ref, c_ref, w_p, w_f, w_c):
    out = df.copy()
    out["protein_score"] = protein_score(out["proteins"], p_ref)
    out["fat_score"] = limit_score(out["fat"], f_ref)
    out["calorie_score"] = limit_score(out["calories"], c_ref)
    out["health_score"] = (
        w_p * out["protein_score"]
        + w_f * out["fat_score"]
        + w_c * out["calorie_score"]
    ).round(1)
    out["category"] = categorize(out["health_score"])
    return out


# ─────────────────────────────────────────────
# 4. MACHINE LEARNING PIPELINE
# ─────────────────────────────────────────────
@st.cache_resource
def train_ml_models(data, p_ref, f_ref, c_ref, w_p, w_f, w_c):
    """
    Classification: memprediksi kategori yang dibentuk oleh scoring rule.
    Split dilakukan sebelum fitting model agar test set tidak dipakai training.
    """
    scored = compute_scores(data, p_ref, f_ref, c_ref, w_p, w_f, w_c)
    model_data = scored.dropna(subset=ML_FEATURES + ["category"]).copy()

    X = model_data[ML_FEATURES]
    y = model_data["category"].astype(str)

    class_counts = y.value_counts()
    if len(class_counts) < 2 or class_counts.min() < 2:
        raise ValueError(
            "Setiap kategori harus memiliki minimal dua data agar "
            "train-test split stratified dapat dilakukan."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    candidates = {
        "Decision Tree": DecisionTreeClassifier(
            random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, random_state=42, class_weight="balanced"
        ),
        "K-Nearest Neighbors": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier())
        ]),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=2000, class_weight="balanced"
            ))
        ])
    }

    min_train_class = y_train.value_counts().min()
    n_splits = min(5, int(min_train_class))
    if n_splits < 2:
        raise ValueError("Data training per kategori belum cukup untuk K-Fold.")

    cv = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=42
    )

    rows = []
    fitted_models = {}
    for name, estimator in candidates.items():
        scores = cross_val_score(
            estimator, X_train, y_train,
            cv=cv, scoring="f1_macro"
        )
        estimator.fit(X_train, y_train)
        pred = estimator.predict(X_test)
        fitted_models[name] = estimator
        rows.append({
            "Model": name,
            "CV F1 Macro (rata-rata)": scores.mean(),
            "CV F1 Macro (std)": scores.std(),
            "Test Accuracy": accuracy_score(y_test, pred),
            "Test Precision (macro)": precision_score(
                y_test, pred, average="macro", zero_division=0
            ),
            "Test Recall (macro)": recall_score(
                y_test, pred, average="macro", zero_division=0
            ),
            "Test F1 (macro)": f1_score(
                y_test, pred, average="macro", zero_division=0
            )
        })

    comparison = pd.DataFrame(rows).sort_values(
        "Test F1 (macro)", ascending=False
    ).reset_index(drop=True)

    # Grid Search dilakukan pada data training saja.
    tuning_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            random_state=42, class_weight="balanced"
        ))
    ])
    parameter_grid = {
        "model__max_depth": [2, 3, 5, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4]
    }
    grid = GridSearchCV(
        tuning_pipeline,
        parameter_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1
    )
    grid.fit(X_train, y_train)

    tuned_pred = grid.best_estimator_.predict(X_test)
    tuned_metrics = {
        "Accuracy": accuracy_score(y_test, tuned_pred),
        "Precision (macro)": precision_score(
            y_test, tuned_pred, average="macro", zero_division=0
        ),
        "Recall (macro)": recall_score(
            y_test, tuned_pred, average="macro", zero_division=0
        ),
        "F1-score (macro)": f1_score(
            y_test, tuned_pred, average="macro", zero_division=0
        )
    }

    return {
        "comparison": comparison,
        "models": fitted_models,
        "best_model": grid.best_estimator_,
        "best_params": grid.best_params_,
        "best_cv_score": grid.best_score_,
        "tuned_metrics": tuned_metrics,
        "X_test": X_test,
        "y_test": y_test,
        "tuned_pred": tuned_pred,
        "n_splits": n_splits,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "class_counts": class_counts.to_dict()
    }


# ─────────────────────────────────────────────
# 5. SIDEBAR — PARAMETER SCORING
# ─────────────────────────────────────────────
st.sidebar.header("⚙️ Parameter Scoring")
st.sidebar.caption(
    "Nilai per 100 g. Gunakan referensi yang dijelaskan dalam laporan kelompok."
)
p_ref = st.sidebar.number_input(
    "Referensi protein (g)", 1.0, 100.0, 20.0, 0.5
)
f_ref = st.sidebar.number_input(
    "Batas lemak (g)", 1.0, 100.0, 17.5, 0.5
)
c_ref = st.sidebar.number_input(
    "Batas kalori (kkal)", 50.0, 1000.0, 400.0, 10.0
)

with st.sidebar.expander("Bobot (default 0.4 / 0.3 / 0.3)"):
    w_p = st.slider("Bobot protein", 0.0, 1.0, 0.4, 0.05)
    w_f = st.slider("Bobot lemak", 0.0, 1.0, 0.3, 0.05)
    w_c = st.slider("Bobot kalori", 0.0, 1.0, 0.3, 0.05)
    total_w = w_p + w_f + w_c
    if abs(total_w - 1) > 1e-6:
        st.warning(f"Total bobot = {total_w:.2f}, sebaiknya 1.00")

try:
    raw_df = load_data()
except FileNotFoundError:
    st.error(
        "File nutrition.csv tidak ditemukan. Letakkan nutrition.csv "
        "di folder yang sama dengan app.py."
    )
    st.stop()

df = compute_scores(raw_df, p_ref, f_ref, c_ref, w_p, w_f, w_c)

# Model dilatih ulang saat parameter scoring berubah.
try:
    ml = train_ml_models(
        raw_df, p_ref, f_ref, c_ref, w_p, w_f, w_c
    )
    ml_error = None
except Exception as exc:
    ml = None
    ml_error = str(exc)


# ─────────────────────────────────────────────
# 6. HEADER + KPI
# ─────────────────────────────────────────────
st.title("🍛 Food Nutrition Score — Makanan Indonesia")
st.caption(
    "Skor 0–100 dari protein, lemak, dan kalori per 100 g · "
    "Low 0–40 · Moderate 41–70 · High 71–100 · Sumber: TKPI via Kaggle"
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Jumlah makanan", f"{len(df):,}")
k2.metric("Rata-rata skor", f"{df['health_score'].mean():.1f}")
k3.metric("Kategori High", f"{(df['category'] == 'High').mean():.0%}")
k4.metric("Kategori Low", f"{(df['category'] == 'Low').mean():.0%}")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview", "🔍 Bandingkan", "🏆 Ranking",
    "🧮 Kalkulator", "📄 Data", "🤖 Machine Learning"
])

color_scale = alt.Scale(
    domain=CATEGORY_ORDER, range=CATEGORY_COLORS
)


# ─────────────────────────────────────────────
# TAB 1: OVERVIEW
# ─────────────────────────────────────────────
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Distribusi skor")
        hist = alt.Chart(df).mark_bar().encode(
            x=alt.X(
                "health_score:Q",
                bin=alt.Bin(step=5),
                title="Health Score"
            ),
            y=alt.Y("count():Q", title="Jumlah makanan"),
            color=alt.Color(
                "category:N", scale=color_scale, title="Kategori"
            )
        )
        st.altair_chart(hist, use_container_width=True)

    with c2:
        st.subheader("Jumlah per kategori")
        counts = (
            df["category"].value_counts()
            .reindex(CATEGORY_ORDER).fillna(0)
            .rename_axis("category").reset_index(name="jumlah")
        )
        bar = alt.Chart(counts).mark_bar().encode(
            x=alt.X("category:N", sort=CATEGORY_ORDER, title=None),
            y=alt.Y("jumlah:Q", title="Jumlah makanan"),
            color=alt.Color(
                "category:N", scale=color_scale, legend=None
            )
        )
        st.altair_chart(bar, use_container_width=True)

    st.subheader("Protein vs kalori")
    scatter = alt.Chart(df).mark_circle(
        size=40, opacity=0.6
    ).encode(
        x=alt.X("calories:Q", title="Kalori (kkal/100 g)"),
        y=alt.Y("proteins:Q", title="Protein (g/100 g)"),
        color=alt.Color(
            "category:N", scale=color_scale, title="Kategori"
        ),
        tooltip=[
            "name", "calories", "proteins", "fat",
            "health_score", "category"
        ]
    ).interactive()
    st.altair_chart(scatter, use_container_width=True)


# ─────────────────────────────────────────────
# TAB 2: BANDINGKAN
# ─────────────────────────────────────────────
with tab2:
    st.subheader("Bandingkan beberapa makanan")
    default = [
        n for n in ["Nasi", "Ayam goreng paha", "Nasi Uduk", "Agar-agar"]
        if n in df["name"].values
    ]
    picked = st.multiselect(
        "Pilih makanan (maks 6)",
        df["name"].sort_values(),
        default=default,
        max_selections=6
    )
    if picked:
        sel = df[df["name"].isin(picked)]
        st.dataframe(
            sel[[
                "name", "calories", "proteins", "fat",
                "carbohydrate", "health_score", "category"
            ]].sort_values("health_score", ascending=False),
            hide_index=True,
            use_container_width=True
        )

        long = sel.melt(
            id_vars="name",
            value_vars=[
                "protein_score", "fat_score", "calorie_score"
            ],
            var_name="komponen",
            value_name="skor"
        )
        comp = alt.Chart(long).mark_bar().encode(
            x=alt.X(
                "skor:Q",
                title="Sub-skor (0–100)",
                scale=alt.Scale(domain=[0, 100])
            ),
            y=alt.Y("komponen:N", title=None),
            color=alt.Color("komponen:N", legend=None),
            row=alt.Row("name:N", title=None)
        )
        st.altair_chart(comp, use_container_width=True)
    else:
        st.info("Pilih minimal satu makanan.")


# ─────────────────────────────────────────────
# TAB 3: RANKING
# ─────────────────────────────────────────────
with tab3:
    n = st.slider("Tampilkan berapa makanan?", 5, 30, 10)
    cat_filter = st.multiselect(
        "Filter kategori", CATEGORY_ORDER, default=CATEGORY_ORDER
    )
    pool = df[df["category"].isin(cat_filter)]
    cols = [
        "name", "health_score", "category",
        "calories", "proteins", "fat"
    ]
    a, b = st.columns(2)
    a.subheader(f"Top {n} skor tertinggi")
    a.dataframe(
        pool.nlargest(n, "health_score")[cols],
        hide_index=True, use_container_width=True
    )
    b.subheader(f"{n} skor terendah")
    b.dataframe(
        pool.nsmallest(n, "health_score")[cols],
        hide_index=True, use_container_width=True
    )


# ─────────────────────────────────────────────
# TAB 4: KALKULATOR + PREDIKSI ML
# ─────────────────────────────────────────────
with tab4:
    st.subheader("Hitung skor dan prediksi kategori makanan")
    st.caption("Masukkan kandungan nutrisi per 100 gram.")
    i1, i2, i3, i4 = st.columns(4)
    cal = i1.number_input("Kalori (kkal)", 0.0, 1000.0, 150.0)
    pro = i2.number_input("Protein (g)", 0.0, 100.0, 10.0)
    fat = i3.number_input("Lemak (g)", 0.0, 100.0, 5.0)
    carb = i4.number_input("Karbohidrat (g)", 0.0, 100.0, 20.0)

    one = pd.DataFrame({
        "proteins": [pro], "fat": [fat], "calories": [cal]
    })
    res = compute_scores(
        one, p_ref, f_ref, c_ref, w_p, w_f, w_c
    ).iloc[0]

    r1, r2 = st.columns([1, 2])
    r1.metric("Health Score berbasis rumus", f"{res['health_score']:.1f}")
    r1.write(f"Kategori aturan: **{res['category']}**")
    r2.write(
        f"Protein score **{res['protein_score']:.0f}** · "
        f"Fat score **{res['fat_score']:.0f}** · "
        f"Calorie score **{res['calorie_score']:.0f}**"
    )
    pct = (df["health_score"] < res["health_score"]).mean()
    r2.progress(
        float(pct),
        text=f"Skor lebih tinggi dari {pct:.0%} makanan di dataset"
    )

    st.divider()
    st.subheader("Prediksi kategori menggunakan Machine Learning")
    if ml is not None:
        prediction = ml["best_model"].predict(one[ML_FEATURES])[0]
        st.metric("Prediksi kategori oleh Decision Tree tuned", prediction)
        st.caption(
            "Prediksi ML dapat berbeda dari kategori hasil rumus karena "
            "model mempelajari pola dari data training."
        )
    else:
        st.warning(f"Model belum tersedia: {ml_error}")


# ─────────────────────────────────────────────
# TAB 5: DATA
# ─────────────────────────────────────────────
with tab5:
    q = st.text_input("Cari nama makanan")
    view = (
        df[df["name"].str.contains(q, case=False, na=False)]
        if q else df
    )
    st.dataframe(
        view.drop(columns=["image"], errors="ignore"),
        hide_index=True,
        use_container_width=True
    )
    st.download_button(
        "⬇️ Download hasil skoring (CSV)",
        view.to_csv(index=False).encode("utf-8"),
        "nutrition_scored.csv",
        "text/csv"
    )


# ─────────────────────────────────────────────
# TAB 6: MACHINE LEARNING & EVALUATION
# ─────────────────────────────────────────────
with tab6:
    st.header("🤖 Machine Learning & Model Evaluation")
    st.write(
        "Bagian ini menggunakan supervised learning classification "
        "untuk memprediksi kategori Low, Moderate, dan High."
    )

    st.info(
        "**Catatan interpretasi:** target kategori dibentuk dari Health "
        "Score berbasis formula di dashboard. Jadi model belajar meniru "
        "aturan scoring tersebut. Hasil evaluasi mengukur kemampuan model "
        "meniru label aturan, bukan membuktikan kualitas gizi secara klinis."
    )

    if ml is None:
        st.error(f"Model belum dapat dilatih: {ml_error}")
    else:
        st.subheader("1. Dataset, Features, dan Target")
        left, right = st.columns(2)
        with left:
            st.markdown("**Features (X)**")
            st.write("Protein, lemak, dan kalori.")
        with right:
            st.markdown("**Target (y)**")
            st.write("Kategori Low, Moderate, dan High.")
        st.write(
            f"Data training: **{ml['train_size']}** · "
            f"Data testing: **{ml['test_size']}**"
        )
        st.write("Distribusi target:")
        st.dataframe(
            pd.DataFrame(
                list(ml["class_counts"].items()),
                columns=["Kategori", "Jumlah"]
            ),
            hide_index=True,
            use_container_width=True
        )

        st.divider()
        st.subheader("2. Perbandingan Algoritma")
        st.write(
            "Empat algoritma dibandingkan menggunakan data training "
            "dan pengujian pada test set yang sama."
        )
        st.dataframe(
            ml["comparison"].style.format({
                "CV F1 Macro (rata-rata)": "{:.3f}",
                "CV F1 Macro (std)": "{:.3f}",
                "Test Accuracy": "{:.3f}",
                "Test Precision (macro)": "{:.3f}",
                "Test Recall (macro)": "{:.3f}",
                "Test F1 (macro)": "{:.3f}"
            }),
            hide_index=True,
            use_container_width=True
        )

        chart_data = ml["comparison"].melt(
            id_vars="Model",
            value_vars=["Test Accuracy", "Test F1 (macro)"],
            var_name="Metrik",
            value_name="Skor"
        )
        metric_chart = alt.Chart(chart_data).mark_bar().encode(
            x=alt.X("Skor:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Model:N", sort="-x"),
            color="Metrik:N",
            tooltip=["Model", "Metrik", alt.Tooltip("Skor:Q", format=".3f")]
        )
        st.altair_chart(metric_chart, use_container_width=True)

        st.divider()
        st.subheader("3. Hold-Out Validation")
        st.write(
            "Dataset dibagi menjadi 80% data training dan 20% data testing. "
            "Model dilatih pada training set, kemudian diuji pada data "
            "testing yang tidak digunakan saat fitting."
        )

        st.divider()
        st.subheader("4. K-Fold Cross Validation")
        st.write(
            f"Stratified K-Fold menggunakan **{ml['n_splits']} folds** "
            "pada data training. F1 Macro dihitung pada setiap fold; "
            "tabel perbandingan menampilkan rata-rata dan standar deviasi."
        )

        st.divider()
        st.subheader("5. Hyperparameter Tuning — Grid Search")
        st.write("Algoritma yang dituning: Decision Tree.")
        st.write("Parameter terbaik:")
        st.json(ml["best_params"])
        st.metric(
            "Best CV F1 Macro",
            f"{ml['best_cv_score']:.3f}"
        )
        st.write("Performa model setelah tuning pada test set:")
        metric_cols = st.columns(4)
        for col, (label, value) in zip(
            metric_cols, ml["tuned_metrics"].items()
        ):
            col.metric(label, f"{value:.3f}")

        st.divider()
        st.subheader("6. Confusion Matrix")
        labels = CATEGORY_ORDER
        cm = confusion_matrix(
            ml["y_test"], ml["tuned_pred"], labels=labels
        )
        cm_df = pd.DataFrame(
            cm,
            index=[f"Aktual {x}" for x in labels],
            columns=[f"Prediksi {x}" for x in labels]
        )
        st.dataframe(cm_df, use_container_width=True)
        st.caption(
            "Diagonal menunjukkan jumlah prediksi yang benar. "
            "Angka di luar diagonal menunjukkan kategori yang tertukar."
        )

        st.subheader("Classification Report")
        report = classification_report(
            ml["y_test"],
            ml["tuned_pred"],
            labels=labels,
            output_dict=True,
            zero_division=0
        )
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(
            report_df.style.format("{:.3f}"),
            use_container_width=True
        )

        st.divider()
        st.subheader("7. Interpretasi")
        st.markdown(
            """
            - **Accuracy:** proporsi seluruh prediksi yang benar.
            - **Precision:** ketepatan prediksi pada suatu kategori.
            - **Recall:** kemampuan model menemukan data dari kategori tersebut.
            - **F1-score:** keseimbangan antara precision dan recall.
            - **Confusion Matrix:** memperlihatkan kategori aktual dibandingkan
              kategori hasil prediksi.
            - **K-Fold:** menguji kestabilan model pada beberapa pembagian
              data training.
            - **Grid Search:** mencoba kombinasi parameter untuk mencari
              konfigurasi Decision Tree dengan skor validasi terbaik.
            """
        )
        st.warning(
            "Jangan menyimpulkan model terbaik hanya dari accuracy. "
            "Perhatikan juga F1 Macro dan confusion matrix, terutama bila "
            "jumlah data tiap kategori tidak seimbang."
        )

st.sidebar.divider()
st.sidebar.caption(
    "ML: supervised multiclass classification · "
    "Target berasal dari formula Health Score."
)
