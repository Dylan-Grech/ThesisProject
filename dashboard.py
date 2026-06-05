import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Restaurant Review Inconsistency Dashboard",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E2761;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #8A94B2;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        border-left: 4px solid #E63946;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1E2761;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8A94B2;
        margin-top: 0.2rem;
    }
    .finding-box {
        background: #EEF2FF;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        border-left: 4px solid #1E2761;
        margin: 0.5rem 0;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1E2761;
        margin-bottom: 1rem;
        margin-top: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_csv("ri_full_predictions.csv")
    return df

df = load_data()

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
st.sidebar.markdown("## 🍽️ Navigation")
page = st.sidebar.radio(
    "Select Page",
    [
        "📊 Overview",
        "🔍 Research Questions",
        "💰 Price & Time Analysis",
        "🔎 Review Explorer",
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Researcher:** Dylan Grech")
st.sidebar.markdown("**Supervisor:** Oriana Ebejer")
st.sidebar.markdown("**Institute:** MCAST — IICT")
st.sidebar.markdown("**Programme:** BSc Software Development")
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** UCSD Google Local 2021")
st.sidebar.markdown("**State:** Rhode Island, USA")
st.sidebar.markdown(f"**Total Reviews:** {len(df):,}")

# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================
if page == "📊 Overview":

    st.markdown(
        '<div class="main-header">'
        'Bridging the Gap Between Text Sentiment & Star Ratings'
        '</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sub-header">'
        'A Supervised Learning Approach with Explainable AI — '
        'Rhode Island Restaurant Reviews'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">402,614</div>
            <div class="metric-label">Reviews Analysed</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">17,906</div>
            <div class="metric-label">Predicted Inconsistent</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">4.45%</div>
            <div class="metric-label">Inconsistency Rate</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">0.84</div>
            <div class="metric-label">Model AUC-ROC</div>
        </div>
        """, unsafe_allow_html=True)

    with col5:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">0.654</div>
            <div class="metric-label">Cohen's Kappa</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown(
            '<div class="section-title">Rating Distribution in Dataset</div>',
            unsafe_allow_html=True
        )
        rating_counts = df["rating"].value_counts().sort_index()
        fig_rating = px.bar(
            x=rating_counts.index,
            y=rating_counts.values,
            labels={"x": "Star Rating", "y": "Number of Reviews"},
            color=rating_counts.values,
            color_continuous_scale=["#CADCFC", "#1E2761"],
            text=rating_counts.values,
        )
        fig_rating.update_traces(
            texttemplate="%{text:,}",
            textposition="outside",
            textfont=dict(color="black", size=12),
            hovertemplate="<b>%{x} Stars</b><br>Reviews: %{y:,}<extra></extra>"
        )
        fig_rating.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(t=40, b=40, l=40, r=20),
            xaxis=dict(tickmode="linear"),
        )
        st.plotly_chart(fig_rating, use_container_width=True)

    with col_right:
        st.markdown(
            '<div class="section-title">Inconsistency Rate by Star Rating</div>',
            unsafe_allow_html=True
        )
        rating_stats = df.groupby("rating").agg(
            total=("predicted_inconsistent", "count"),
            inconsistent=("predicted_inconsistent", "sum")
        ).reset_index()
        rating_stats["rate"] = round(
            rating_stats["inconsistent"] /
            rating_stats["total"] * 100, 2
        )
        fig_incon = px.bar(
            rating_stats,
            x="rating",
            y="rate",
            labels={"rating": "Star Rating", "rate": "Inconsistency Rate (%)"},
            color="rate",
            color_continuous_scale=["#CADCFC", "#E63946"],
            text="rate",
        )
        fig_incon.update_traces(
            texttemplate="%{text}%",
            textposition="outside",
            textfont=dict(color="black", size=12),
            hovertemplate=(
                "<b>%{x} Stars</b><br>"
                "Inconsistency Rate: %{y}%<extra></extra>"
            )
        )
        fig_incon.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,
            coloraxis_showscale=False,
            margin=dict(t=40, b=40, l=40, r=20),
            xaxis=dict(tickmode="linear"),
        )
        st.plotly_chart(fig_incon, use_container_width=True)

    st.markdown(
        '<div class="section-title">Key Findings</div>',
        unsafe_allow_html=True
    )

    f1, f2, f3 = st.columns(3)

    with f1:
        st.markdown("""
        <div class="finding-box">
            <strong>📊 3-Star Reviews Most Inconsistent</strong><br>
            Mid-range reviewers show the highest inconsistency
            rate at 31.09% — extreme raters (1★ and 5★) are
            most consistent with their text.
        </div>
        """, unsafe_allow_html=True)

    with f2:
        st.markdown("""
        <div class="finding-box">
            <strong>💰 Budget Restaurants Drive Inconsistency</strong><br>
            $ tier restaurants show 9.84% inconsistency vs 0.62%
            for $$$$ tier — contradicting the original hypothesis
            that premium restaurants would show more inconsistency.
        </div>
        """, unsafe_allow_html=True)

    with f3:
        st.markdown("""
        <div class="finding-box">
            <strong>📈 Inconsistency Peaked 2017–2018</strong><br>
            Inconsistency rates reached their highest levels in
            2017–2018 at 4.89% and 5.32%, declining steadily
            to 3.17% by 2021.
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# PAGE 2 — RESEARCH QUESTIONS
# ============================================================
elif page == "🔍 Research Questions":

    st.markdown(
        '<div class="main-header">Research Questions & Results</div>',
        unsafe_allow_html=True
    )

    # RQ1
    st.markdown("---")
    st.markdown("""
    <div class="finding-box">
        <strong>RQ1:</strong> What inconsistencies exist between the
        sentiment expressed in review text and the numerical rating
        provided by users?
    </div>
    """, unsafe_allow_html=True)

    rating_stats = df.groupby("rating").agg(
        total=("predicted_inconsistent", "count"),
        inconsistent=("predicted_inconsistent", "sum"),
        mean_gap=("sentiment_gap", "mean"),
        mean_prob=("inconsistency_probability", "mean")
    ).reset_index()
    rating_stats["rate"] = round(
        rating_stats["inconsistent"] /
        rating_stats["total"] * 100, 2
    )

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.bar(
            rating_stats,
            x="rating",
            y="rate",
            title="Inconsistency Rate by Star Rating",
            labels={"rating": "Star Rating", "rate": "Inconsistency Rate (%)"},
            color="rate",
            color_continuous_scale=["#CADCFC", "#E63946"],
            text="rate"
        )
        fig1.update_traces(
            texttemplate="%{text}%",
            textposition="outside",
            textfont=dict(color="black", size=12),
            hovertemplate=(
                "<b>%{x} Stars</b><br>Rate: %{y}%<extra></extra>"
            )
        )
        fig1.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            coloraxis_showscale=False,
            xaxis=dict(tickmode="linear"),
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.bar(
            rating_stats,
            x="rating",
            y="mean_gap",
            title="Mean Sentiment-Rating Gap by Star Rating",
            labels={"rating": "Star Rating", "mean_gap": "Mean Sentiment-Rating Gap"},
            color="mean_gap",
            color_continuous_scale=["#CADCFC", "#1E2761"],
            text=rating_stats["mean_gap"].round(3)
        )
        fig2.update_traces(
            texttemplate="%{text}",
            textposition="outside",
            textfont=dict(color="black", size=12),
            hovertemplate=(
                "<b>%{x} Stars</b><br>Mean Gap: %{y:.3f}<extra></extra>"
            )
        )
        fig2.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            coloraxis_showscale=False,
            xaxis=dict(tickmode="linear"),
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    <div class="finding-box">
        <strong>Finding:</strong> 3-star reviews show the highest
        inconsistency rate at 31.09%, while 5-star reviews are
        the most consistent at just 0.03%. This suggests that
        extreme ratings align more naturally with reviewer sentiment,
        while mid-range ratings are most prone to text-rating mismatch.
    </div>
    """, unsafe_allow_html=True)

    # RQ2
    st.markdown("---")
    st.markdown("""
    <div class="finding-box">
        <strong>RQ2:</strong> Does price tier moderate the degree
        of sentiment-rating inconsistency in restaurant reviews?
    </div>
    """, unsafe_allow_html=True)

    price_df = df.dropna(subset=["price_tier"])
    price_stats = price_df.groupby("price_tier").agg(
        total=("predicted_inconsistent", "count"),
        inconsistent=("predicted_inconsistent", "sum"),
        mean_prob=("inconsistency_probability", "mean"),
        mean_gap=("sentiment_gap", "mean")
    ).reset_index()
    price_stats["rate"] = round(
        price_stats["inconsistent"] /
        price_stats["total"] * 100, 2
    )
    price_stats["label"] = price_stats["price_tier"].map(
        {1.0: "$ (Budget)", 2.0: "$$ (Moderate)",
         3.0: "$$$ (Expensive)", 4.0: "$$$$ (Premium)"}
    )

    col3, col4 = st.columns(2)

    with col3:
        fig3 = px.bar(
            price_stats,
            x="label",
            y="rate",
            title="Inconsistency Rate by Price Tier",
            labels={"label": "Price Tier", "rate": "Inconsistency Rate (%)"},
            color="rate",
            color_continuous_scale=["#CADCFC", "#E63946"],
            text="rate"
        )
        fig3.update_traces(
            texttemplate="%{text}%",
            textposition="outside",
            textfont=dict(color="black", size=12),
            hovertemplate=(
                "<b>%{x}</b><br>Rate: %{y}%<extra></extra>"
            )
        )
        fig3.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            coloraxis_showscale=False,
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        fig4 = px.bar(
            price_stats,
            x="label",
            y="mean_prob",
            title="Mean Inconsistency Probability by Price Tier",
            labels={"label": "Price Tier", "mean_prob": "Mean Inconsistency Probability"},
            color="mean_prob",
            color_continuous_scale=["#CADCFC", "#1E2761"],
            text=price_stats["mean_prob"].round(3)
        )
        fig4.update_traces(
            texttemplate="%{text}",
            textposition="outside",
            textfont=dict(color="black", size=12),
            hovertemplate=(
                "<b>%{x}</b><br>Mean Prob: %{y:.3f}<extra></extra>"
            )
        )
        fig4.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            coloraxis_showscale=False,
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("""
    <div class="finding-box">
        <strong>Finding:</strong> Contrary to the original hypothesis,
        budget ($ tier) restaurants show the highest inconsistency
        rate at 9.84%, while premium ($$$$ tier) restaurants show
        only 0.62%. Price tier does moderate inconsistency but in
        the opposite direction to what was predicted.
    </div>
    """, unsafe_allow_html=True)

    # RQ3
    st.markdown("---")
    st.markdown("""
    <div class="finding-box">
        <strong>RQ3:</strong> Does the presence of price-complaint
        language in review text predict a decline in star ratings
        over time for the same restaurant?
    </div>
    """, unsafe_allow_html=True)

    price_mention_stats = df.groupby("price_mentioned").agg(
        total=("predicted_inconsistent", "count"),
        inconsistent=("predicted_inconsistent", "sum"),
        mean_rating=("rating", "mean"),
        mean_gap=("sentiment_gap", "mean"),
        mean_prob=("inconsistency_probability", "mean")
    ).reset_index()
    price_mention_stats["rate"] = round(
        price_mention_stats["inconsistent"] /
        price_mention_stats["total"] * 100, 2
    )
    price_mention_stats["label"] = price_mention_stats[
        "price_mentioned"
    ].map({0: "No Price Mention", 1: "Price Mentioned"})

    col5, col6 = st.columns(2)

    with col5:
        fig5 = px.bar(
            price_mention_stats,
            x="label",
            y="rate",
            title="Inconsistency Rate: Price Mention vs No Mention",
            labels={"label": "", "rate": "Inconsistency Rate (%)"},
            color="label",
            color_discrete_map={
                "No Price Mention": "#1E2761",
                "Price Mentioned": "#E63946"
            },
            text="rate"
        )
        fig5.update_traces(
            texttemplate="%{text}%",
            textposition="outside",
            textfont=dict(color="black", size=12),
            hovertemplate=(
                "<b>%{x}</b><br>Rate: %{y}%<extra></extra>"
            )
        )
        fig5.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig5, use_container_width=True)

    with col6:
        fig6 = px.bar(
            price_mention_stats,
            x="label",
            y="mean_rating",
            title="Average Star Rating: Price Mention vs No Mention",
            labels={"label": "", "mean_rating": "Average Star Rating"},
            color="label",
            color_discrete_map={
                "No Price Mention": "#1E2761",
                "Price Mentioned": "#E63946"
            },
            text=price_mention_stats["mean_rating"].round(2)
        )
        fig6.update_traces(
            texttemplate="%{text}",
            textposition="outside",
            textfont=dict(color="black", size=12),
            hovertemplate=(
                "<b>%{x}</b><br>Avg Rating: %{y:.2f}<extra></extra>"
            )
        )
        fig6.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            showlegend=False,
            yaxis=dict(range=[0, 5.5]),
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig6, use_container_width=True)

    st.markdown("""
    <div class="finding-box">
        <strong>Finding:</strong> Reviews mentioning price show a
        lower average star rating (3.86) compared to reviews that
        do not mention price (4.25), suggesting price dissatisfaction
        is associated with lower ratings. However, price-mentioning
        reviews show a lower inconsistency rate (1.54% vs 5.04%),
        indicating that when reviewers write about price they tend
        to rate more consistently with their written sentiment.
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# PAGE 3 — PRICE & TIME ANALYSIS
# ============================================================
elif page == "💰 Price & Time Analysis":

    st.markdown(
        '<div class="main-header">Price & Time Analysis</div>',
        unsafe_allow_html=True
    )

    time_stats = df.groupby("review_year").agg(
        total=("predicted_inconsistent", "count"),
        inconsistent=("predicted_inconsistent", "sum"),
        price_mentions=("price_mentioned", "sum"),
        mean_rating=("rating", "mean"),
        mean_gap=("sentiment_gap", "mean"),
        mean_prob=("inconsistency_probability", "mean")
    ).reset_index()
    time_stats["inconsistency_rate"] = round(
        time_stats["inconsistent"] /
        time_stats["total"] * 100, 2
    )
    time_stats["price_mention_rate"] = round(
        time_stats["price_mentions"] /
        time_stats["total"] * 100, 2
    )
    time_stats = time_stats[time_stats["total"] >= 100]

    st.markdown(
        '<div class="section-title">'
        'Inconsistency Rate Over Time (2010–2021)'
        '</div>',
        unsafe_allow_html=True
    )
    fig_time1 = px.line(
        time_stats,
        x="review_year",
        y="inconsistency_rate",
        markers=True,
        labels={"review_year": "Year", "inconsistency_rate": "Inconsistency Rate (%)"},
        color_discrete_sequence=["#E63946"]
    )
    fig_time1.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(t=20, b=40),
        xaxis=dict(tickmode="linear", dtick=1),
    )
    fig_time1.update_traces(
        line=dict(width=3),
        marker=dict(size=8),
        hovertemplate=(
            "<b>%{x}</b><br>Inconsistency Rate: %{y}%<extra></extra>"
        )
    )
    st.plotly_chart(fig_time1, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            '<div class="section-title">Price Mention Rate Over Time</div>',
            unsafe_allow_html=True
        )
        fig_time2 = px.line(
            time_stats,
            x="review_year",
            y="price_mention_rate",
            markers=True,
            labels={"review_year": "Year", "price_mention_rate": "Price Mention Rate (%)"},
            color_discrete_sequence=["#1E2761"]
        )
        fig_time2.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(t=20, b=40),
            xaxis=dict(tickmode="linear", dtick=1),
        )
        fig_time2.update_traces(
            line=dict(width=3),
            marker=dict(size=8),
            hovertemplate=(
                "<b>%{x}</b><br>Price Mention Rate: %{y}%<extra></extra>"
            )
        )
        st.plotly_chart(fig_time2, use_container_width=True)

    with col2:
        st.markdown(
            '<div class="section-title">Average Star Rating Over Time</div>',
            unsafe_allow_html=True
        )
        fig_time3 = px.line(
            time_stats,
            x="review_year",
            y="mean_rating",
            markers=True,
            labels={"review_year": "Year", "mean_rating": "Average Star Rating"},
        )
        fig_time3.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(t=20, b=40),
            xaxis=dict(tickmode="linear", dtick=1),
            yaxis=dict(range=[3.5, 5.0]),
        )
        fig_time3.update_traces(
            line=dict(width=3, color="#1E2761"),
            marker=dict(size=8, color="#1E2761"),
            hovertemplate=(
                "<b>%{x}</b><br>Avg Rating: %{y:.3f}<extra></extra>"
            )
        )
        st.plotly_chart(fig_time3, use_container_width=True)

    st.markdown(
        '<div class="section-title">'
        'Inconsistency Rate vs Price Mention Rate Over Time'
        '</div>',
        unsafe_allow_html=True
    )
    fig_dual = go.Figure()
    fig_dual.add_trace(go.Scatter(
        x=time_stats["review_year"],
        y=time_stats["inconsistency_rate"],
        name="Inconsistency Rate (%)",
        line=dict(color="#E63946", width=3),
        marker=dict(size=8),
        hovertemplate=(
            "<b>%{x}</b><br>Inconsistency: %{y}%<extra></extra>"
        )
    ))
    fig_dual.add_trace(go.Scatter(
        x=time_stats["review_year"],
        y=time_stats["price_mention_rate"],
        name="Price Mention Rate (%)",
        line=dict(color="#1E2761", width=3, dash="dash"),
        marker=dict(size=8),
        hovertemplate=(
            "<b>%{x}</b><br>Price Mentions: %{y}%<extra></extra>"
        )
    ))
    fig_dual.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis=dict(tickmode="linear", dtick=1, title="Year"),
        yaxis=dict(title="Rate (%)"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(t=50, b=40),
        hovermode="x unified"
    )
    st.plotly_chart(fig_dual, use_container_width=True)

    st.markdown("""
    <div class="finding-box">
        <strong>Finding:</strong> Both inconsistency rate and price
        mention rate show a declining trend from 2017 to 2021.
        Price mention rates fell from 17.59% in 2017 to 15.50% in
        2021, while inconsistency peaked at 5.32% in 2018 before
        declining to 3.17% in 2021.
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# PAGE 4 — REVIEW EXPLORER
# ============================================================
elif page == "🔎 Review Explorer":

    st.markdown(
        '<div class="main-header">Review Explorer</div>',
        unsafe_allow_html=True
    )

    tab1, tab2 = st.tabs([
        "🏆 Most Inconsistent Restaurants",
        "🔍 Search Reviews"
    ])

    with tab1:
        st.markdown(
            '<div class="section-title">'
            'Top 20 Most Inconsistent Restaurants'
            '</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            "Restaurants with at least 10 reviews, "
            "ranked by mean inconsistency probability."
        )

        restaurant_stats = df.groupby("name").agg(
            total_reviews=("predicted_inconsistent", "count"),
            inconsistent=("predicted_inconsistent", "sum"),
            mean_prob=("inconsistency_probability", "mean"),
            mean_rating=("rating", "mean"),
            mean_gap=("sentiment_gap", "mean")
        ).reset_index()
        restaurant_stats = restaurant_stats[
            restaurant_stats["total_reviews"] >= 10
        ]
        restaurant_stats["inconsistency_rate_%"] = round(
            restaurant_stats["inconsistent"] /
            restaurant_stats["total_reviews"] * 100, 2
        )
        restaurant_stats["mean_prob"] = round(
            restaurant_stats["mean_prob"], 4
        )
        restaurant_stats["mean_rating"] = round(
            restaurant_stats["mean_rating"], 2
        )
        restaurant_stats["mean_gap"] = round(
            restaurant_stats["mean_gap"], 3
        )
        top20 = restaurant_stats.nlargest(20, "mean_prob")

        fig_rest = px.bar(
            top20,
            x="mean_prob",
            y="name",
            orientation="h",
            title="Top 20 Restaurants by Mean Inconsistency Probability",
            labels={
                "mean_prob": "Mean Inconsistency Probability",
                "name": "Restaurant"
            },
            color="mean_prob",
            color_continuous_scale=["#CADCFC", "#E63946"],
            text=top20["mean_prob"].round(3)
        )
        fig_rest.update_traces(
            textposition="outside",
            textfont=dict(color="black", size=12),
            hovertemplate=(
                "<b>%{y}</b><br>Mean Prob: %{x:.3f}<extra></extra>"
            )
        )
        fig_rest.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed"),
            margin=dict(t=50, b=40, l=200),
            height=600,
        )
        st.plotly_chart(fig_rest, use_container_width=True)

        st.dataframe(
            top20[[
                "name", "total_reviews", "inconsistent",
                "inconsistency_rate_%", "mean_prob", "mean_rating"
            ]].rename(columns={
                "name": "Restaurant",
                "total_reviews": "Total Reviews",
                "inconsistent": "Inconsistent",
                "inconsistency_rate_%": "Inconsistency Rate (%)",
                "mean_prob": "Mean Probability",
                "mean_rating": "Avg Rating"
            }),
            use_container_width=True,
            hide_index=True
        )

    with tab2:
        st.markdown(
            '<div class="section-title">Search and Explore Reviews</div>',
            unsafe_allow_html=True
        )

        col_search, col_filter = st.columns([2, 1])

        with col_search:
            search_term = st.text_input(
                "Search by restaurant name",
                placeholder="e.g. McDonald's, Pizza Hut, Dunkin..."
            )

        with col_filter:
            show_only = st.selectbox(
                "Show",
                ["All reviews", "Inconsistent only", "Consistent only"]
            )

        rating_filter = st.multiselect(
            "Filter by star rating",
            options=[1, 2, 3, 4, 5],
            default=[1, 2, 3, 4, 5]
        )

        filtered = df.copy()

        if search_term:
            filtered = filtered[
                filtered["name"].str.contains(
                    search_term, case=False, na=False
                )
            ]

        if show_only == "Inconsistent only":
            filtered = filtered[
                filtered["predicted_inconsistent"] == 1
            ]
        elif show_only == "Consistent only":
            filtered = filtered[
                filtered["predicted_inconsistent"] == 0
            ]

        if rating_filter:
            filtered = filtered[
                filtered["rating"].isin(rating_filter)
            ]

        filtered = filtered.sort_values(
            "inconsistency_probability", ascending=False
        )

        st.markdown(f"**{len(filtered):,} reviews match your filters**")

        display_df = filtered.head(50)[[
            "name", "rating", "vader_score",
            "sentiment_gap", "inconsistency_probability",
            "predicted_inconsistent", "review_year", "text"
        ]].copy()

        display_df["inconsistency_probability"] = display_df[
            "inconsistency_probability"
        ].round(3)
        display_df["vader_score"] = display_df[
            "vader_score"
        ].round(3)
        display_df["sentiment_gap"] = display_df[
            "sentiment_gap"
        ].round(3)
        display_df["predicted_inconsistent"] = display_df[
            "predicted_inconsistent"
        ].map({1: "⚠️ Inconsistent", 0: "✅ Consistent"})

        display_df = display_df.rename(columns={
            "name"                     : "Restaurant",
            "rating"                   : "Stars",
            "vader_score"              : "VADER",
            "sentiment_gap"            : "Gap",
            "inconsistency_probability": "Inconsistency Prob",
            "predicted_inconsistent"   : "Prediction",
            "review_year"              : "Year",
            "text"                     : "Review Text"
        })

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Review Text": st.column_config.TextColumn(
                    width="large"
                ),
                "Inconsistency Prob": st.column_config.ProgressColumn(
                    min_value=0,
                    max_value=1,
                    format="%.3f"
                )
            }
        )

        if len(filtered) > 50:
            st.caption(
                f"Showing top 50 of {len(filtered):,} results "
                f"sorted by inconsistency probability."
            )