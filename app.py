import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt
from groq import Groq
import os

# PAGE CONFIG
st.set_page_config(
    page_title="SmartPrice AI",
    page_icon="💰",
    layout="wide"
)

# CUSTOM UI STYLING
st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
}

h1 {
    font-weight: 700;
}

.stButton>button {
    background-color:#0A84FF;
    color:white;
    border-radius:10px;
    padding:10px 20px;
    font-size:16px;
    border:none;
}

.stButton>button:hover {
    background-color:#0066CC;
}

.metric-card {
    background-color:#f5f7fa;
    padding:20px;
    border-radius:12px;
}

</style>
""", unsafe_allow_html=True)

# GROQ CLIENT
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
# LOAD MODEL
model = pickle.load(open("pricing_model.pkl","rb"))
import os

# HEADER
st.title("💰 SmartPrice AI")
st.subheader("Dynamic Pricing Optimization Engine")
st.write("AI-powered retail price recommendation system.")

# SIDEBAR INPUTS
with st.sidebar:

    st.header("Market Conditions")

    demand = st.slider(
        "Customer Demand Level",
        10,100,50
    )

    stock = st.slider(
        "Available Stock",
        10,200,80
    )

    competitor_price = st.number_input(
        "Competitor Price (₹)",
        100,5000,1000
    )

    season = st.selectbox(
        "Season",
        ["Normal","Festival","Holiday","Sale"]
    )

    generate = st.button("Generate Optimal Price")

# MAIN SECTION
if generate:

    input_data = np.array([[demand, stock, competitor_price]])

    predicted_price = model.predict(input_data)[0]

    prompt = f"""
You are a retail pricing AI assistant.

Explain why the optimal price is ₹{predicted_price:.2f}
based on these market conditions.

Demand level: {demand}
Stock level: {stock}
Competitor price: ₹{competitor_price}
Season: {season}

Explain in simple language for a retail store owner.
"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    ai_explanation = response.choices[0].message.content

    # PRICE RESULT CARD
    st.markdown("### Recommended Price")

    st.markdown(
    f"""
    <div style='
    background:#0A84FF;
    padding:35px;
    border-radius:14px;
    text-align:center;
    color:white;
    font-size:40px;
    font-weight:700'>
    ₹{predicted_price:.2f}
    </div>
    """,
    unsafe_allow_html=True
    )

    st.divider()

    # SALES ESTIMATION
    expected_sales = demand * 0.6
    expected_sales = min(expected_sales, stock)

    # REVENUE
    estimated_profit = expected_sales * predicted_price

    # METRICS DASHBOARD
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Demand Level", demand)

    with col2:
        st.metric("Expected Sales", int(expected_sales))

    with col3:
        st.metric("Estimated Revenue (₹)", f"{estimated_profit:,.0f}")

    st.divider()

    # PRICE SIMULATION GRAPH
    price_range = np.linspace(
        competitor_price * 0.5,
        competitor_price * 1.5,
        60
    )

    profits = []

    for price in price_range:

        demand_factor = max(0.1, 1 - (price / (competitor_price * 2)))
        sales = demand * demand_factor

        sales = max(0, sales)
        sales = min(sales, stock)

        profit = sales * price

        profits.append(profit)

    fig, ax = plt.subplots(figsize=(8,4))

    ax.plot(price_range, profits, linewidth=3)

    ax.axvline(
        predicted_price,
        linestyle="--",
        linewidth=2
    )

    ax.set_xlabel("Price (₹)", fontsize=12)
    ax.set_ylabel("Estimated Revenue (₹)", fontsize=12)

    ax.set_title(
        "Revenue vs Price Simulation",
        fontsize=14,
        weight="bold"
    )

    ax.grid(alpha=0.3)

    st.pyplot(fig)

    st.divider()

    # AI EXPLANATION
    with st.expander("AI Pricing Insight"):
        st.write(ai_explanation)

# FOOTER
st.divider()
st.caption("SmartPrice AI — Intelligent Retail Pricing System")