import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. Page Setup & Dark Analytics Theme
# --------------------------------------------------
st.set_page_config(
    page_title="Student Study-Time Performance Analyzer",
    layout="wide",
)

st.markdown("""
<style>
    .stApp { background-color: #0E1117; color: #F0F6FC; }
    section[data-testid="stSidebar"] { background-color: #131722; }
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #263040;
        border-top: 3px solid #00E5FF;
        padding: 12px 14px;
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"] { color: #00E5FF; }
    .team-card {
        background-color: #161B22;
        border: 1px solid #263040;
        border-left: 3px solid #00E5FF;
        padding: 10px 12px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
    .leader-card {
        background-color: #161B22;
        border: 1px solid #FFC107;
        border-left: 4px solid #FFC107;
        padding: 10px 12px;
        border-radius: 8px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 2. Sidebar: Input Controls & Graph Options
# --------------------------------------------------
st.sidebar.title("Model Controls")
st.sidebar.write("Horus University – Egypt")
st.sidebar.write("AI Level 1 | Data Science (Project 1)")
st.sidebar.divider()

x = st.sidebar.slider("Study Time x (hours):", 0.0, 7.0, 2.0, 0.5)
st.sidebar.button("Calculate", type="primary", use_container_width=True)

st.sidebar.divider()
st.sidebar.subheader("Display Options")
show_tangent = st.sidebar.checkbox("Show Tangent Line", value=True)
show_derivative = st.sidebar.checkbox("Show Derivative Graph y'(x)", value=True)

# --------------------------------------------------
# 3. Main Header & Model Panel
# --------------------------------------------------
st.title("Student Study-Time Performance Analyzer")
st.caption("Horus University – Egypt | Artificial Intelligence – Level 1 | Team Leader: Mazen Mohamed Ahmed (82611402)")

col_m1, col_m2, col_m3 = st.columns(3)
with col_m1:
    st.info("**Model:** y(x) = -2x² + 16x + 35")
with col_m2:
    st.info("**1st Derivative:** y'(x) = -4x + 16")
with col_m3:
    st.info("**2nd Derivative:** y''(x) = -4 < 0 (Max at x = 4)")

# --------------------------------------------------
# 4. Calculus Calculations
# --------------------------------------------------
y = -2 * (x ** 2) + 16 * x + 35
dy = -4 * x + 16

# --------------------------------------------------
# 5. Results Panel (KPI Cards)
# --------------------------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("Predicted Score y(x)", f"{y:.1f} / 100")
col2.metric("Rate of Change y'(x)", f"{dy:+.1f} pts/hr")
col3.metric("Optimal Peak (Max)", "4.0 hrs (67 pts)")

# --------------------------------------------------
# 6. Decision Message
# --------------------------------------------------
if x < 4:
    st.info(f"Increasing Phase: At {x:.1f} hrs, the score is rising (+{dy:.1f} pts/hr). Studying toward 4 hours reaches the peak of 67/100.")
elif x == 4:
    st.success("Peak Reached: At 4.0 hrs, the rate of change y'(4) = 0 (horizontal tangent) and the modeled score reaches its maximum (67 / 100).")
else:
    st.warning(f"Decreasing Phase: Beyond 4 hours, the rate of change is negative ({dy:.1f} pts/hr), showing diminishing returns in this model.")

# --------------------------------------------------
# 7. Compact Side-by-Side Visualizations
# --------------------------------------------------
x_values = np.linspace(0, 7, 150)
y_values = -2 * (x_values ** 2) + 16 * x_values + 35
dy_values = -4 * x_values + 16

def build_main_plot():
    fig, ax = plt.subplots(figsize=(5.8, 3.2), dpi=120)
    fig.patch.set_facecolor("#161B22")
    ax.set_facecolor("#161B22")

    ax.plot(x_values, y_values, color="#00E5FF", linewidth=2.2, label="y = -2x² + 16x + 35")

    if show_tangent:
        x_tan = np.linspace(max(0, x - 1.5), min(7, x + 1.5), 50)
        y_tan = y + dy * (x_tan - x)
        ax.plot(x_tan, y_tan, color="#FFC107", linewidth=2.0, label=f"Tangent (Slope = {dy:+.1f})")

    ax.scatter([4], [67], color="#FF4B4B", s=75, zorder=5, label="Peak (4, 67)")
    ax.scatter([x], [y], color="#00E676", s=75, zorder=6, label=f"Selected ({x:.1f}, {y:.1f})")
    ax.axvline(x, color="#00E676", linestyle="--", alpha=0.35)

    ax.set_title("Study Time vs. Modeled Score", color="#F0F6FC", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Study Time x (hours)", color="#C9D1D9", fontsize=9)
    ax.set_ylabel("Score (out of 100)", color="#C9D1D9", fontsize=9)
    ax.set_ylim(25, 78)
    ax.tick_params(colors="#C9D1D9", labelsize=8)
    ax.grid(True, color="#263040", linestyle=":", alpha=0.8)

    for spine in ax.spines.values():
        spine.set_color("#263040")

    ax.legend(facecolor="#0E1117", edgecolor="#263040", labelcolor="#F0F6FC", fontsize=7.5)
    plt.tight_layout()
    return fig

if show_derivative:
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.pyplot(build_main_plot())
    with col_g2:
        fig2, ax2 = plt.subplots(figsize=(5.8, 3.2), dpi=120)
        fig2.patch.set_facecolor("#161B22")
        ax2.set_facecolor("#161B22")

        ax2.plot(x_values, dy_values, color="#A371F7", linewidth=2.2, label="y'(x) = -4x + 16")
        ax2.axhline(0, color="#8B949E", linestyle="--", linewidth=1.1)
        ax2.fill_between(x_values, dy_values, 0, where=(dy_values >= 0), color="#00E676", alpha=0.18, label="Positive (Increasing)")
        ax2.fill_between(x_values, dy_values, 0, where=(dy_values < 0), color="#FF4B4B", alpha=0.18, label="Negative (Decreasing)")
        ax2.scatter([4], [0], color="#FF4B4B", s=70, zorder=5)
        ax2.scatter([x], [dy], color="#00E676", s=70, zorder=6)

        ax2.set_title("First Derivative: Rate of Change y'(x)", color="#F0F6FC", fontsize=10.5, fontweight="bold")
        ax2.set_xlabel("Study Time x (hours)", color="#C9D1D9", fontsize=9)
        ax2.set_ylabel("Rate (pts/hr)", color="#C9D1D9", fontsize=9)
        ax2.tick_params(colors="#C9D1D9", labelsize=8)
        ax2.grid(True, color="#263040", linestyle=":", alpha=0.8)

        for spine in ax2.spines.values():
            spine.set_color("#263040")

        ax2.legend(facecolor="#0E1117", edgecolor="#263040", labelcolor="#F0F6FC", fontsize=7.5)
        plt.tight_layout()
        st.pyplot(fig2)
else:
    _, col_center, _ = st.columns([1, 2.2, 1])
    with col_center:
        st.pyplot(build_main_plot())

# --------------------------------------------------
# 8. Simulated Data Table (x = 0 to 7)
# --------------------------------------------------
with st.expander("View Simulated Educational Data Table (x = 0 to 7 hours)"):
    hours = [0, 1, 2, 3, 4, 5, 6, 7]
    scores = []
    rates = []

    for h in hours:
        scores.append(-2 * (h ** 2) + 16 * h + 35)
        rates.append(-4 * h + 16)

    table = pd.DataFrame({
        "Study Time (hours)": hours,
        "Modeled Score y(x)": scores,
        "Rate of Change y'(x)": rates,
    })
    st.dataframe(table, use_container_width=True, hide_index=True)

# --------------------------------------------------
# 9. Project Team Grid (10 Members in 2 Balanced Rows of 5)
# --------------------------------------------------
st.divider()
st.subheader("Project Team")

team = [
    ("Mazen Mohamed Ahmed", "82611402", "Cyber Security (Leader)", True),
    ("Ziad Reda Abdelkader", "8261975", "Cyber Security", False),
    ("Ebrahim Mohamed", "8261531", "Data Science", False),
    ("Yahia Ashraf Elkenawy", "8261218", "Cyber Security", False),
    ("Amina Khalil", "8261193", "Cyber Security", False),
    ("Ahmed Reda El-metwaly Saleh", "8261559", "Data Science", False),
    ("Nourseen Hassan Mohamed", "8261807", "Data Science", False),
    ("Yousef Sameh Moharam", "8261850", "Cyber Security", False),
    ("Mahmoud Mohamed Taha", "82611246", "Intelligent Systems", False),
    ("Ahmed Wael Saad", "8261949", "Robotics", False),
]

cols = st.columns(5)
for i, (name, student_id, spec, is_leader) in enumerate(team):
    card_class = "leader-card" if is_leader else "team-card"
    with cols[i % 5]:
        st.markdown(
            f'<div class="{card_class}">'
            f'<strong>{name}</strong><br>'
            f'<span style="color:#8B949E; font-size:0.85em;">ID: {student_id}</span><br>'
            f'<span style="color:#00E5FF; font-size:0.85em;">{spec}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.caption("Disclaimer: All values are simulated educational data for learning Calculus, not a real psychological or academic guarantee.")