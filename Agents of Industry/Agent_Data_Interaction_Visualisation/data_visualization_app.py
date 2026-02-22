import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

# Set Streamlit page configuration
st.set_page_config(layout="wide", page_title="Extensive Data Visualizations", page_icon="📊")

st.title("📊 Extensive Interactive Data Visualizations")
st.markdown("Explore various types of interactive charts generated from synthetic data.")

# --- 1. Generate Synthetic Data ---
@st.cache_data
def generate_data():
    np.random.seed(42)
    data = {
        'x_value': np.random.rand(200) * 100,
        'y_value': np.random.rand(200) * 150,
        'category': np.random.choice(['A', 'B', 'C', 'D'], 200),
        'size': np.random.rand(200) * 200 + 50,
        'date': pd.to_datetime(pd.date_range('2023-01-01', periods=200, freq='D')),
        'value_ts': np.random.randn(200).cumsum() + 100,
        'group': np.random.choice(['Group 1', 'Group 2'], 200, p=[0.6, 0.4])
    }
    df = pd.DataFrame(data)
    return df

df = generate_data()

st.subheader("Sample Data Head")
st.dataframe(df.head())

# --- 2. Interactive Controls (Sidebar) ---
with st.sidebar:
    st.header("Chart Controls")
    chart_type = st.selectbox(
        "Select Chart Type:",
        ["Scatter Plot", "Line Chart (Time Series)", "Bar Chart", "Histogram"]
    )
    selected_categories = st.multiselect(
        "Filter Categories (for Scatter & Bar):",
        options=df['category'].unique(),
        default=df['category'].unique()
    )
    df_filtered = df[df['category'].isin(selected_categories)]

# --- 3. Chart Generation Based on Selection ---
st.subheader(f"Displaying: {chart_type}")

if chart_type == "Scatter Plot":
    st.write("An interactive scatter plot showing relationships between numerical variables, colored by category.")
    chart = alt.Chart(df_filtered).mark_point().encode(
        x=alt.X('x_value', title='X-Axis Value', axis=alt.Axis(format='~s')),
        y=alt.Y('y_value', title='Y-Axis Value', axis=alt.Axis(format='~s')),
        color=alt.Color('category', title='Data Category'),
        size=alt.Size('size', title='Point Size', scale=alt.Scale(range=[50, 1000])),
        tooltip=['x_value', 'y_value', 'category', 'size']
    ).properties(
        title='Interactive Scatter Plot of X vs Y by Category'
    ).interactive()
    st.altair_chart(chart, use_container_width=True)

elif chart_type == "Line Chart (Time Series)":
    st.write("An interactive line chart showing trends over time for different groups.")
    chart = alt.Chart(df).mark_line(point=True).encode(
        x=alt.X('date', title='Date', axis=alt.Axis(format='%Y-%m-%d')),
        y=alt.Y('value_ts', title='Value Over Time', axis=alt.Axis(format='~s')),
        color=alt.Color('group', title='Time Series Group'),
        tooltip=[alt.Tooltip('date', format='%Y-%m-%d'), 'value_ts', 'group']
    ).properties(
        title='Interactive Line Chart of Value Over Time'
    ).interactive()
    st.altair_chart(chart, use_container_width=True)

elif chart_type == "Bar Chart":
    st.write("A bar chart comparing the count of items per category.")
    chart = alt.Chart(df_filtered).mark_bar().encode(
        x=alt.X('category', title='Category', sort='-y'),
        y=alt.Y('count()', title='Count of Items'),
        color=alt.Color('category', title='Data Category'),
        tooltip=['category', 'count()']
    ).properties(
        title='Bar Chart of Item Counts by Category'
    ).interactive()
    st.altair_chart(chart, use_container_width=True)

elif chart_type == "Histogram":
    st.write("A histogram showing the distribution of 'y_value'.")
    chart = alt.Chart(df).mark_bar().encode(
        x=alt.X('y_value', bin=alt.Bin(maxbins=20), title='Y-Value Bins'),
        y=alt.Y('count()', title='Frequency'),
        tooltip=[alt.Tooltip('y_value', bin=True), 'count()']
    ).properties(
        title='Histogram of Y-Value Distribution'
    ).interactive()
    st.altair_chart(chart, use_container_width=True)

st.markdown("---")
st.info("To interact with the charts, use your mouse for zooming, panning, and hovering over data points for tooltips. You can filter data using the sidebar controls.")
