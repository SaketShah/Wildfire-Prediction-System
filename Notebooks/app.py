import streamlit as st
st.set_page_config(page_title="Wildfire Intelligence System", layout="wide")

import numpy as np
import pandas as pd
import joblib
import datetime as dt
from streamlit_folium import st_folium
import folium


# ============================================================
# Load Models
# ============================================================

@st.cache_resource
def load_frp_model():
    return joblib.load("frp_catboost_final.pkl")

@st.cache_resource
def load_classifier_model():
    return joblib.load("balanced_fire_model.joblib")

frp_model = load_frp_model()
clf_model = load_classifier_model()

# ============================================================
# Feature Lists
# ============================================================

FRP_FEATURES = [
    "latitude", "longitude",
    "bright_t31",
    "confidence",
    "day_of_year",
    "mode",
    "elevation",
    "slope",
    "aspect"
]

CLASSIFIER_FEATURES = [
    "t2m_max_c", "d2m_mean_c", "wind_speed",
    "u10_mean", "v10_mean",
    "elevation", "slope", "aspect", "landcover",
    "grid_lat", "grid_lon"
]

# ============================================================
# Helper Functions
# ============================================================

def predict_frp(latitude, longitude,
                bright_t31, confidence,
                acq_date, mode,
                elevation, slope, aspect):

    day_of_year = acq_date.timetuple().tm_yday

    data = {
        "latitude": [latitude],
        "longitude": [longitude],
        "bright_t31": [bright_t31],
        "confidence": [confidence],
        "day_of_year": [day_of_year],
        "mode": [str(mode)],
        "elevation": [elevation],
        "slope": [slope],
        "aspect": [aspect]
    }

    df_input = pd.DataFrame(data, columns=FRP_FEATURES)
    log_frp = frp_model.predict(df_input)[0]
    frp_value = np.expm1(log_frp)  # convert back

    return float(frp_value)


def predict_wildfire_risk(t2m_max_c, d2m_mean_c, wind_speed,
                          u10_mean, v10_mean,
                          elevation, slope, aspect, landcover,
                          grid_lat, grid_lon):

    # Ensure landcover is numeric (XGBoost requires numeric dtypes)
    try:
        landcover_val = float(landcover)
    except ValueError:
        # You can customize this or show a nicer Streamlit error
        landcover_val = np.nan

    data = {
        "t2m_max_c": [t2m_max_c],
        "d2m_mean_c": [d2m_mean_c],
        "wind_speed": [wind_speed],
        "u10_mean": [u10_mean],
        "v10_mean": [v10_mean],
        "elevation": [elevation],
        "slope": [slope],
        "aspect": [aspect],
        "landcover": [landcover_val],  # ✅ numeric now
        "grid_lat": [grid_lat],
        "grid_lon": [grid_lon],
    }

    X = pd.DataFrame(data, columns=CLASSIFIER_FEATURES)

    # Just to be 100% sure everything is numeric:
    X = X.astype(float)

    result = clf_model.predict(X)[0]
    return int(result)


# ============================================================
# Session State Init (for shared location)
# ============================================================

if "lat" not in st.session_state:
    st.session_state.lat = 37.5   # California-ish
if "lon" not in st.session_state:
    st.session_state.lon = -120.5

# ============================================================
# Sidebar Navigation
# ============================================================

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to:",
    ["Select Location on Map", "Wildfire Risk Prediction", "FRP Intensity Prediction"]
)

# ============================================================
# PAGES
# ============================================================

# ---------------- MAP PAGE ----------------
from streamlit_folium import st_folium
import folium

if page == "Select Location on Map":
    st.header("🗺️ Select Fire Location on Map")

    st.write(f"📍 Current location: **{st.session_state.lat:.4f}, {st.session_state.lon:.4f}**")

    # --- Manual coordinate input ---
    col_lat, col_lon = st.columns(2)
    with col_lat:
        typed_lat = st.number_input(
            "Latitude",
            value=float(st.session_state.lat),
            format="%.4f",
            key="typed_lat",
        )
    with col_lon:
        typed_lon = st.number_input(
            "Longitude",
            value=float(st.session_state.lon),
            format="%.4f",
            key="typed_lon",
        )

    if st.button("Use typed coordinates"):
        st.session_state.lat = float(typed_lat)
        st.session_state.lon = float(typed_lon)
        st.success(f"Location updated from input: {st.session_state.lat:.4f}, {st.session_state.lon:.4f}")

    st.markdown("Use the map **or** the boxes above to set an exact location.")

    # --- Map centered on current session_state location ---
    m = folium.Map(location=[st.session_state.lat, st.session_state.lon], zoom_start=6)

    # Show marker at current location for reference
    folium.Marker(
        location=[st.session_state.lat, st.session_state.lon],
        tooltip="Current selection",
    ).add_to(m)

    # Allow click to update location
    m.add_child(folium.LatLngPopup())

    map_data = st_folium(m, width=900, height=550)

    if map_data and map_data.get("last_clicked"):
        st.session_state.lat = map_data["last_clicked"]["lat"]
        st.session_state.lon = map_data["last_clicked"]["lng"]
        st.success(f"Location updated from map: {st.session_state.lat:.4f}, {st.session_state.lon:.4f}")




# ---------------- FIRE CLASSIFIER ----------------
elif page == "Wildfire Risk Prediction":
    st.header("🔥 Wildfire Risk Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        t2m_max_c = st.number_input("2m Max Temp (°C)", value=30.0, key="clf_t2m_max")
        d2m_mean_c = st.number_input("2m Dewpoint (°C)", value=10.0, key="clf_d2m_mean")
        wind_speed = st.number_input("Wind Speed (m/s)", value=5.0, key="clf_wind_speed")

    with col2:
        u10_mean = st.number_input("U10 Mean", value=3.0, key="clf_u10")
        v10_mean = st.number_input("V10 Mean", value=1.0, key="clf_v10")
        elevation_c = st.number_input("Elevation (m)", value=500.0, key="clf_elev")

    with col3:
        slope_c = st.number_input("Slope (deg)", value=5.0, key="clf_slope")
        aspect_c = st.number_input("Aspect (deg)", value=180.0, key="clf_aspect")
        landcover_c = st.number_input("Landcover Code", value=5.0, step=1.0, key="clf_landcover")
        grid_lat = st.session_state.lat
        grid_lon = st.session_state.lon
        st.write(f"📍 Using location: {grid_lat:.4f}, {grid_lon:.4f}")

    with st.expander("ℹ️ How does location affect fire risk?"):
        st.markdown(
            """
		**Location (lat/lon, elevation, slope, aspect, landcover)** affects fire risk indirectly:

		- Different places have different **fuel types** (forest, grassland, shrubland).
		- **Elevation, slope and aspect** change how fast fuels dry and how fire spreads.
		- Some regions are **historically fire-prone**, so the model learns those hot-spots.
		- Weather inputs (temperature, dewpoint, wind) also depend on location.

		So when you move the location, you’re really changing the **environmental context**
		in which the model is making its fire/no-fire decision.
		"""
        	)


    if st.button("Predict Fire Risk", key="btn_clf"):
        fire_label = predict_wildfire_risk(
            t2m_max_c, d2m_mean_c, wind_speed,
            u10_mean, v10_mean, elevation_c, slope_c,
            aspect_c, landcover_c, grid_lat, grid_lon
        )

        if fire_label == 1:
            st.error("🔥 Fire Likely")
        else:
            st.success("🟢 Fire Unlikely")

# ---------------- FRP PREDICTOR ----------------
elif page == "FRP Intensity Prediction":
    st.header("⚡ Fire Radiative Power (FRP) Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        acq_date = st.date_input(
            "Acquisition Date",
            value=dt.date(2020, 7, 1),
            key="frp_date"
        )
        st.write("📍 Using location from map:")
        st.write(f"Lat: {st.session_state.lat:.4f}")
        st.write(f"Lon: {st.session_state.lon:.4f}")

    with st.expander("ℹ️ How does location affect FRP?"):
        st.markdown(
            """
	FRP (fire intensity) depends on **how much fuel is available and how dry it is**:

		- **Landcover + elevation + slope** describe the fuel and terrain.
		- Some locations repeatedly experience **large, intense fires**, which the model has seen in training.
		- Aspect and terrain can make slopes **drier and more exposed**, increasing intensity.

		So changing location changes the **fuel + terrain profile**, and the model adjusts
		its FRP estimate based on similar fires it has learned from in that region.
		"""
        )


    with col2:
        bright_t31 = st.number_input("Brightness T31 (K)", value=310.0, key="frp_bright_t31")
        confidence = st.number_input("Detection Confidence (%)", value=80, key="frp_confidence")

    with col3:
        mode = st.text_input("Landcover Mode", value="5", key="frp_mode")
        elevation = st.number_input("Elevation (m)", value=500.0, key="frp_elevation")
        slope = st.number_input("Slope (deg)", value=5.0, key="frp_slope")
        aspect = st.number_input("Aspect (deg)", value=180.0, key="frp_aspect")

    if st.button("Predict FRP", key="btn_frp"):
        frp_value = predict_frp(
            st.session_state.lat, st.session_state.lon,
            bright_t31, confidence,
            acq_date, mode,
            elevation, slope, aspect
        )

        st.subheader(f"Predicted FRP: **{frp_value:.2f}**")
        if frp_value < 50:
            st.info("🟢 Low intensity fire")
        elif frp_value < 200:
            st.warning("🟠 Moderate intensity fire")
        else:
            st.error("🔴 HIGH intensity fire — Dangerous!")

