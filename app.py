import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from satellite_engine import analyze_waterbody
import streamlit as st

st.set_page_config(page_title="JalRakshak", layout="wide")

st.title("🛰️ JalRakshak: Satellite Waterbody Monitor")
st.write("Encroachment & algal bloom early-warning prototype.")


def parse_single_coord(text):
  """Converts DMS (e.g., 26°15'41.26"N) or Decimal (e.g., 26.2615° N or -26.2615) to float."""
  text = text.strip().upper()
  hemi = None
  for h in ["N", "S", "E", "W"]:
    if h in text:
      hemi = h
      break

  nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", text)]
  if not nums:
    raise ValueError("No numbers found")

  val = abs(nums[0])
  if len(nums) >= 2:
    val += nums[1] / 60.0
  if len(nums) >= 3:
    val += nums[2] / 3600.0

  if hemi in ["S", "W"] or (hemi is None and nums[0] < 0):
    val = -val
  return val


def parse_coordinates(raw_input):
  """Parses combined Google Earth / Google Maps coordinate strings into (lat, lon)."""
  cleaned = raw_input.strip()
  if "," in cleaned:
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if len(parts) == 2:
      return parse_single_coord(parts[0]), parse_single_coord(parts[1])

  match = re.match(r"^(.+?[NSns])\s+(.+)$", cleaned)
  if match:
    return parse_single_coord(match.group(1)), parse_single_coord(
        match.group(2)
    )

  parts = cleaned.split()
  if len(parts) == 2:
    return parse_single_coord(parts[0]), parse_single_coord(parts[1])

  raise ValueError("Invalid coordinate format")


LAKES = {
    "Tighra Dam (Gwalior)": (26.2155, 78.0065),
    "Ramaua Dam (Gwalior)": (26.1558, 78.2215),
    "Janak Taal (Gwalior)": (26.2412, 78.1631),
    "Katora Taal (Gwalior)": (26.1956, 78.1724),
    "Custom Coordinates": (None, None),
}

choice = st.selectbox("Select Waterbody:", list(LAKES.keys()))

lat, lon = None, None
valid_coords = True

if choice == "Custom Coordinates":
  raw_coords = st.text_input(
      "Paste Coordinates (Google Earth DMS or Google Maps Decimal):",
      value="26°15'41.26\"N 77°49'42.18\"E",
      help=(
          "Supports Google Earth (e.g. 26°15'41.26\"N 77°49'42.18\"E) or"
          " Google Maps (e.g. 26.2615, 77.8284)"
      ),
  )
  try:
    lat, lon = parse_coordinates(raw_coords)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
      raise ValueError("Out of bounds")
    st.caption(f"✅ Converted Decimal Coordinates: **{lat:.6f}° N, {lon:.6f}° E**")
  except Exception:
    valid_coords = False
    st.error(
        "⚠️ Could not read coordinates. Try formats like `26°15'41.26\"N"
        " 77°49'42.18\"E` or `26.1558, 78.2215`."
    )
else:
  lat, lon = LAKES[choice]
  st.caption(f"Coordinates: {lat}° N, {lon}° E")

if st.button("🚀 Scan Waterbody", type="primary", disabled=not valid_coords):
  with st.spinner("Scanning Sentinel-2 spectral bands..."):
    res = analyze_waterbody(lat=lat, lon=lon)

    if res["status"] == "NO_WATER":
      st.warning(f"### ⚠️ NO WATERBODY FOUND — {res['reason']}")
      st.info("Tip: Enter coordinates within 5 km of a lake, pond, or dam.")
      st.stop()

    if res["status"] == "SAFE":
      st.success(f"### ✅ SAFE — {res['reason']}")
    else:
      st.error(f"### 🚨 UNSAFE — {res['reason']}")

    wbs = res["waterbodies"]
    tot_ha = round(sum(w["Area (Hectares)"] for w in wbs), 2)
    max_w = max((w["Max Width (m)"] for w in wbs), default=0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Waterbodies Found", len(wbs))
    m2.metric("Total Surface Area", f"{tot_ha} ha")
    m3.metric("Largest Width", f"{max_w} m")
    m4.metric("Source", res["source"])

    st.subheader("Individual Waterbody Breakdown")
    st.dataframe(pd.DataFrame(wbs), use_container_width=True, hide_index=True)

    st.subheader("Satellite Spectral Map Analysis")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].imshow(res["old_mask"], cmap="Blues", vmin=0, vmax=1)
    axes[0].set_title(f"2021 Baseline ({res['old_date']})")
    axes[0].axis("off")

    cmap = np.zeros((*res["old_mask"].shape, 3))
    cmap[:, :] = [0.92, 0.90, 0.85]
    cmap[res["new_mask"]] = [0.05, 0.30, 0.65]
    cmap[res["old_mask"] & (~res["new_mask"])] = [0.88, 0.15, 0.15]

    axes[1].imshow(cmap)
    axes[1].set_title("2026 Current (Red = Lost)")
    axes[1].axis("off")

    axes[2].set_facecolor("#ebe6d8")
    im = axes[2].imshow(res["new_ndci"], cmap="RdYlGn_r", vmin=0.0, vmax=0.30)
    axes[2].set_title("Algal Density (NDCI)")
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    px, py = res.get("pin_xy", (None, None))
        for idx_ax, ax in enumerate(axes):
            for label_txt, (cx, cy) in res.get("wb_centers", []):
              ax.text(
                  cx,
                  cy,
                  label_txt,
                  color="white",
                  fontsize=8,
                  fontweight="bold",
                  ha="center",
                  va="center",
                  bbox=dict(
                      boxstyle="round,pad=0.2", fc="black", ec="white", alpha=0.65
                  ),
              )
            if px is not None and py is not None:
              ax.plot(
                  px,
                  py,
                  marker="*",
                  markersize=13,
                  color="#FFD700",
                  markeredgecolor="black",
                  markeredgewidth=1.2,
              )
              if idx_ax == 1:
                ax.annotate(
                    "Your Pin",
                    xy=(px, py),
                    xytext=(0, -14),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    fontweight="bold",
                    color="black",
                    bbox=dict(
                        boxstyle="round,pad=0.2",
                        fc="#FFD700",
                        ec="black",
                        alpha=0.9,
                    ),
                )
    
       st.pyplot(fig)
