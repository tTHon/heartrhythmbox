from datetime import datetime
import os
from bmi_topography import Topography
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import rasterio
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, generic_gradient_magnitude, sobel

# 1. โหลดข้อมูลความสูงจริงจาก OpenTopography
out_dir = os.path.dirname(os.path.abspath(__file__))
params = Topography.DEFAULT.copy()
params.update({
    "dem_type": "SRTMGL1",
    "south": 27.84,
    "north": 28.04,
    "west": 86.80,
    "east": 86.98,
    "cache_dir": out_dir,
})
tif_path = Topography(**params).fetch()

with rasterio.open(tif_path) as src:
  elev = src.read(1).astype(float)
  transform = src.transform

# เกลี่ยผิวภูเขาให้นุ่มนวลเหมือนคลื่นผ้าไหม
elev_smooth = gaussian_filter(elev, sigma=2.2)
ny, nx = elev_smooth.shape

interp = RegularGridInterpolator(
    (np.arange(ny), np.arange(nx)),
    elev_smooth,
    bounds_error=False,
    fill_value=None,
)

# 2. สร้างจุดโครงข่ายความละเอียดสูง (Multi-Scale Mesh)
np.random.seed(42)
step_base = 2
gy_b, gx_b = np.meshgrid(
    np.arange(0, ny, step_base), np.arange(0, nx, step_base), indexing="ij"
)
jy_b = gy_b + np.random.uniform(-0.3 * step_base, 0.3 * step_base, gy_b.shape)
jx_b = gx_b + np.random.uniform(-0.3 * step_base, 0.3 * step_base, gx_b.shape)
jy_b[0, :] = 0
jy_b[-1, :] = ny - 1
jx_b[:, 0] = 0
jx_b[:, -1] = nx - 1

pts_base = np.column_stack((jy_b.ravel(), jx_b.ravel()))

grad = generic_gradient_magnitude(elev_smooth, sobel)
grad_norm = (grad - grad.min()) / (grad.max() - grad.min())
high_mask = (elev_smooth > 6700) & (
    np.random.rand(ny, nx) < (0.009 * grad_norm)
)
pts_ridge = np.column_stack(np.where(high_mask))

pts_rc = np.vstack((pts_base, pts_ridge))
z_vals = interp(pts_rc)

lons, lats = rasterio.transform.xy(transform, pts_rc[:, 0], pts_rc[:, 1])
x_pts = (np.array(lons) - params["west"]) * 100
y_pts = (np.array(lats) - params["south"]) * 111

# ค้นหาจุดยอดสูงสุดจริง (Local Maximum) รอบพิกัด GPS เพื่อให้เส้นชี้ตรงปลายยอด 100%
peaks_gps = [
    ("Ama Dablam", "6,812 m", 86.8614, 27.8619, 6812, False),
    ("Pumori", "7,161 m", 86.8281, 28.0147, 7161, False),
    ("Nuptse", "7,861 m", 86.8886, 27.9664, 7861, False),
    ("Mount Everest", "8,849 m", 86.9250, 27.9881, 8849, True),
    ("Lhotse", "8,516 m", 86.9336, 27.9617, 8516, False),
]

peak_exact_coords = {}
search_radius = 18  # ค้นหาในรัศมี ~500 เมตรรอบพิกัด GPS

for name, _, lon, lat, h_val, _ in peaks_gps:
  c_center = int(
      round(
          (lon - params["west"]) / (params["east"] - params["west"]) * (nx - 1)
      )
  )
  r_center = int(
      round(
          (params["north"] - lat)
          / (params["north"] - params["south"])
          * (ny - 1)
      )
  )

  r_min, r_max = max(0, r_center - search_radius), min(
      ny, r_center + search_radius + 1
  )
  c_min, c_max = max(0, c_center - search_radius), min(
      nx, c_center + search_radius + 1
  )

  sub_grid = elev_smooth[r_min:r_max, c_min:c_max]
  local_r, local_c = np.unravel_index(np.argmax(sub_grid), sub_grid.shape)
  best_r, best_c = r_min + local_r, c_min + local_c

  best_lon, best_lat = rasterio.transform.xy(transform, best_r, best_c)
  px_3d = (best_lon - params["west"]) * 100
  py_3d = (best_lat - params["south"]) * 111
  pz_3d = float(elev_smooth[best_r, best_c])

  peak_exact_coords[name] = (px_3d, py_3d, pz_3d)
  x_pts = np.append(x_pts, px_3d)
  y_pts = np.append(y_pts, py_3d)
  z_vals = np.append(z_vals, pz_3d)

triang = mtri.Triangulation(x_pts, y_pts)
tri_x = x_pts[triang.triangles].mean(axis=1)
tri_y = y_pts[triang.triangles].mean(axis=1)
tri_z = z_vals[triang.triangles].mean(axis=1)

# เฟดขอบสี่เหลี่ยมรอบนอกให้กลืนไปกับพื้นหลัง
cx, cy = (x_pts.min() + x_pts.max()) / 2, (y_pts.min() + y_pts.max()) / 2
rx, ry = (x_pts.max() - x_pts.min()) / 2, (y_pts.max() - y_pts.min()) / 2
dist_norm = np.sqrt(((tri_x - cx) / rx) ** 2 + ((tri_y - cy) / ry) ** 2)
edge_fade = np.clip(1.25 - (dist_norm**1.8), 0.0, 1.0)

# 3. ตั้งค่าการเรนเดอร์ 3300 x 1350 (อัตราส่วน 22:9) แบบ Orthographic
DPI = 150
W, H = 22 * DPI, 9 * DPI
fig = plt.figure(figsize=(22, 9), dpi=DPI, facecolor="#000000")
ax = fig.add_subplot(111, projection="3d", facecolor="#000000")
plt.subplots_adjust(left=-0.05, right=1.15, top=1.16, bottom=-0.16)
ax.set_axis_off()
ax.grid(False)
ax.set_proj_type("ortho")

cmap_colors = ["#0c4a6e", "#0284c7", "#38bdf8", "#bae6fd", "#fef08a", "#f59e0b"]
custom_cmap = mcolors.LinearSegmentedColormap.from_list(
    "everest_focus", cmap_colors
)
VMIN, VMAX = 5000, 8849
norm = mcolors.Normalize(vmin=VMIN, vmax=VMAX)

edge_colors = custom_cmap(norm(tri_z))
base_edge_alpha = np.where(
    tri_z < 7800,
    np.clip(np.maximum((tri_z - 5000) / 3850, 0) * 0.45, 0.10, 0.38),
    np.clip((tri_z - 7500) / 1350, 0.65, 1.0),
)
edge_colors[:, 3] = base_edge_alpha * edge_fade

face_colors = custom_cmap(norm(tri_z))
base_face_alpha = np.where(
    tri_z < 7800,
    np.clip(np.maximum((tri_z - 5000) / 3850, 0) * 0.18, 0.02, 0.15),
    np.clip(((tri_z - 7600) / 1250) * 0.52, 0.18, 0.52),
)
face_colors[:, 3] = base_face_alpha * edge_fade

poly = ax.plot_trisurf(
    triang,
    z_vals,
    edgecolors=edge_colors,
    linewidth=0.75,
    antialiased=True,
    shade=False,
)
poly.set_facecolor(face_colors)

# 4. ตั้งมุมกล้อง
# 4. ตั้งมุมกล้องและขยายขอบเขตให้กล่อง 3D Grid โอบล้อมเทือกเขาทั้งหมด
ax.set_box_aspect((2.7, 1.9, 1.45))
ax.view_init(elev=5, azim=-148)
ax.set_xlim(0.0, 18.5)
ax.set_ylim(0.0, 21.5)
ax.set_zlim(4600, 9200)

fig.canvas.draw()


# ฟังก์ชันแปลงพิกัดมุมซ้ายสุดของผนัง 3D Grid (gx_min, gy_max, elev_m) เป็นพิกัด Pixel 2D
def get_grid_corner_pixel(elev_m):
  x2d, y2d, _ = proj3d.proj_transform(0.0, 21.5, elev_m, ax.get_proj())
  px_disp, py_disp = ax.transData.transform((x2d, y2d))
  return int(px_disp), int(H - py_disp)


y_9000 = get_grid_corner_pixel(9000)[1]
y_8000 = get_grid_corner_pixel(8000)[1]
y_6000 = get_grid_corner_pixel(6000)[1]
y_5000 = get_grid_corner_pixel(5000)[1]

raw_mesh_path = os.path.join(out_dir, "temp_mesh_v10.png")
plt.savefig(raw_mesh_path, dpi=DPI, facecolor="#000000")

# 5. วาดเลเยอร์ 3D Grid + แกนความสูง + เส้นประ 8,000m บนระนาบ 3D เดียวกัน 100%
for coll in list(ax.collections):
  coll.remove()

gx_min, gx_max = 0.0, 18.5
gy_min, gy_max = 0.0, 21.5
gz_min, gz_max = 4600, 9000
grid_col = "#64748b"

# 1) ตารางฐานล่าง (XY Plane ที่ระดับ 4,600m)
for x_val in np.linspace(gx_min, gx_max, 10):
  ax.plot(
      [x_val, x_val],
      [gy_min, gy_max],
      [gz_min, gz_min],
      color=grid_col,
      lw=0.6,
      alpha=0.22,
  )
for y_val in np.linspace(gy_min, gy_max, 10):
  ax.plot(
      [gx_min, gx_max],
      [y_val, y_val],
      [gz_min, gz_min],
      color=grid_col,
      lw=0.6,
      alpha=0.22,
  )

# 2) ตารางผนังด้านหลังทั้ง 2 ด้าน (XZ Plane ที่ gy_max และ YZ Plane ที่ gx_max)
for z_val in range(5000, 9500, 1000):
  if z_val == 8000:
    continue  # เว้น 8,000m ไว้ลากเป็นเส้นประสีทองพิเศษ
  ax.plot(
      [gx_min, gx_max],
      [gy_max, gy_max],
      [z_val, z_val],
      color=grid_col,
      lw=0.6,
      alpha=0.16,
  )
  ax.plot(
      [gx_max, gx_max],
      [gy_min, gy_max],
      [z_val, z_val],
      color=grid_col,
      lw=0.6,
      alpha=0.16,
  )

# --- ทีเด็ด: ลากเส้นประสีทอง 8,000m บนผนัง 3D Grid ทั้ง 2 ด้าน (อยู่ระนาบเดียวกับ Grid เป๊ะ!) ---
ax.plot(
    [gx_min, gx_max],
    [gy_max, gy_max],
    [8000, 8000],
    color="#facc15",
    lw=1.3,
    ls="--",
    alpha=0.75,
)
ax.plot(
    [gx_max, gx_max],
    [gy_min, gy_max],
    [8000, 8000],
    color="#facc15",
    lw=1.3,
    ls="--",
    alpha=0.75,
)

# เส้นแกนหลักแนวตั้งที่มุมซ้ายของผนัง 3D Grid (gx_min, gy_max) รับกับตัวเลขสเกล
ax.plot(
    [gx_min, gx_min],
    [gy_max, gy_max],
    [gz_min, gz_max],
    color="#94a3b8",
    lw=1.1,
    alpha=0.55,
)

# เส้นตั้งบนผนังด้านหลังทั้ง 2 ด้าน
for x_val in np.linspace(gx_min, gx_max, 10):
  ax.plot(
      [x_val, x_val],
      [gy_max, gy_max],
      [gz_min, gz_max],
      color=grid_col,
      lw=0.6,
      alpha=0.14,
  )
for y_val in np.linspace(gy_min, gy_max, 10):
  ax.plot(
      [gx_max, gx_max],
      [y_val, y_val],
      [gz_min, gz_max],
      color=grid_col,
      lw=0.6,
      alpha=0.14,
  )

# วาดป้ายชื่อยอดเขาที่จุดยอดสูงสุดจริง
stem_offsets = {
    "Ama Dablam": 1050,
    "Pumori": 380,
    "Nuptse": 580,
    "Mount Everest": 360,
    "Lhotse": 320,
}

for name, h_str, lon, lat, h_val, is_main in peaks_gps:
  x3d, y3d, z_pos = peak_exact_coords[name]
  stem_top = z_pos + stem_offsets[name]

  is_high_peak = h_val >= 8000
  line_col = (
      "#facc15" if is_main else ("#bae6fd" if is_high_peak else "#64748b")
  )
  title_col = (
      "#fef08a" if is_main else ("#e2e8f0" if is_high_peak else "#94a3b8")
  )
  f_size = 14.5 if is_main else (11 if is_high_peak else 9.5)
  f_weight = "bold" if is_main else "normal"

  ax.scatter([x3d], [y3d], [z_pos], color=line_col, s=26, zorder=10)
  ax.plot(
      [x3d, x3d],
      [y3d, y3d],
      [z_pos, stem_top],
      color=line_col,
      linewidth=1.1,
      alpha=0.85,
  )
  ax.text(
      x3d,
      y3d,
      stem_top + 65,
      f"{name}\n{h_str}",
      color=title_col,
      fontsize=f_size,
      fontweight=f_weight,
      ha="center",
      va="bottom",
      family="sans-serif",
  )

raw_labels_path = os.path.join(out_dir, "temp_labels_v10.png")
plt.savefig(raw_labels_path, dpi=DPI, transparent=True)
plt.close()

# 6. รวมเลเยอร์ + Veil Shadow + Minimal Axis Scale
lines_sharp = Image.open(raw_mesh_path).convert("RGB")
labels_layer = Image.open(raw_labels_path).convert("RGBA")

glow_layer = lines_sharp.filter(ImageFilter.GaussianBlur(radius=8))
glow_layer = ImageEnhance.Brightness(glow_layer).enhance(0.50)

BG_RGB = (11, 17, 32)
bg_canvas = Image.new("RGB", lines_sharp.size, BG_RGB)
composed = ImageChops.add(bg_canvas, glow_layer)
composed = ImageChops.add(composed, lines_sharp)

# --- พารามิเตอร์ควบคุม Veil Shadow & Scanlines (ปรับแต่งความทึบได้ตรงนี้) ---
VEIL_START_ELEV = (
    8000  # ระดับความสูงที่เริ่มบัง (เช่น 8000 หรือ 7600 เพื่อเปิดช่วงล่างมากขึ้น)
)
VEIL_FOG_OPACITY = (
    175  # ความทึบของม่านเงามืดด้านล่าง (0 - 255 ยิ่งมากยิ่งมืดบังยอดเตี้ย)
)
VEIL_LINE_OPACITY = 42  # ความชัดของเส้นแนวนอน Scanlines (0 - 255)

veil_overlay = Image.new("RGBA", composed.size, (0, 0, 0, 0))
v_draw = ImageDraw.Draw(veil_overlay)

px_per_1000m = y_5000 - y_6000
y_cutoff = int(y_5000 - ((VEIL_START_ELEV - 5000) / 1000.0) * px_per_1000m)
y_bottom = y_5000 + 150

for py in range(y_cutoff, min(H, y_bottom)):
  progress = (py - y_cutoff) / max(1, (y_bottom - y_cutoff))
  fog_alpha = int(
      np.clip((progress**0.85) * VEIL_FOG_OPACITY, 0, VEIL_FOG_OPACITY)
  )
  v_draw.line([(0, py), (W, py)], fill=(*BG_RGB, fog_alpha), width=1)

for py in range(y_cutoff + 8, min(H - 60, y_bottom), 10):
    progress = (py - y_cutoff) / max(1, (y_bottom - y_cutoff))
    line_alpha = int(
            np.clip(np.sin(progress * np.pi) * VEIL_LINE_OPACITY, 5, VEIL_LINE_OPACITY)
    )
    v_draw.line(
            [(820, py), (W - 350, py)], fill=(148, 163, 184, line_alpha), width=1
    )
composed = Image.alpha_composite(composed.convert("RGBA"), veil_overlay)

# --- Minimal Axis Scale (เส้นแกนบางเรียบหรู ไม่แย่งซีนยอดเขา) ---

# --- วาดตัวเลขสเกลชิดกับเสาแกนซ้ายของ 3D Grid (gx_min, gy_max) พอดีเป๊ะ ---
scale_overlay = Image.new("RGBA", composed.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(scale_overlay)
try:
  font_scale = ImageFont.truetype("arial.ttf", 20)
  font_ev_tag = ImageFont.truetype("arialbd.ttf", 21)
except:
  font_scale = font_ev_tag = ImageFont.load_default()

for m in range(5000, 9500, 1000):
  px, py = get_grid_corner_pixel(m)
  if m == 8000:
    draw.line([(px - 12, py), (px, py)], fill=(250, 204, 21, 240), width=2)
    draw.text(
        (px - 18, py),
        "8,000m",
        fill=(250, 204, 21, 245),
        font=font_ev_tag,
        anchor="rm",
    )
  else:
    draw.line([(px - 10, py), (px, py)], fill=(203, 213, 225, 160), width=1)
    draw.text(
        (px - 18, py),
        f"{m:,}m",
        fill=(148, 163, 184, 200),
        font=font_scale,
        anchor="rm",
    )

final_img = Image.alpha_composite(composed, scale_overlay)
final_img = Image.alpha_composite(final_img, labels_layer).convert("RGB")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
final_path = os.path.join(out_dir, f"everest_v7_{timestamp}.png")
final_img.save(final_path)
for p in [raw_mesh_path, raw_labels_path]:
    if os.path.exists(p):
        os.remove(p)
print(f"Success! Saved to: {final_path}")