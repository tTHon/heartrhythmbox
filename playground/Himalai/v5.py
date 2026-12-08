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

# 1. โหลดข้อมูลความสูงจริง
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

elev_smooth = gaussian_filter(elev, sigma=2.2)
ny, nx = elev_smooth.shape

interp = RegularGridInterpolator(
    (np.arange(ny), np.arange(nx)),
    elev_smooth,
    bounds_error=False,
    fill_value=None,
)

# 2. สร้างจุดแบบ Multi-Scale (พื้นล่างโปร่ง / ยอดเขาละเอียด)
np.random.seed(42)
step_base = 24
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

# ฝังพิกัดยอดเขาจริง
peaks_gps = [
    ("Ama Dablam", "6,812 m", 86.8614, 27.8619, 6812, False),
    ("Pumori", "7,161 m", 86.8281, 28.0147, 7161, False),
    ("Nuptse", "7,861 m", 86.8886, 27.9664, 7861, False),
    ("Mount Everest", "8,849 m", 86.9250, 27.9881, 8849, True),
    ("Lhotse", "8,516 m", 86.9336, 27.9617, 8516, False),
]
for _, _, lon, lat, h_val, _ in peaks_gps:
  x_pts = np.append(x_pts, (lon - params["west"]) * 100)
  y_pts = np.append(y_pts, (lat - params["south"]) * 111)
  z_vals = np.append(z_vals, h_val)

triang = mtri.Triangulation(x_pts, y_pts)
tri_x = x_pts[triang.triangles].mean(axis=1)
tri_y = y_pts[triang.triangles].mean(axis=1)
tri_z = z_vals[triang.triangles].mean(axis=1)

# --- ทีเด็ด 1: คำนวณระยะจากศูนย์กลางเพื่อเฟดขอบสี่เหลี่ยมให้ละลายกลืนไปกับพื้นหลัง ---
cx, cy = (x_pts.min() + x_pts.max()) / 2, (y_pts.min() + y_pts.max()) / 2
rx, ry = (x_pts.max() - x_pts.min()) / 2, (y_pts.max() - y_pts.min()) / 2
dist_norm = np.sqrt(((tri_x - cx) / rx) ** 2 + ((tri_y - cy) / ry) ** 2)
edge_fade = np.clip(1.25 - (dist_norm**1.8), 0.0, 1.0)

# 3. ตั้งค่าการเรนเดอร์ 3300 x 1350 (22:9)
DPI = 150
W, H = 22 * DPI, 9 * DPI
fig = plt.figure(figsize=(22, 9), dpi=DPI, facecolor="#000000")
ax = fig.add_subplot(111, projection="3d", facecolor="#000000")
plt.subplots_adjust(left=-0.10, right=1.10, top=1.16, bottom=-0.16)
ax.set_axis_off()
ax.grid(False)

cmap_colors = ["#0c4a6e", "#0284c7", "#38bdf8", "#bae6fd", "#fef08a", "#f59e0b"]
custom_cmap = mcolors.LinearSegmentedColormap.from_list(
    "everest_master", cmap_colors
)
norm = mcolors.Normalize(vmin=5300, vmax=8849)

edge_colors = custom_cmap(norm(tri_z))
base_edge_alpha = np.clip(
    np.maximum((tri_z - 5000) / 3850, 0) ** 1.1, 0.15, 0.95
)
edge_colors[:, 3] = base_edge_alpha * edge_fade  # เฟดขอบรอบนอกให้จางหายไป

face_colors = custom_cmap(norm(tri_z))
base_face_alpha = np.clip(
    (np.maximum((tri_z - 5200) / 3650, 0) ** 1.4) * 0.26, 0.02, 0.26
)
face_colors[:, 3] = base_face_alpha * edge_fade

poly = ax.plot_trisurf(
    triang,
    z_vals,
    edgecolors=edge_colors,
    linewidth=0.72,
    antialiased=True,
    shade=False,
)
poly.set_facecolor(face_colors)

# 4. ปรับมุมกล้อง azim=-148 (มองจากทิศตะวันตกเฉียงใต้ค่อนไปทางตะวันตก)
# ช่วยแยก Ama Dablam มาอยู่ฝั่งซ้ายโล่งๆ ไม่ซ้อนทับกับ Nuptse/Everest
ax.set_box_aspect((2.7, 1.9, 1.45))
ax.view_init(elev=5, azim=-148)
ax.set_xlim(2.5, 16.5)
ax.set_ylim(2.0, 19.5)
ax.set_zlim(4800, 9200)

fig.canvas.draw()
scale_y_map = {}
for m in range(5000, 9500, 1000):
  x2d, y2d, _ = proj3d.proj_transform(9.5, 10.5, m, ax.get_proj())
  _, py_disp = ax.transData.transform((x2d, y2d))
  scale_y_map[m] = int(H - py_disp)

# หาพิกัด 2D ของยอด Everest เพื่อลากเส้นประระดับ 8,849m
ev_x2d, ev_y2d, _ = proj3d.proj_transform(
    (86.9250 - params["west"]) * 100,
    (27.9881 - params["south"]) * 111,
    8849,
    ax.get_proj(),
)
ev_px, ev_py_disp = ax.transData.transform((ev_x2d, ev_y2d))
ev_px, ev_py = int(ev_px), int(H - ev_py_disp)

raw_mesh_path = os.path.join(out_dir, "temp_mesh_v11.png")
plt.savefig(raw_mesh_path, dpi=DPI, facecolor="#000000")

# 5. วาดเลเยอร์ป้ายชื่อในพิกัด 3D (ขยับระยะก้านชี้ให้สมดุล ไม่ชนกัน)
for coll in list(ax.collections):
  coll.remove()

stem_offsets = {
    "Ama Dablam": 360,
    "Pumori": 320,
    "Nuptse": 280,
    "Mount Everest": 340,
    "Lhotse": 260,
}

for name, h_str, lon, lat, h_val, is_main in peaks_gps:
  x3d = (lon - params["west"]) * 100
  y3d = (lat - params["south"]) * 111
  stem_top = h_val + stem_offsets[name]

  line_col = "#facc15" if is_main else "#7dd3fc"
  title_col = "#fef08a" if is_main else "#f8fafc"
  f_size = 14 if is_main else 11
  f_weight = "bold" if is_main else "normal"

  ax.scatter([x3d], [y3d], [h_val], color=line_col, s=26, zorder=10)
  ax.plot(
      [x3d, x3d],
      [y3d, y3d],
      [h_val, stem_top],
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

raw_labels_path = os.path.join(out_dir, "temp_labels_v11.png")
plt.savefig(raw_labels_path, dpi=DPI, transparent=True)
plt.close()

# 6. รวมเลเยอร์และเพิ่ม Glow + กราฟิก Scientific
lines_sharp = Image.open(raw_mesh_path).convert("RGB")
labels_layer = Image.open(raw_labels_path).convert("RGBA")

glow_layer = lines_sharp.filter(ImageFilter.GaussianBlur(radius=8))
glow_layer = ImageEnhance.Brightness(glow_layer).enhance(0.55)

bg_canvas = Image.new("RGB", lines_sharp.size, (11, 17, 32))
composed = ImageChops.add(bg_canvas, glow_layer)
composed = ImageChops.add(composed, lines_sharp)

scale_overlay = Image.new("RGBA", composed.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(scale_overlay)
try:
  font_scale = ImageFont.truetype("arial.ttf", 22)
  font_ev_tag = ImageFont.truetype("arialbd.ttf", 20)
except:
  font_scale = font_ev_tag = ImageFont.load_default()

ruler_x = 185
draw.line(
    [(ruler_x, scale_y_map[9000]), (ruler_x, scale_y_map[5000])],
    fill=(148, 163, 184, 80),
    width=2,
)

# เส้นตารางแนวตั้งจางๆ เพิ่มความรู้สึกแบบแผนที่วิทยาศาสตร์
for xg in range(ruler_x + 420, W - 100, 480):
  draw.line([(xg, 80), (xg, H - 80)], fill=(148, 163, 184, 14), width=1)

for m, py in scale_y_map.items():
  if 40 <= py <= H - 40:
    draw.line(
        [(ruler_x - 14, py), (ruler_x, py)], fill=(203, 213, 225, 180), width=2
    )
    draw.line([(ruler_x + 20, py), (W - 80, py)], fill=(148, 163, 184, 16), width=1)
    draw.text(
        (ruler_x - 28, py),
        f"{m:,}m",
        fill=(148, 163, 184, 210),
        font=font_scale,
        anchor="rm",
    )

# --- ทีเด็ด 2: เส้นประสีทองลากจากยอด Everest (8,849m) ไปชนแกนสเกลซ้ายมือ ---
for dx in range(ruler_x + 12, ev_px - 15, 18):
  draw.line([(dx, ev_py), (dx + 9, ev_py)], fill=(250, 204, 21, 95), width=2)
draw.text(
    (ruler_x - 28, ev_py),
    "8,849m",
    fill=(250, 204, 21, 230),
    font=font_ev_tag,
    anchor="rm",
)

final_img = Image.alpha_composite(composed.convert("RGBA"), scale_overlay)
final_img = Image.alpha_composite(final_img, labels_layer).convert("RGB")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
final_path = os.path.join(out_dir, f"everest_v5_{timestamp}.png")
final_img.save(final_path)

for p in [raw_mesh_path, raw_labels_path]:
  if os.path.exists(p):
    os.remove(p)

print(f"Success! Saved to: {final_path}")
