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
from scipy.ndimage import gaussian_filter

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

# เพิ่มความนุ่มนวลของพื้นผิวภูเขา (ลดความแข็งกระด้างของเหลี่ยม)
elev_smooth = gaussian_filter(elev, sigma=2.0)
ny, nx = elev_smooth.shape

# สร้างตัวคำนวณความสูงแบบต่อเนื่อง (Interpolator) เพื่อให้จุดที่ขยับได้ค่าความสูงเป๊ะ
grid_y = np.arange(ny)
grid_x = np.arange(nx)
interp = RegularGridInterpolator(
    (grid_y, grid_x), elev_smooth, bounds_error=False, fill_value=None
)

# 2. สร้างจุดแบบ Jittered Grid (สามเหลี่ยมขนาดสมดุล ไม่แหลมเป็นหนาม)
np.random.seed(42)
step = 25  # ระยะห่างพื้นฐานของสามเหลี่ยม (ปรับเพิ่มให้ใหญ่ขึ้น หรือลดให้ถี่ขึ้นได้)
gy, gx = np.meshgrid(
    np.arange(0, ny, step), np.arange(0, nx, step), indexing="ij"
)

# ขยับจุดแบบสุ่มเล็กน้อย (±35% ของระยะห่าง) ให้ดูเป็นธรรมชาติแต่ไม่แหลม
jitter_y = gy + np.random.uniform(-0.35 * step, 0.35 * step, size=gy.shape)
jitter_x = gx + np.random.uniform(-0.35 * step, 0.35 * step, size=gx.shape)

# ตรึงขอบรอบนอกไม่ให้บิดเบี้ยว
jitter_y[0, :] = 0
jitter_y[-1, :] = ny - 1
jitter_x[:, 0] = 0
jitter_x[:, -1] = nx - 1

pts_rc = np.column_stack((jitter_y.ravel(), jitter_x.ravel()))
z_vals = interp(pts_rc)

lons, lats = rasterio.transform.xy(transform, pts_rc[:, 0], pts_rc[:, 1])
x_pts = (np.array(lons) - params["west"]) * 100
y_pts = (np.array(lats) - params["south"]) * 111

# ฝังพิกัดยอดเขาจริงลงไปเป็นจุดยอดของสามเหลี่ยม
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
tri_z = z_vals[triang.triangles].mean(axis=1)

# 3. ตั้งค่าการเรนเดอร์ 3300 x 1350 (22:9)
DPI = 150
W, H = 22 * DPI, 9 * DPI
fig = plt.figure(figsize=(22, 9), dpi=DPI, facecolor="#000000")
ax = fig.add_subplot(111, projection="3d", facecolor="#000000")
plt.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
ax.set_axis_off()
ax.grid(False)

# ไล่สีและจางฐานด้านล่างให้ละมุนตา
cmap_colors = ["#0369a1", "#0ea5e9", "#38bdf8", "#bae6fd", "#fde047", "#f59e0b"]
custom_cmap = mcolors.LinearSegmentedColormap.from_list(
    "everest_soft", cmap_colors
)
norm = mcolors.Normalize(vmin=5400, vmax=8849)
edge_colors = custom_cmap(norm(tri_z))
# ไล่ความโปร่งใสให้ฐานล่างจางนุ่มนวล และสว่างชัดตรงสันเขา
edge_colors[:, 3] = np.clip(((tri_z - 5000) / 3850) ** 1.2, 0.12, 0.95)

ax.plot_trisurf(
    triang,
    z_vals,
    color=(0, 0, 0, 0),
    edgecolors=edge_colors,
    linewidth=0.65,  # เส้นเรียวบาง ดูนุ่มนวลขึ้น
    antialiased=True,
    shade=False,
)

# 4. ตั้งมุมกล้อง
ax.set_box_aspect((2.6, 1.8, 1.45))
ax.view_init(elev=4, azim=-118)
ax.set_xlim(2.5, 16.5)
ax.set_ylim(2.0, 19.5)
ax.set_zlim(4800, 9300)

fig.canvas.draw()
scale_y_map = {}
for m in range(5000, 9500, 1000):
  x2d, y2d, _ = proj3d.proj_transform(9.5, 10.5, m, ax.get_proj())
  _, py_disp = ax.transData.transform((x2d, y2d))
  scale_y_map[m] = int(H - py_disp)

raw_mesh_path = os.path.join(out_dir, "temp_mesh_v9.png")
plt.savefig(raw_mesh_path, dpi=DPI, facecolor="#000000")

# 5. วาดเลเยอร์ป้ายชื่อในพิกัด 3D
for coll in list(ax.collections):
  coll.remove()

for name, h_str, lon, lat, h_val, is_main in peaks_gps:
  x3d = (lon - params["west"]) * 100
  y3d = (lat - params["south"]) * 111
  stem_top = h_val + (320 if is_main else 260)

  line_col = "#facc15" if is_main else "#7dd3fc"
  title_col = "#fef08a" if is_main else "#f8fafc"
  f_size = 13 if is_main else 10.5
  f_weight = "bold" if is_main else "normal"

  ax.scatter([x3d], [y3d], [h_val], color=line_col, s=22, zorder=10)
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
      stem_top + 60,
      f"{name}\n{h_str}",
      color=title_col,
      fontsize=f_size,
      fontweight=f_weight,
      ha="center",
      va="bottom",
      family="sans-serif",
  )

raw_labels_path = os.path.join(out_dir, "temp_labels_v9.png")
plt.savefig(raw_labels_path, dpi=DPI, transparent=True)
plt.close()

# 6. รวมเลเยอร์และเพิ่ม Glow นุ่มๆ
lines_sharp = Image.open(raw_mesh_path).convert("RGB")
labels_layer = Image.open(raw_labels_path).convert("RGBA")

glow_layer = lines_sharp.filter(ImageFilter.GaussianBlur(radius=7))
glow_layer = ImageEnhance.Brightness(glow_layer).enhance(0.50)

bg_canvas = Image.new("RGB", lines_sharp.size, (11, 17, 32))
composed = ImageChops.add(bg_canvas, glow_layer)
composed = ImageChops.add(composed, lines_sharp)

# วาด Minimal Scale ด้านซ้าย
scale_overlay = Image.new("RGBA", composed.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(scale_overlay)
try:
  font_scale = ImageFont.truetype("arial.ttf", 23)
except:
  font_scale = ImageFont.load_default()

ruler_x = 175
draw.line(
    [(ruler_x, scale_y_map[9000]), (ruler_x, scale_y_map[5000])],
    fill=(148, 163, 184, 80),
    width=2,
)

for m, py in scale_y_map.items():
  if 40 <= py <= H - 40:
    draw.line(
        [(ruler_x - 14, py), (ruler_x, py)], fill=(203, 213, 225, 180), width=2
    )
    draw.line([(ruler_x + 20, py), (W - 80, py)], fill=(148, 163, 184, 18), width=1)
    draw.text(
        (ruler_x - 28, py),
        f"{m:,}m",
        fill=(148, 163, 184, 220),
        font=font_scale,
        anchor="rm",
    )

final_img = Image.alpha_composite(composed.convert("RGBA"), scale_overlay)
final_img = Image.alpha_composite(final_img, labels_layer).convert("RGB")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
final_path = os.path.join(out_dir, f"everest_v4_{timestamp}.png")
final_img.save(final_path)

for p in [raw_mesh_path, raw_labels_path]:
  if os.path.exists(p):
    os.remove(p)

print(f"Success! Saved to: {final_path}")
