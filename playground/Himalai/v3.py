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

elev_smooth = gaussian_filter(elev, sigma=0.4)
ny, nx = elev_smooth.shape

# 2. สร้างจุดสำหรับโครงข่ายสามเหลี่ยม
grad = generic_gradient_magnitude(elev_smooth, sobel)
grad_norm = (grad - grad.min()) / (grad.max() - grad.min())

np.random.seed(42)
prob = 0.002 + 0.025 * (grad_norm**1.2)
mask = np.random.rand(ny, nx) < prob
mask[::20, 0] = mask[::20, -1] = mask[0, ::20] = mask[-1, ::20] = True

rows, cols = np.where(mask)
z_vals = elev_smooth[rows, cols]

lons, lats = rasterio.transform.xy(transform, rows, cols)
x_pts = (np.array(lons) - params["west"]) * 100
y_pts = (np.array(lats) - params["south"]) * 111

# --- สำคัญ: บังคับฝังพิกัดยอดเขาจริงลงไปเป็นจุดยอด (Vertex) ใน Mesh โดยตรง ---
peaks_gps = [
    ("Ama Dablam", "6,812 m", 86.8614, 27.8619, 6812, False),
    ("Pumori", "7,161 m", 86.8281, 28.0147, 7161, False),
    ("Nuptse", "7,861 m", 86.8886, 27.9664, 7861, False),
    ("Mount Everest", "8,849 m", 86.9250, 27.9881, 8849, True),
    ("Lhotse", "8,516 m", 86.9336, 27.9617, 8516, False),
]

for _, _, lon, lat, h_val, _ in peaks_gps:
  px_3d = (lon - params["west"]) * 100
  py_3d = (lat - params["south"]) * 111
  x_pts = np.append(x_pts, px_3d)
  y_pts = np.append(y_pts, py_3d)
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

# ไล่สีเส้นสามเหลี่ยม: น้ำเงิน -> ฟ้า -> ทองสว่างเฉพาะช่วงยอด 8,100m - 8,849m
cmap_colors = ["#0284c7", "#0ea5e9", "#38bdf8", "#bae6fd", "#fde047", "#f59e0b"]
custom_cmap = mcolors.LinearSegmentedColormap.from_list(
    "everest_exact", cmap_colors
)
norm = mcolors.Normalize(vmin=5300, vmax=8849)
edge_colors = custom_cmap(norm(tri_z))
edge_colors[:, 3] = np.clip((tri_z - 4900) / 3950, 0.30, 1.0)

ax.plot_trisurf(
    triang,
    z_vals,
    color=(0, 0, 0, 0),
    edgecolors=edge_colors,
    linewidth=0.75,
    antialiased=True,
    shade=False,
)

# 4. ตั้งมุมกล้องจากทิศตะวันตกเฉียงใต้ (azim=-118) เพื่อให้ Everest และ Lhotse แยกกันชัดเจน
ax.set_box_aspect((2.6, 1.8, 1.45))  # เพิ่มสัดส่วนความสูงให้ยอดพุ่งเด่น
ax.view_init(elev=4, azim=-118)
ax.set_xlim(2.5, 16.5)
ax.set_ylim(2.0, 19.5)
ax.set_zlim(4800, 9300)

# คำนวณระดับความสูง Y ของสเกล 5000m - 9000m
fig.canvas.draw()
scale_y_map = {}
for m in range(5000, 9500, 1000):
  x2d, y2d, _ = proj3d.proj_transform(9.5, 10.5, m, ax.get_proj())
  _, py_disp = ax.transData.transform((x2d, y2d))
  scale_y_map[m] = int(H - py_disp)

raw_mesh_path = os.path.join(out_dir, "temp_mesh_v8.png")
plt.savefig(raw_mesh_path, dpi=DPI, facecolor="#000000")

# 5. วาดเลเยอร์ป้ายชื่อในพิกัด 3D โดยตรง (รับประกันความแม่นยำ 100% ไม่คลาดเคลื่อน)
# เปลี่ยนจาก ax.collections.clear() เป็นบรรทัดนี้:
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

  # วาดจุดบนยอดเขาจริง + เส้นชี้แนวตั้งขึ้นไปหาป้ายชื่อ
  ax.scatter([x3d], [y3d], [h_val], color=line_col, s=22, zorder=10)
  ax.plot(
      [x3d, x3d],
      [y3d, y3d],
      [h_val, stem_top],
      color=line_col,
      linewidth=1.1,
      alpha=0.85,
  )

  # วางตัวหนังสือเหนือปลายเส้นชี้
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

raw_labels_path = os.path.join(out_dir, "temp_labels_v8.png")
plt.savefig(raw_labels_path, dpi=DPI, transparent=True)
plt.close()

# 6. รวมเลเยอร์: พื้นหลังกรมท่าเข้ม + แสง Glow + เส้นสามเหลี่ยมคม + ป้ายชื่อ + สเกลด้านซ้าย
lines_sharp = Image.open(raw_mesh_path).convert("RGB")
labels_layer = Image.open(raw_labels_path).convert("RGBA")

glow_layer = lines_sharp.filter(ImageFilter.GaussianBlur(radius=6))
glow_layer = ImageEnhance.Brightness(glow_layer).enhance(0.45)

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

# ซ้อนป้ายชื่อ 3D และสเกลลงบนภาพ
final_img = Image.alpha_composite(composed.convert("RGBA"), scale_overlay)
final_img = Image.alpha_composite(final_img, labels_layer).convert("RGB")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
final_path = os.path.join(out_dir, f"everestv3_{timestamp}.png")
final_img.save(final_path)

for p in [raw_mesh_path, raw_labels_path]:
  if os.path.exists(p):
    os.remove(p)

print(f"Success! Saved to: {final_path}")
