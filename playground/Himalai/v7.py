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

# 2. สร้างจุดแบบ Multi-Scale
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

# เฟดขอบสี่เหลี่ยมรอบนอกให้กลืนไปกับพื้นหลัง
cx, cy = (x_pts.min() + x_pts.max()) / 2, (y_pts.min() + y_pts.max()) / 2
rx, ry = (x_pts.max() - x_pts.min()) / 2, (y_pts.max() - y_pts.min()) / 2
dist_norm = np.sqrt(((tri_x - cx) / rx) ** 2 + ((tri_y - cy) / ry) ** 2)
edge_fade = np.clip(1.25 - (dist_norm**1.8), 0.0, 1.0)

# 3. ตั้งค่าการเรนเดอร์ 3300 x 1350 (22:9) แบบ Orthographic (สเกล 1:1 ไม่เพี้ยน)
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

# หรี่ความสว่างของยอดเตี้ย (< 7,800m) ลง และเร่งความสว่างเฉพาะยอดสูง (> 8,000m)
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
ax.set_box_aspect((2.7, 1.9, 1.45))
ax.view_init(elev=5, azim=-148)
ax.set_xlim(2.5, 16.5)
ax.set_ylim(2.0, 19.5)
ax.set_zlim(4800, 9200)

fig.canvas.draw()
# คำนวณพิกัด Y ของสเกล 5,000m ถึง 9,000m และระดับเส้นประ 8,500m
scale_y_map = {}
for m in range(5000, 9500, 1000):
  x2d, y2d, _ = proj3d.proj_transform(9.5, 10.5, m, ax.get_proj())
  _, py_disp = ax.transData.transform((x2d, y2d))
  scale_y_map[m] = int(H - py_disp)

# หาพิกัด Y ของระดับ 8,500m และพิกัด X ของยอด Everest เพื่อกำหนดความยาวเส้นประ
x2d_8500, y2d_8500, _ = proj3d.proj_transform(9.5, 10.5, 8500, ax.get_proj())
_, py_8500_disp = ax.transData.transform((x2d_8500, y2d_8500))
y_8500 = int(H - py_8500_disp)

ev_x2d, _, _ = proj3d.proj_transform(
    (86.9250 - params["west"]) * 100,
    (27.9881 - params["south"]) * 111,
    8849,
    ax.get_proj(),
)
ev_px, _ = ax.transData.transform((ev_x2d, y2d_8500))
ev_px = int(ev_px)


raw_mesh_path = os.path.join(out_dir, "temp_mesh_v14.png")
plt.savefig(raw_mesh_path, dpi=DPI, facecolor="#000000")

# 5. วาดเลเยอร์ป้ายชื่อในพิกัด 3D (หรี่สีป้ายยอดเตี้ยให้จางลง เพื่อให้ป้าย Everest เด่นสุด)
for coll in list(ax.collections):
  coll.remove()

stem_offsets = {
    "Ama Dablam": 850,
    "Pumori": 360,
    "Nuptse": 460,
    "Mount Everest": 360,
    "Lhotse": 300,
}

for name, h_str, lon, lat, h_val, is_main in peaks_gps:
  x3d = (lon - params["west"]) * 100
  y3d = (lat - params["south"]) * 111
  stem_top = h_val + stem_offsets[name]

  is_high_peak = h_val >= 8000
  line_col = (
      "#facc15" if is_main else ("#bae6fd" if is_high_peak else "#475569")
  )
  title_col = (
      "#fef08a" if is_main else ("#e2e8f0" if is_high_peak else "#64748b")
  )
  f_size = 14.5 if is_main else (11 if is_high_peak else 9.5)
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

raw_labels_path = os.path.join(out_dir, "temp_labels_v14.png")
plt.savefig(raw_labels_path, dpi=DPI, transparent=True)
plt.close()

# 6. รวมเลเยอร์ + เพิ่มชั้นหมอกและเส้นบังยอดเตี้ย + แถบ Color Scale ชิดภูเขา
lines_sharp = Image.open(raw_mesh_path).convert("RGB")
labels_layer = Image.open(raw_labels_path).convert("RGBA")

glow_layer = lines_sharp.filter(ImageFilter.GaussianBlur(radius=8))
glow_layer = ImageEnhance.Brightness(glow_layer).enhance(0.50)

BG_RGB = (11, 17, 32)
bg_canvas = Image.new("RGB", lines_sharp.size, BG_RGB)
composed = ImageChops.add(bg_canvas, glow_layer)
composed = ImageChops.add(composed, lines_sharp)

# --- เพิ่มชั้นหมอก (Atmospheric Veil) และเส้น Scanlines บังยอดเตี้ย (< 7,800m) ---
veil_overlay = Image.new("RGBA", composed.size, (0, 0, 0, 0))
v_draw = ImageDraw.Draw(veil_overlay)

y_cutoff = scale_y_map[8000]  # เริ่มบังตั้งแต่ระดับเส้นประ 8,000m ลงไปพอดีเป๊ะ
y_bottom = scale_y_map[5000] + 150

# 1) ไล่ระดับหมอกสีพื้นหลังคลุมทับช่วงล่าง (บังยอดเตี้ยให้จมลงไปในความมืด)
for py in range(y_cutoff, min(H, y_bottom)):
  progress = (py - y_cutoff) / max(1, (y_bottom - y_cutoff))
  fog_alpha = int(np.clip((progress**0.85) * 185, 0, 185))
  v_draw.line([(0, py), (W, py)], fill=(*BG_RGB, fog_alpha), width=1)

# 2) วาดเส้นแนวนอนบางๆ (Scanlines / Mist Strata) พาดทับยอดเตี้ยช่วง 5,000m - 7,750m
for py in range(y_cutoff + 8, min(H - 60, y_bottom), 10):
  progress = (py - y_cutoff) / max(1, (y_bottom - y_cutoff))
  line_alpha = int(np.clip(np.sin(progress * np.pi) * 48, 8, 48))
  v_draw.line(
      [(640, py), (W - 350, py)], fill=(148, 163, 184, line_alpha), width=1
  )

composed = Image.alpha_composite(composed.convert("RGBA"), veil_overlay)

# --- วาดแถบ Color Scale ขยับเข้ามาใกล้ตัวภูเขามากขึ้น (bar_x = 580) ---
scale_overlay = Image.new("RGBA", composed.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(scale_overlay)
try:
  font_title = ImageFont.truetype("arialbd.ttf", 19)
  font_scale = ImageFont.truetype("arial.ttf", 20)
  font_ev_tag = ImageFont.truetype("arialbd.ttf", 21)
except:
  font_title = font_scale = font_ev_tag = ImageFont.load_default()

bar_x = 800
bar_w = 50
y_top = scale_y_map[9000]  # บนสุดของแถบสีอยู่ที่ 9,000m
y_bot = scale_y_map[5000]  # ล่างสุดอยู่ที่ 5,000m

draw.text(
    (bar_x + bar_w // 2, y_top - 45),
    "ELEVATION",
    fill=(148, 163, 184, 210),
    font=font_title,
    anchor="mm",
)

legend_cmap = mcolors.LinearSegmentedColormap.from_list(
    "legend_glow_match",
    [
        "#0c4a6e",  # 5,000m
        "#0284c7",  # 6,000m
        "#38bdf8",  # 7,000m
        "#e0f2fe",  # 7,800m
        "#ffffff",  # 8,300m
        "#fef08a",  # 8,650m
        "#facc15",  # 9,000m
    ],
)

for py in range(y_top, y_bot + 1):
  ratio = 1.0 - ((py - y_top) / max(1, (y_bot - y_top)))
  elev_here = 5000 + ratio * (9000 - 5000)
  rgba = legend_cmap(mcolors.Normalize(vmin=5000, vmax=9000)(elev_here))
  r, g, b = int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)
  draw.line([(bar_x, py), (bar_x + bar_w, py)], fill=(r, g, b, 245), width=1)

draw.rectangle(
    [(bar_x, y_top), (bar_x + bar_w, y_bot)],
    outline=(203, 213, 225, 130),
    width=1,
)

# ขีดบอกระดับทุก 1,000m ตั้งแต่ 5,000m ถึง 9,000m
for m in range(5000, 9500, 1000):
  py = scale_y_map[m]
  draw.line(
      [(bar_x - 8, py), (bar_x, py)], fill=(203, 213, 225, 180), width=2
  )
  draw.text(
      (bar_x - 16, py),
      f"{m:,}m",
      fill=(148, 163, 184, 215),
      font=font_scale,
      anchor="rm",
  )

# 2. วาดเส้นประสีทองที่ระดับ 8,000m (Eight-Thousander / Death Zone Threshold)
y_8000 = scale_y_map[8000]
draw.line(
    [(bar_x - 10, y_8000), (bar_x + bar_w, y_8000)],
    fill=(250, 204, 21, 255),
    width=2,
)
for dx in range(bar_x + bar_w + 12, W-350 , 18):
  draw.line([(dx, y_8000), (dx + 9, y_8000)], fill=(250, 204, 21, 115), width=2)

draw.text(
    (bar_x - 16, y_8000),
    "8,000m",
    fill=(250, 204, 21, 245),
    font=font_ev_tag,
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
