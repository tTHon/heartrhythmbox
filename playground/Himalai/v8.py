from datetime import datetime
import os
from bmi_topography import Topography
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import rasterio
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d

# 1. โหลดข้อมูลความสูงจริง
out_dir = os.path.dirname(os.path.abspath(__file__))
params = Topography.DEFAULT.copy()
params.update({
    "dem_type": "SRTMGL1",
    "south": 27.84,
    "north": 28.04,
    "west": 86.78,
    "east": 87.02,
    "cache_dir": out_dir,
})
tif_path = Topography(**params).fetch()

with rasterio.open(tif_path) as src:
  elev = src.read(1).astype(float)
  transform = src.transform

# เกลี่ยผิวภูเขาให้นุ่มนวลพลิ้วไหว (ลบคลื่นหยักเล็กๆ ออกให้หมด)
elev_smooth = gaussian_filter(elev, sigma=4.5)
ny, nx = elev_smooth.shape

interp = RegularGridInterpolator(
    (np.arange(ny), np.arange(nx)),
    elev_smooth,
    bounds_error=False,
    fill_value=None,
)

# 2. สร้างตารางพิกัดโค้งมนที่เป็นระเบียบ (Curvilinear Contour Grid - ไม่สุ่มมั่ว)
# ใช้เส้นตัดตามแนวขวางและแนวยาวของภูเขา ทำให้เส้นโค้งขนานกันสวยงามเหมือนผ้าไหม
n_lines_y = 26  # จำนวนเส้นตามแนวลึก
n_lines_x = 34  # จำนวนเส้นตามแนวกว้าง
pts_per_line = 120  # ความละเอียดจุดต่อเส้น (ทำให้เส้นโค้งเนียนกริบ)

r_grid = np.linspace(15, ny - 15, n_lines_y)
c_grid = np.linspace(15, nx - 15, n_lines_x)
r_dense = np.linspace(15, ny - 15, pts_per_line)
c_dense = np.linspace(15, nx - 15, pts_per_line)

# แปลง Index เป็นพิกัดโลก (X, Y)
lons_base, _ = rasterio.transform.xy(transform, np.zeros(nx), np.arange(nx))
_, lats_base = rasterio.transform.xy(transform, np.arange(ny), np.zeros(ny))
x_axis_world = (np.array(lons_base) - params["west"]) * 100
y_axis_world = (np.array(lats_base) - params["south"]) * 111

interp_x = RegularGridInterpolator((np.arange(nx),), x_axis_world)
interp_y = RegularGridInterpolator((np.arange(ny),), y_axis_world)

# 3. ตั้งค่าการเรนเดอร์ 3300 x 1350 (22:9)
DPI = 150
W, H = 22 * DPI, 9 * DPI
fig = plt.figure(figsize=(22, 9), dpi=DPI, facecolor="#000000")
ax = fig.add_subplot(111, projection="3d", facecolor="#000000")
plt.subplots_adjust(left=-0.22, right=1.22, top=1.25, bottom=-0.25)
ax.set_axis_off()
ax.grid(False)
ax.set_proj_type("ortho")

ax.set_box_aspect((3.2, 1.6, 1.35))
ax.view_init(elev=5, azim=-98)
ax.set_xlim(4.0, 20.0)
ax.set_ylim(3.0, 18.0)
ax.set_zlim(5000, 9100)
fig.canvas.draw()

cmap_colors = ["#0284c7", "#38bdf8", "#7dd3fc", "#e0f2fe", "#fde68a", "#f59e0b"]
custom_cmap = mcolors.LinearSegmentedColormap.from_list(
    "silky_grid", cmap_colors
)
norm = mcolors.Normalize(vmin=5400, vmax=8849)

all_2d_pts = []


# ฟังก์ชันวาดเส้นโค้งทีละเส้น พร้อมไล่สีตามความสูงและเฟดขอบให้นุ่มนวล
def draw_smooth_line(r_arr, c_arr, lw=0.65, alpha_scale=1.0):
  z_arr = interp(np.column_stack((r_arr, c_arr)))
  x_arr = interp_x(c_arr[:, None])
  y_arr = interp_y(r_arr[:, None])

  # แปลงเป็นพิกัด 2D เพื่อเก็บไปทำเส้นขอบสันเขา
  x2d, y2d, _ = proj3d.proj_transform(x_arr, y_arr, z_arr, ax.get_proj())
  disp = ax.transData.transform(np.column_stack((x2d, y2d)))
  all_2d_pts.append(np.column_stack((disp[:, 0], H - disp[:, 1], z_arr)))

  # แบ่งวาดทีละช่วงสั้นๆ เพื่อไล่สีตามความสูง (น้ำเงิน -> ฟ้า -> ทอง)
  for k in range(len(x_arr) - 1):
    z_mid = (z_arr[k] + z_arr[k + 1]) / 2.0
    if z_mid < 5100:
      continue
    col = custom_cmap(norm(z_mid))
    # เฟดปลายเส้นทั้งสองด้านให้จางหายไป ไม่ตัดขอบแข็ง
    edge_fade = np.sin((k / (len(x_arr) - 1)) * np.pi) ** 0.5
    alpha = float(
        np.clip(((z_mid - 5000) / 3850) ** 1.1 * 0.72 * edge_fade * alpha_scale, 0.04, 0.85)
    )
    ax.plot(
        x_arr[k : k + 2],
        y_arr[k : k + 2],
        z_arr[k : k + 2],
        color=col[:3],
        alpha=alpha,
        linewidth=lw,
    )


# วาดเส้นตามแนวนอน (พาดจากซ้ายไปขวาของเทือกเขา)
for r_val in r_grid:
  draw_smooth_line(np.full_like(c_dense, r_val), c_dense, lw=0.72, alpha_scale=1.1)

# วาดเส้นตามแนวตัดขวาง (สร้างตารางสี่เหลี่ยมโค้งมนที่นุ่มนวล)
for c_val in c_grid:
  draw_smooth_line(r_dense, np.full_like(r_dense, c_val), lw=0.55, alpha_scale=0.75)

scale_y_map = {}
for m in range(5000, 9500, 1000):
  x2d, y2d, _ = proj3d.proj_transform(12.0, 10.5, m, ax.get_proj())
  _, py_disp = ax.transData.transform((x2d, y2d))
  scale_y_map[m] = int(H - py_disp)

raw_mesh_path = os.path.join(out_dir, "temp_grid_v19.png")
plt.savefig(raw_mesh_path, dpi=DPI, facecolor="#000000")

# 4. วาดเลเยอร์ป้ายชื่อยอดเขาจริง
for line in list(ax.lines):
  line.remove()

peaks_gps = [
    ("Ama Dablam", "6,812 m", 86.8614, 27.8619, 6812, False),
    ("Pumori", "7,161 m", 86.8281, 28.0147, 7161, False),
    ("Mount Everest", "8,849 m", 86.9250, 27.9881, 8849, True),
    ("Lhotse", "8,516 m", 86.9336, 27.9617, 8516, False),
    ("Nuptse", "7,861 m", 86.8886, 27.9664, 7861, False),
    ("Changtse", "7,543 m", 86.9167, 28.0247, 7543, False),
]

label_lift = {
    "Ama Dablam": 280,
    "Pumori": 260,
    "Mount Everest": 320,
    "Lhotse": 260,
    "Nuptse": 260,
    "Changtse": 260,
}

for name, h_str, lon, lat, h_val, is_main in peaks_gps:
  x3d = (lon - params["west"]) * 100
  y3d = (lat - params["south"]) * 111
  txt_z = h_val + label_lift[name]

  f_size = 12.5 if is_main else 10.5
  ax.text(
      x3d,
      y3d,
      txt_z,
      f"{name}\n{h_str}",
      color="#f8fafc",
      fontsize=f_size,
      fontweight="normal",
      ha="center",
      va="bottom",
      family="sans-serif",
  )

raw_labels_path = os.path.join(out_dir, "temp_labels_v19.png")
plt.savefig(raw_labels_path, dpi=DPI, transparent=True)
plt.close()

# 5. สร้างเส้นขอบสันเขาเรืองแสงด้านบนสุด (Smooth Skyline Rim) ที่เนียนตาไม่หยักมั่ว
pts_2d_all = np.vstack(all_2d_pts)
# กรองเฉพาะจุดที่อยู่ในขอบเขตของตัวภูเขาจริงๆ ไม่ให้ลอยออกนอกเฟรม
valid_mask = (pts_2d_all[:, 0] >= 480) & (pts_2d_all[:, 0] <= W - 260)
pts_2d_valid = pts_2d_all[valid_mask]

sil_overlay = Image.new("RGB", (W, H), (0, 0, 0))
s_draw = ImageDraw.Draw(sil_overlay)

bin_step = 12
sil_x, sil_y, sil_z = [], [], []
for bx in range(480, W - 260, bin_step):
  in_bin = (pts_2d_valid[:, 0] >= bx) & (pts_2d_valid[:, 0] < bx + bin_step)
  if np.any(in_bin):
    min_idx = np.argmin(pts_2d_valid[in_bin, 1])
    best = pts_2d_valid[in_bin][min_idx]
    sil_x.append(best[0])
    sil_y.append(best[1])
    sil_z.append(best[2])

if len(sil_x) > 10:
  # ใช้ Gaussian Filter 1D เกลี่ยแนวเส้นขอบสันเขาให้โค้งเนียนตามธรรมชาติ (ไม่หยักฟันปลา)
  sil_y_smooth = gaussian_filter1d(np.array(sil_y), sigma=2.2)
  sil_z_smooth = gaussian_filter1d(np.array(sil_z), sigma=2.2)

  for k in range(len(sil_x) - 1):
    # เฟดปลายซ้ายและขวาของเส้นขอบฟ้าให้กลืนหายไปอย่างนุ่มนวล
    progress = k / (len(sil_x) - 1)
    fade = np.sin(progress * np.pi) ** 0.4
    if sil_z_smooth[k] > 8200:
      col_s = (int(253 * fade), int(230 * fade), int(138 * fade))
    else:
      col_s = (int(140 * fade), int(215 * fade), int(250 * fade))
    s_draw.line(
        [(sil_x[k], sil_y_smooth[k]), (sil_x[k + 1], sil_y_smooth[k + 1])],
        fill=col_s,
        width=2,
    )

# 6. รวมเลเยอร์ + แสง Glow นุ่มฟุ้ง + สเกลความสูงด้านซ้าย
lines_sharp = Image.open(raw_mesh_path).convert("RGB")
lines_combined = ImageChops.add(lines_sharp, sil_overlay)
labels_layer = Image.open(raw_labels_path).convert("RGBA")

glow_wide = lines_combined.filter(ImageFilter.GaussianBlur(radius=14))
glow_wide = ImageEnhance.Brightness(glow_wide).enhance(0.60)

glow_tight = lines_combined.filter(ImageFilter.GaussianBlur(radius=4))
glow_tight = ImageEnhance.Brightness(glow_tight).enhance(0.50)

bg_canvas = Image.new("RGB", lines_sharp.size, (16, 24, 39))
composed = ImageChops.add(bg_canvas, glow_wide)
composed = ImageChops.add(composed, glow_tight)
composed = ImageChops.add(composed, lines_combined)

scale_overlay = Image.new("RGBA", composed.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(scale_overlay)
try:
  font_scale = ImageFont.truetype("arial.ttf", 21)
except:
  font_scale = ImageFont.load_default()

ruler_x = 215
y_top = max(35, scale_y_map[9000] - 90)
y_bot = min(H - 35, scale_y_map[5000] + 80)

for xg in range(ruler_x + 420, W, 450):
  draw.line([(xg, 0), (xg, H)], fill=(255, 255, 255, 14), width=1)

draw.line(
    [(ruler_x, y_top), (ruler_x, y_bot)], fill=(203, 213, 225, 160), width=2
)

px_per_1000m = scale_y_map[5000] - scale_y_map[6000]
for m in range(4700, 9500, 100):
  py = int(scale_y_map[5000] - ((m - 5000) / 1000.0) * px_per_1000m)
  if 15 <= py <= H - 15:
    if m % 1000 == 0:
      draw.line(
          [(ruler_x - 24, py), (ruler_x, py)],
          fill=(241, 245, 249, 220),
          width=2,
      )
      draw.line([(ruler_x, py), (W, py)], fill=(255, 255, 255, 16), width=1)
      draw.text(
          (ruler_x - 36, py),
          f"{m}m",
          fill=(226, 232, 240, 225),
          font=font_scale,
          anchor="rm",
      )
    elif m % 500 == 0:
      draw.line(
          [(ruler_x - 16, py), (ruler_x, py)], fill=(203, 213, 225, 160), width=1
      )
    else:
      draw.line(
          [(ruler_x - 10, py), (ruler_x, py)], fill=(203, 213, 225, 110), width=1
      )

final_img = Image.alpha_composite(composed.convert("RGBA"), scale_overlay)
final_img = Image.alpha_composite(final_img, labels_layer).convert("RGB")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
final_path = os.path.join(out_dir, f"everest_v8_{timestamp}.png")
final_img.save(final_path)

for p in [raw_mesh_path, raw_labels_path]:
  if os.path.exists(p):
    os.remove(p)

print(f"Success! Saved to: {final_path}")
