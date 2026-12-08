from datetime import datetime
import os
from bmi_topography import Topography
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
import rasterio
from scipy.ndimage import gaussian_filter

# 1. โหลดข้อมูลความสูงจริงจาก Cache เดิม
out_dir = os.path.dirname(os.path.abspath(__file__))
params = Topography.DEFAULT.copy()
params.update({
    "dem_type": "SRTMGL1",
    "south": 27.85,
    "north": 28.04,
    "west": 86.80,
    "east": 86.98,
    "cache_dir": out_dir,
})
tif_path = Topography(**params).fetch()

with rasterio.open(tif_path) as src:
  elev = src.read(1).astype(float)
  transform = src.transform

# ทำให้ผิวภูเขานุ่มนวลกำลังดี
elev_smooth = gaussian_filter(elev, sigma=1.1)

ny, nx = elev_smooth.shape
cols, rows = np.meshgrid(np.arange(nx), np.arange(ny))
lons, lats = rasterio.transform.xy(transform, rows, cols)

X = ((np.array(lons) - params["west"]) * 100).reshape(ny, nx)
Y = ((np.array(lats) - params["south"]) * 111).reshape(ny, nx)
Z = elev_smooth

# 2. ตั้งค่า Figure 22:9 (2200 x 900 px) และขยายพื้นที่วาดให้เต็มเฟรม
W, H = 2200, 900
BG_COLOR = "#040a18"  # พื้นหลังน้ำเงินเข้มลึก ขับให้เส้นเรืองแสงเด่นขึ้น
fig = plt.figure(figsize=(22, 9), dpi=100, facecolor=BG_COLOR)
ax = fig.add_subplot(111, projection="3d", facecolor=BG_COLOR)

# ขยายขอบเขตแกนให้เต็มจอ ไม่เหลือขอบดำกว้างเกินไป
plt.subplots_adjust(left=-0.12, right=1.12, top=1.18, bottom=-0.18)
ax.set_axis_off()
ax.grid(False)

# 3. วาดโครงข่าย Mesh ไล่สี 3 เลเยอร์ (เพิ่มความสดและมิติเรืองแสง)
step = 4
Xs, Ys, Zs = X[::step, ::step], Y[::step, ::step], Z[::step, ::step]

# เลเยอร์ 1: ฐานล่าง (< 6,600m) สีน้ำเงินเข้ม-ฟ้าคราม
Z_low = np.where(Zs <= 6700, Zs, np.nan)
ax.plot_wireframe(Xs, Ys, Z_low, color="#0284c7", linewidth=0.85, alpha=0.45)

# เลเยอร์ 2: สันเขากลาง (6,600m - 8,050m) สีฟ้าสว่าง Cyan
Z_mid = np.where((Zs >= 6550) & (Zs <= 8150), Zs, np.nan)
ax.plot_wireframe(Xs, Ys, Z_mid, color="#38bdf8", linewidth=1.15, alpha=0.75)

# เลเยอร์ 3: ยอดเขาสูง (> 8,050m) สีทองอร่าม ("The Peak that Matters")
Z_high = np.where(Zs >= 8000, Zs, np.nan)
ax.plot_wireframe(Xs, Ys, Z_high, color="#facc15", linewidth=1.6, alpha=1.0)

# 4. ตั้งมุมกล้องและสัดส่วนความสูงให้เต็มกรอบ
ax.set_box_aspect((2.8, 1.9, 1.35))
ax.view_init(elev=7, azim=-112)
ax.set_xlim(3.5, 16.5)
ax.set_ylim(2.0, 19.5)
ax.set_zlim(4800, 9200)

# บังคับคำนวณ Matrix มุมกล้องก่อนแปลงพิกัด 3D -> 2D
fig.canvas.draw()


def gps_to_pixel(lon, lat, elev_m):
  x3d = (lon - params["west"]) * 100
  y3d = (lat - params["south"]) * 111
  x2d, y2d, _ = proj3d.proj_transform(x3d, y3d, elev_m, ax.get_proj())
  px, py = ax.transData.transform((x2d, y2d))
  return int(px), int(H - py)  # กลับแกน Y จาก Matplotlib เป็น Pillow


# คำนวณพิกัด Pixel จริงของยอดเขาแต่ละลูก
peaks_gps = [
    ("Ama Dablam", "6,812 m", 86.8614, 27.8619, 6812, False),
    ("Pumori", "7,161 m", 86.8281, 28.0147, 7161, False),
    ("Mount Everest", "8,849 m", 86.9250, 27.9881, 8849, True),
    ("Lhotse", "8,516 m", 86.9336, 27.9617, 8516, False),
    ("Nuptse", "7,861 m", 86.8886, 27.9664, 7861, False),
]
projected_labels = []
for name, h_str, lon, lat, h_val, is_main in peaks_gps:
  px, py = gps_to_pixel(lon, lat, h_val)
  projected_labels.append((name, h_str, px, py, is_main))

# คำนวณระดับความสูง Y ของสเกล 5000m - 9000m จากพิกัดกลางเทือกเขาจริง
scale_y_map = {}
for m in range(4800, 9200, 100):
  _, py = gps_to_pixel(86.90, 27.95, m)
  scale_y_map[m] = py

raw_path = os.path.join(out_dir, "temp_mpl_v5.png")
plt.savefig(raw_path, dpi=100, facecolor=BG_COLOR)
plt.close()

# 5. เพิ่มเอฟเฟกต์ Glow 2 ชั้น (นุ่ม + คม) ให้สีสดและเรืองแสงสวย
base_img = Image.open(raw_path).convert("RGB")
glow_soft = base_img.filter(ImageFilter.GaussianBlur(radius=10))
glow_sharp = base_img.filter(ImageFilter.GaussianBlur(radius=3))
glow_img = ImageChops.screen(base_img, glow_soft)
glow_img = ImageChops.screen(glow_img, glow_sharp)

overlay = Image.new("RGBA", glow_img.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(overlay)

try:
  font_scale = ImageFont.truetype("arial.ttf", 20)
  font_peak = ImageFont.truetype("arialbd.ttf", 22)
  font_sub = ImageFont.truetype("arial.ttf", 19)
except:
  font_scale = font_peak = font_sub = ImageFont.load_default()

# วาดเส้นตารางพื้นหลังจางๆ
for xg in range(360, W, 360):
  draw.line([(xg, 0), (xg, H)], fill=(148, 163, 184, 18), width=1)

# วาดไม้บรรทัดสเกลความสูงด้านซ้าย (ตรงกับระดับยอดเขาจริง 100%)
ruler_x = 135
y_top = max(40, scale_y_map[9000] - 25)
y_bot = min(H - 40, scale_y_map[5000] + 25)
draw.line(
    [(ruler_x, y_top), (ruler_x, y_bot)], fill=(226, 232, 240, 180), width=2
)

for m, py in scale_y_map.items():
  if 35 <= py <= H - 35:
    if m % 1000 == 0:
      draw.line(
          [(ruler_x - 22, py), (ruler_x, py)],
          fill=(248, 250, 252, 230),
          width=2,
      )
      draw.line([(ruler_x, py), (W, py)], fill=(148, 163, 184, 22), width=1)
      draw.text(
          (ruler_x - 98, py - 11),
          f"{m}m",
          fill=(226, 232, 240, 235),
          font=font_scale,
      )
    elif m % 500 == 0:
      draw.line(
          [(ruler_x - 14, py), (ruler_x, py)],
          fill=(226, 232, 240, 160),
          width=1,
      )
    else:
      draw.line(
          [(ruler_x - 8, py), (ruler_x, py)], fill=(226, 232, 240, 110), width=1
      )

# วาดป้ายชื่อพร้อมเส้นชี้เล็กๆ (Leader Line) ล็อกติดยอดเขาจริง
for name, h_str, px, py, is_main in projected_labels:
  offset_y = 58 if is_main else 48
  label_y = py - offset_y

  # วาดเส้นชี้จางๆ จากยอดเขาขึ้นไปหาตัวหนังสือ + จุดกลมเล็กๆ ตรงยอด
  line_col = (250, 204, 21, 180) if is_main else (125, 211, 252, 150)
  draw.line([(px, py - 4), (px, label_y + 22)], fill=line_col, width=1)
  draw.ellipse([(px - 3, py - 3), (px + 3, py + 3)], fill=line_col)

  # วาดตัวหนังสือชื่อยอดเขาและความสูง
  title_col = (254, 240, 138, 255) if is_main else (248, 250, 252, 245)
  sub_col = (253, 224, 71, 220) if is_main else (186, 230, 253, 220)
  f_use = font_peak if is_main else font_sub

  draw.text((px, label_y - 12), name, fill=title_col, font=f_use, anchor="mm")
  draw.text((px, label_y + 12), h_str, fill=sub_col, font=font_sub, anchor="mm")

final_img = Image.alpha_composite(glow_img.convert("RGBA"), overlay).convert(
    "RGB"
)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
final_path = os.path.join(out_dir, f"everest_glow_v5_{timestamp}.png")
final_img.save(final_path)

if os.path.exists(raw_path):
  os.remove(raw_path)

print(f"Success! Saved to: {final_path}")
