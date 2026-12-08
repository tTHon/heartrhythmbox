from datetime import datetime
import os
from bmi_topography import Topography
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyvista as pv
import rasterio
from scipy.ndimage import generic_gradient_magnitude, sobel

# 1. โหลดข้อมูลความสูงจริง
out_dir = os.path.dirname(os.path.abspath(__file__))
params = Topography.DEFAULT.copy()
params.update({
    "dem_type": "SRTMGL1",
    "south": 27.84,
    "north": 28.05,
    "west": 86.78,
    "east": 87.02,
    "cache_dir": out_dir,
})
tif_path = Topography(**params).fetch()

with rasterio.open(tif_path) as src:
  elev = src.read(1).astype(float)
  transform = src.transform

# 2. สร้าง Adaptive Point Cloud (ให้สันเขามีสามเหลี่ยมถี่ พื้นที่ลาดโปร่งตา)
ny, nx = elev.shape
grad = generic_gradient_magnitude(elev, sobel)
grad_norm = (grad - grad.min()) / (grad.max() - grad.min())

np.random.seed(42)
prob = 0.004 + 0.09 * (grad_norm**1.6)  # ลดความถี่พื้นที่ราบให้ตาข่ายโปร่งขึ้น
mask = np.random.rand(ny, nx) < prob
mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = True

rows, cols = np.where(mask)
z_vals = elev[rows, cols]
lons, lats = rasterio.transform.xy(transform, rows, cols)
lons, lats = np.array(lons), np.array(lats)

# ตัวแปรควบคุมความสูง (ปรับตรงนี้จุดเดียว สเกลซ้ายมือจะขยับตามอัตโนมัติ)
Z_EXAGGERATION = 2.4
BASE_ELEV = 4800


def geo_to_xyz(lon, lat, z):
  x = (lon - params["west"]) * 100000
  y = (lat - params["south"]) * 111000
  z_scaled = (z - BASE_ELEV) * Z_EXAGGERATION
  return np.column_stack((x, y, z_scaled))


points = geo_to_xyz(lons, lats, z_vals)
cloud = pv.PolyData(points)
mesh = cloud.delaunay_2d()
mesh["Elevation"] = z_vals

# 3. ตั้งค่าการเรนเดอร์ 22:9 (2200 x 900)
W, H = 2200, 900
BG_COLOR = "#151e30"
plotter = pv.Plotter(window_size=[W, H], off_screen=True)
plotter.set_background(BG_COLOR)

# ชั้นที่ 1: พื้นผิวทึบสีเดียวกับพื้นหลัง เพื่อบังเส้น Mesh ด้านหลังไม่ให้ตีกันยุ่ง
plotter.add_mesh(mesh, color=BG_COLOR, lighting=False)

# ชั้นที่ 2: เส้นโครงข่ายสามเหลี่ยม (ไล่สีฟ้า -> ทองตรงยอด 8,000m+)
plotter.add_mesh(
    mesh,
    style="wireframe",
    scalars="Elevation",
    cmap=["#0ea5e9", "#38bdf8", "#bae6fd", "#fef08a", "#f59e0b"],
    clim=[5500, 8849],
    line_width=1.2,
    opacity=0.9,
    show_scalar_bar=False,
)

# ชั้นที่ 3: เส้นสันเขาเรืองแสง
sil = mesh.extract_feature_edges(feature_angle=22, boundary_edges=False)
plotter.add_mesh(sil, color="#e0f2fe", line_width=2.5, opacity=0.65)

# 4. ปักหมุดชื่อยอดเขา (ขยับป้ายขึ้นเหนือยอดเล็กน้อยไม่ให้ทับเส้น)
peaks = [
    ("Mount Everest\n8,849 m", 86.9250, 27.9881, 8849),
    ("Lhotse\n8,516 m", 86.9336, 27.9617, 8516),
    ("Nuptse\n7,861 m", 86.8886, 27.9664, 7861),
    ("Changtse\n7,543 m", 86.9167, 28.0247, 7543),
    ("Pumori\n7,161 m", 86.8281, 28.0147, 7161),
    ("Ama Dablam\n6,812 m", 86.8614, 27.8619, 6812),
]

label_pts = [
    geo_to_xyz(np.array([lon]), np.array([lat]), np.array([h + 250]))[0]
    for _, lon, lat, h in peaks
]
plotter.add_point_labels(
    np.array(label_pts),
    [p[0] for p in peaks],
    font_size=15,
    text_color="white",
    font_family="arial",
    point_size=0,
    shape=None,
    justification_horizontal="center",
)

# 5. จัดมุมกล้องด้านข้าง (มองจากทิศตะวันตกเฉียงใต้ ให้ยอดเรียงจากซ้ายไปขวาเต็มจอ)
center_pt = geo_to_xyz(np.array([86.90]), np.array([27.95]), np.array([6900]))[0]
plotter.camera.focal_point = center_pt
plotter.camera.position = (
    center_pt[0] - 32000,
    center_pt[1] - 18000,
    center_pt[2] + 1500,
)
plotter.camera.up = (0, 0, 1)
plotter.camera.parallel_projection = (
    True  # ใช้ Parallel Projection เพื่อให้สเกลความสูงซ้าย-ขวาเท่ากันเป๊ะ
)
plotter.camera.parallel_scale = 5800

raw_path = os.path.join(out_dir, "temp_render.png")
plotter.screenshot(raw_path)

# 6. วาดแกนสเกลความสูง (5000m - 9000m) และเส้นตารางพื้นหลังด้วย Pillow
img = Image.open(raw_path).convert("RGBA")
overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(overlay)

try:
  font = ImageFont.truetype("arial.ttf", 20)
except:
  font = ImageFont.load_default()


# คำนวณพิกัดแกน Y บนภาพ 2D จากความสูงจริง
def elev_to_pixel_y(elev_m):
  z_world = (elev_m - BASE_ELEV) * Z_EXAGGERATION
  # แปลงความต่างจากจุดศูนย์กลางกล้องเป็น Pixel
  rel_z = (z_world - center_pt[2]) / plotter.camera.parallel_scale
  return int((H / 2) - rel_z * (H / 2))


# วาดเส้นตารางแนวตั้งจางๆ
for x_grid in range(350, W, 380):
  draw.line([(x_grid, 0), (x_grid, H)], fill=(255, 255, 255, 18), width=1)

# วาดไม้บรรทัดและตัวเลขสเกลความสูงด้านซ้าย (ทุก 100m และตัวเลขทุก 1000m)
ruler_x = 130
draw.line([(ruler_x, 40), (ruler_x, H - 40)], fill=(255, 255, 255, 160), width=2)

for m in range(4800, 9300, 100):
  py = elev_to_pixel_y(m)
  if 30 <= py <= H - 30:
    if m % 1000 == 0:
      # ขีดยาว + ตัวเลข + เส้นตารางแนวนอนจางๆ
      draw.line(
          [(ruler_x - 22, py), (ruler_x, py)], fill=(255, 255, 255, 220), width=2
      )
      draw.line([(ruler_x, py), (W, py)], fill=(255, 255, 255, 20), width=1)
      draw.text(
          (ruler_x - 95, py - 11), f"{m}m", fill=(220, 230, 245, 230), font=font
      )
    elif m % 500 == 0:
      draw.line(
          [(ruler_x - 14, py), (ruler_x, py)], fill=(255, 255, 255, 160), width=1
      )
    else:
      draw.line(
          [(ruler_x - 8, py), (ruler_x, py)], fill=(255, 255, 255, 110), width=1
      )

final_img = Image.alpha_composite(img, overlay).convert("RGB")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
final_path = os.path.join(out_dir, f"everest_final_{timestamp}.png")
final_img.save(final_path)
if os.path.exists(raw_path):
  os.remove(raw_path)

print(f"Done! Saved to: {final_path}")
