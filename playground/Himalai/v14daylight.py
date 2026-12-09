from datetime import datetime
import os
from bmi_topography import Topography
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rasterio
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, generic_gradient_magnitude, sobel

# ==============================================================================
# HIMALAYAN DAYLIGHT THEME (ท้องฟ้าสีน้ำเงินสด + ภูเขาน้ำตาล -> คราม -> ขาว)
# ==============================================================================
BG_SKY_RGB = (11, 97, 196)  # สีท้องฟ้าหิมาลัย (#0B61C4)
ACCENT_RGB = (255, 255, 255)  # สีขาวบริสุทธิ์สำหรับเส้น 8,000m และ Mount Everest

# 1. โหลดข้อมูลพิกัดแนวกว้าง (วางตำแหน่งให้ Everest อยู่ช่วงกึ่งกลางภาพ)
out_dir = os.path.dirname(os.path.abspath(__file__))
params = Topography.DEFAULT.copy()
params.update({
    "dem_type": "SRTMGL1",
    "south": 27.80,
    "north": 28.12,
    "west": 86.30,
    "east": 87.42,
    "cache_dir": out_dir,
})
print("Fetching panoramic Himalayas elevation data...")
tif_path = Topography(**params).fetch()

with rasterio.open(tif_path) as src:
  elev = src.read(1).astype(float)
  transform = src.transform

elev_smooth = gaussian_filter(elev, sigma=2.8)
ny, nx = elev_smooth.shape

interp = RegularGridInterpolator(
    (np.arange(ny), np.arange(nx)),
    elev_smooth,
    bounds_error=False,
    fill_value=None,
)

# 2. สร้างจุดโครงข่ายความละเอียดสูง
np.random.seed(42)
step_base = 5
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
high_mask = (elev_smooth > 6500) & (
    np.random.rand(ny, nx) < (0.009 * grad_norm)
)
pts_ridge = np.column_stack(np.where(high_mask))

pts_rc = np.vstack((pts_base, pts_ridge))
z_vals = interp(pts_rc)

lons, lats = rasterio.transform.xy(transform, pts_rc[:, 0], pts_rc[:, 1])
x_pts = (np.array(lons) - params["west"]) * 100
y_pts = (np.array(lats) - params["south"]) * 111

# ยอดเขาสำคัญเรียงจากซ้าย (ตะวันตก) -> ขวา (ตะวันออก)
peaks_gps = [
    ("Gaurishankar", "7,134 m", 86.3358, 27.9533, 7134, False),
    ("Menlungtse", "7,181 m", 86.4292, 27.9719, 7181, False),
    ("Cho Oyu", "8,188 m", 86.6608, 28.0942, 8188, False),
    ("Gyachung Kang", "7,952 m", 86.7422, 28.0981, 7952, False),
    ("Pumori", "7,161 m", 86.8281, 28.0147, 7161, False),
    ("Nuptse", "7,861 m", 86.8886, 27.9664, 7861, False),
    ("Mount Everest", "8,849 m", 86.9250, 27.9881, 8849, True),
    ("Lhotse", "8,516 m", 86.9336, 27.9617, 8516, False),
    ("Ama Dablam", "6,812 m", 86.8614, 27.8619, 6812, False),
    ("Makalu", "8,485 m", 87.0886, 27.8897, 8485, False),
    ("Chomo Lonzo", "7,804 m", 87.1053, 27.9472, 7804, False),
]

peak_exact_coords = {}
search_radius = 22

for name, _, lon, lat, h_val, _ in peaks_gps:
  lon_c = np.clip(lon, params["west"] + 0.01, params["east"] - 0.01)
  lat_c = np.clip(lat, params["south"] + 0.01, params["north"] - 0.01)

  c_center = int(
      round(
          (lon_c - params["west"])
          / (params["east"] - params["west"])
          * (nx - 1)
      )
  )
  r_center = int(
      round(
          (params["north"] - lat_c)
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

# เฟดเฉพาะขอบหน้า-หลัง (แกน Y) ไม่เฟดซ้าย-ขวา เพื่อให้ภูเขาวิ่งเต็มขอบซ้ายไปขวา
cy = (y_pts.min() + y_pts.max()) / 2
ry = (y_pts.max() - y_pts.min()) / 2
y_fade = np.clip(1.25 - (np.abs(tri_y - cy) / ry) ** 2.2, 0.0, 1.0)

# 3. ตั้งค่าการเรนเดอร์ 51:11 (7650 x 1650 px) แบบโปร่งแสง (Transparent)
DPI = 150
W, H = 51 * DPI, 11 * DPI
fig = plt.figure(figsize=(51, 11), dpi=DPI)
fig.patch.set_alpha(0.0)
ax = fig.add_subplot(111, projection="3d")
ax.patch.set_alpha(0.0)

plt.subplots_adjust(left=-0.12, right=1.12, top=1.22, bottom=-0.22)
ax.set_axis_off()
ax.grid(False)
ax.set_proj_type("ortho")

# ไล่สีภูเขาตามธรรมชาติในภาพถ่าย: น้ำตาลดิน -> หน้าผาหินสีน้ำเงินคราม -> ยอดหิมะขาว
daylight_stops = [
    (0.00, "#6b533b"),  # 4,800m: น้ำตาลดินอบอุ่น (Khumbu Valley Earth)
    (0.30, "#4d3f3a"),  # 6,000m: น้ำตาลเข้มปนหินผา
    (0.56, "#22314d"),  # 7,100m: หน้าผาหินสีน้ำเงินครามเข้ม (Deep Indigo Rock)
    (0.75, "#4c78ad"),  # 7,850m: ร่องธารน้ำแข็งสีครามสว่าง
    (0.87, "#e6f2fc"),  # 8,350m: หิมะปกคลุมสันเขาสูง
    (1.00, "#ffffff"),  # 8,849m: ยอดหิมะขาวบริสุทธิ์
]
custom_cmap = mcolors.LinearSegmentedColormap.from_list(
    "daylight_cmap", daylight_stops
)

VMIN, VMAX = 4800, 8849
norm = mcolors.Normalize(vmin=VMIN, vmax=VMAX)

edge_colors = custom_cmap(norm(tri_z))
face_colors = custom_cmap(norm(tri_z))

# แยกเฉดเส้นโครงข่ายให้เข้มขึ้นเล็กน้อยเพื่อขับมิติเหลี่ยมหินและสันหิมะ
edge_tint = np.array(mcolors.to_rgb("#1c2536"))
edge_mix = np.interp(
    tri_z,
    (4800, 7000, 8000, 8849),
    (0.25, 0.20, 0.14, 0.08),
)
edge_colors[:, :3] = (
    edge_colors[:, :3] * (1.0 - edge_mix[:, None])
    + edge_tint[None, :] * edge_mix[:, None]
)

# ตั้งค่าความทึบแสงให้สีน้ำตาลและครามแน่นพอที่จะตัดกับท้องฟ้าสีน้ำเงินสด
# เพิ่มความทึบให้สีดินและหินแน่นทึบ ไม่ให้สีท้องฟ้าทะลุผ่านด้านล่าง
base_edge_alpha = np.where(
    tri_z < 7800,
    np.clip(np.maximum((tri_z - 4800) / 4050, 0) * 0.90, 0.55, 0.90),
    np.clip((tri_z - 7500) / 1350, 0.92, 1.0),
)
edge_colors[:, 3] = base_edge_alpha * y_fade

base_face_alpha = np.where(
    tri_z < 7800,
    np.clip(np.maximum((tri_z - 4800) / 4050, 0) * 0.95, 0.75, 0.98),
    np.clip(((tri_z - 7600) / 1250) * 0.98, 0.85, 1.0),
)
face_colors[:, 3] = base_face_alpha * y_fade


poly = ax.plot_trisurf(
    triang,
    z_vals,
    edgecolors=edge_colors,
    linewidth=0.68,
    antialiased=True,
    shade=False,
)
poly.set_facecolor(face_colors)

# 4. ตั้งมุมกล้อง
gx_max_world = (params["east"] - params["west"]) * 100
gy_max_world = (params["north"] - params["south"]) * 111

ax.set_box_aspect((28.0, 2.5, 4.2))
ax.view_init(elev=3, azim=-92)
ax.set_xlim(2.0, gx_max_world - 2.0)
ax.set_ylim(2.0, gy_max_world - 2.0)
ax.set_zlim(3000, 9300)

fig.canvas.draw()


def get_elev_pixel_y(elev_m):
  x2d, y2d, _ = proj3d.proj_transform(
      gx_max_world / 2.0, gy_max_world / 2.0, elev_m, ax.get_proj()
  )
  _, py_disp = ax.transData.transform((x2d, y2d))
  return int(H - py_disp)


y_9000_raw = get_elev_pixel_y(9000)
y_8000_raw = get_elev_pixel_y(8000)
y_7000_raw = get_elev_pixel_y(7000)
y_6000_raw = get_elev_pixel_y(6000)
y_5000_raw = get_elev_pixel_y(5000)
y_4000_raw = get_elev_pixel_y(4000)
y_3000_raw = get_elev_pixel_y(3000)

# เซฟแบบโปร่งแสง (transparent=True) เพื่อซ้อนทับบนท้องฟ้าสีน้ำเงินโดยไม่ขาวโพลน
raw_mesh_path = os.path.join(out_dir, "temp_mesh_daylight.png")
plt.savefig(raw_mesh_path, dpi=DPI, transparent=True)

# 5. คำนวณพิกัด Pixel 2D บนภาพดิบของยอดเขาแต่ละลูก
raw_peak_pixels = []
for name, h_str, lon, lat, h_val, is_main in peaks_gps:
  x3d, y3d, z_pos = peak_exact_coords[name]
  x2d, y2d, _ = proj3d.proj_transform(x3d, y3d, z_pos, ax.get_proj())
  px_disp, py_disp = ax.transData.transform((x2d, y2d))
  raw_peak_pixels.append((name, h_str, int(px_disp), int(H - py_disp), is_main))

plt.close()

# 6. รวมเลเยอร์ + ครอปขยายภูเขาให้เต็มเฟรม 51:11 + เส้น Grid และป้ายชื่อ
lines_rgba = Image.open(raw_mesh_path).convert("RGBA")

# ดึงช่อง Alpha (ช่องที่ 4) มาหาขอบเขตจริงของตัวภูเขา
alpha_channel = lines_rgba.getchannel("A")
bbox = alpha_channel.getbbox()

if bbox:
  bx1, by1, bx2, by2 = bbox
  crop_top = max(0, by1 - 240)
  crop_bot = min(H, by2)
  crop_left = bx1
  crop_right = min(W, bx2)

  lines_cropped = lines_rgba.crop((crop_left, crop_top, crop_right, crop_bot))
  lines_rgba = lines_cropped.resize((W, H), Image.Resampling.LANCZOS)

  scale_ratio_y = H / float(crop_bot - crop_top)

  def map_scaled_y(raw_y):
    return int((raw_y - crop_top) * scale_ratio_y)

else:

  def map_scaled_y(raw_y):
    return raw_y


y_9000 = map_scaled_y(y_9000_raw)
y_8000 = map_scaled_y(y_8000_raw)
y_7000 = map_scaled_y(y_7000_raw)
y_6000 = map_scaled_y(y_6000_raw)
y_5000 = map_scaled_y(y_5000_raw)
y_4000 = map_scaled_y(y_4000_raw)
y_3000 = map_scaled_y(y_3000_raw)

# 1. สร้างเลเยอร์เส้น Grid ด้านหลัง (อยู่ใต้ตัวภูเขา)
grid_back_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
draw_back = ImageDraw.Draw(grid_back_layer)

# 2. สร้างเลเยอร์ตัวอักษรด้านหน้า (อยู่เหนือตัวภูเขา)
text_front_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
draw_front = ImageDraw.Draw(text_front_layer)


def load_inter_font(size, bold=False):
  candidates = (
      (
          os.path.join(out_dir, "Inter-Bold.ttf"),
          "Inter-Bold.ttf",
          "Inter",
          "segoeui.ttf",
          "arialbd.ttf",
      )
      if bold
      else (
          os.path.join(out_dir, "Inter-Regular.ttf"),
          "Inter-Regular.ttf",
          "Inter",
          "segoeui.ttf",
          "arial.ttf",
      )
  )
  for f in candidates:
    try:
      return ImageFont.truetype(f, size)
    except OSError:
      continue
  return ImageFont.load_default()


font_scale = load_inter_font(56, bold=False)
font_ev_tag = load_inter_font(60, bold=True)

label_x = W - 450
line_start_x = 0
text_offset_y = 14

elev_levels = (
    (9000, y_9000),
    (8000, y_8000),
    (7000, y_7000),
    (6000, y_6000),
    (5000, y_5000),
    (4000, y_4000),
    (3000, y_3000),
)

for m, py in elev_levels:
  if 25 <= py <= H - 25:
    if m == 8000:
      for dx in range(line_start_x, W, 24):
        draw_back.ellipse(
            ((dx - 3, py - 3), (dx + 3, py + 3)), fill=(*ACCENT_RGB, 235)
        )
      draw_front.text(
          (label_x, py - text_offset_y),
          "8,000m",
          fill=(*ACCENT_RGB, 255),
          font=font_ev_tag,
          anchor="rb",
      )
    else:
      draw_back.line(
          ((line_start_x, py), (W, py)), fill=(255, 255, 255, 65), width=2
      )
      draw_front.text(
          (label_x, py - text_offset_y),
          f"{m:,}m",
          fill=(255, 255, 255, 215),
          font=font_scale,
          anchor="rb",
      )

# ลำดับการซ้อนภาพแบบ Daylight: ท้องฟ้าสีน้ำเงิน -> เส้น Grid -> ตัวภูเขา -> ตัวอักษร
# สร้างพื้นหลังท้องฟ้าไล่เฉดสี (เข้มด้านบน -> สว่างตรงขอบฟ้าด้านล่าง)
sky_top = np.array([5, 51, 117])  # น้ำเงินเข้มลึกด้านบน (#053375)
sky_horizon = np.array([91, 164, 230])  # ฟ้าใสสว่างตรงขอบฟ้า (#5BA4E6)

grad_y = np.linspace(0, 1, H)[:, None, None] ** 1.3
sky_array = (sky_top * (1 - grad_y) + sky_horizon * grad_y).astype(np.uint8)
sky_array = np.broadcast_to(sky_array, (H, W, 3))

bg_canvas = Image.fromarray(sky_array, mode="RGB").convert("RGBA")
composed = Image.alpha_composite(bg_canvas, grid_back_layer)
composed = Image.alpha_composite(composed, lines_rgba)

composed = Image.alpha_composite(bg_canvas, grid_back_layer)
composed = Image.alpha_composite(composed, lines_rgba)

# วาดป้ายชื่อยอดเขาลงบนเลเยอร์ด้านหน้าสุด
font_peak_everest = load_inter_font(74, bold=True)
font_peak_everest_sub = load_inter_font(46, bold=True)
font_peak_8k = load_inter_font(50, bold=True)
font_peak_sub = load_inter_font(38, bold=False)

label_adjust = {
    "Gaurishankar": (0, -90),
    "Menlungtse": (0, -90),
    "Cho Oyu": (0, -95),
    "Gyachung Kang": (0, -95),
    "Pumori": (-30, -85),
    "Ama Dablam": (-40, -140),
    "Nuptse": (-65, -135),
    "Mount Everest": (0, -145),
    "Lhotse": (135, -85),
    "Makalu": (-45, -110),
    "Chomo Lonzo": (85, -95),
}

if bbox:
  scale_ratio_x = W / float(crop_right - crop_left)
  for name, h_str, rx_raw, ry_raw, is_main in raw_peak_pixels:
    px = int((rx_raw - crop_left) * scale_ratio_x)
    py = int((ry_raw - crop_top) * scale_ratio_y)

    dx, dy = label_adjust.get(name, (0, -90))
    tx, ty = px + dx, py + dy

    elev_num = int(h_str.replace(",", "").replace(" m", ""))
    is_8k = elev_num >= 8000

    if is_main:
      f_use = font_peak_everest
      f_sub_use = font_peak_everest_sub
      line_col = (255, 255, 255, 255)
      title_col = (255, 255, 255, 255)
      sub_col = (224, 242, 254, 245)
      dot_r = 9
      line_w = 4
    elif is_8k:
      f_use = font_peak_8k
      f_sub_use = font_peak_sub
      line_col = (255, 255, 255, 210)
      title_col = (255, 255, 255, 245)
      sub_col = (224, 242, 254, 215)
      dot_r = 6
      line_w = 3
    else:
      f_use = font_peak_sub
      f_sub_use = font_peak_sub
      line_col = (255, 255, 255, 145)
      title_col = (255, 255, 255, 195)
      sub_col = (224, 242, 254, 175)
      dot_r = 5
      line_w = 2

    draw_front.ellipse(
        ((px - dot_r, py - dot_r), (px + dot_r, py + dot_r)), fill=line_col
    )
    draw_front.line(
        ((px, py - dot_r), (tx, ty + 52)), fill=line_col, width=line_w
    )

    draw_front.text((tx, ty - 28), name, fill=title_col, font=f_use, anchor="mm")
    draw_front.text(
        (tx, ty + 30), h_str, fill=sub_col, font=f_sub_use, anchor="mm"
    )

final_img = Image.alpha_composite(composed, text_front_layer).convert("RGB")

final_path = os.path.join(out_dir, "everest_daylight.png")
final_img.save(final_path)

if os.path.exists(raw_mesh_path):
  os.remove(raw_mesh_path)

print(f"Success! Saved Himalayan Daylight 7650x1650 image to: {final_path}")
