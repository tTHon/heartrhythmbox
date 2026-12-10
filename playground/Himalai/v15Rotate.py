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
import math

# ==============================================================================
# เลือกชุดสี: "obsidian_gold" | "arctic_gold" | "midnight_amethyst" | "solar_horizon" | "glacial_ice" | "emerald_mint" | "crimson_ember"
# ==============================================================================
COLOR_THEME = "obsidian_gold"  # เปลี่ยนชื่อธีมที่นี่เพื่อสลับชุดสี

THEMES = {
        "arctic_gold": {
        "bg": (11, 17, 32),
        "cmap": [
            "#0c4a6e",
            "#0284c7",
            "#38bdf8",
            "#bae6fd",
            "#fef08a",
            "#f59e0b",
        ],
        "accent": "#facc15",
        "accent_rgb": (250, 204, 21),
        "title_main": "#fef08a",
    },
    "obsidian_gold": {
        "bg": (12, 13, 16),
        "cmap": [
            "#1e293b",
            "#475569",
            "#94a3b8",
            "#e2e8f0",
            "#facc15",
            "#d97706",
        ],
        "accent": "#facc15",
        "accent_rgb": (250, 204, 21),
        "title_main": "#fef08a",
    },
    "midnight_amethyst": {
        "bg": (14, 11, 28),
        "cmap": [
            "#311042",
            "#6d28d9",
            "#a78bfa",
            "#ddd6fe",
            "#fef08a",
            "#f59e0b",
        ],
        "accent": "#fde047",
        "accent_rgb": (253, 224, 71),
        "title_main": "#fef9c3",
    },
    "solar_horizon": {
        "bg": (15, 12, 26),
        "cmap": [
            "#1e1b4b",
            "#701a75",
            "#e11d48",
            "#fb923c",
            "#fde047",
            "#ffffff",
        ],
        "accent": "#fde047",
        "accent_rgb": (253, 224, 71),
        "title_main": "#fef9c3",
    },
    "glacial_ice": {
        "bg": (9, 18, 28),
        "cmap": [
            "#0f2942",
            "#0369a1",
            "#06b6d4",
            "#67e8f9",
            "#cffafe",
            "#ffffff",
        ],
        "accent": "#38bdf8",
        "accent_rgb": (56, 189, 248),
        "title_main": "#ffffff",
    },
    "emerald_mint": {
        "bg": (8, 20, 18),
        "cmap": [
            "#064e3b",
            "#059669",
            "#34d399",
            "#a7f3d0",
            "#ecfdf5",
            "#fde047",
        ],
        "accent": "#6ee7b7",
        "accent_rgb": (110, 231, 183),
        "title_main": "#a7f3d0",
    },
    "crimson_ember": {
        "bg": (18, 11, 24),
        "cmap": [
            "#4c1d95",
            "#be123c",
            "#f43f5e",
            "#fda4af",
            "#fde68a",
            "#ffffff",
        ],
        "accent": "#fb7185",
        "accent_rgb": (251, 113, 133),
        "title_main": "#ffe4e6",
    },
}
T = THEMES[COLOR_THEME]

# 1. โหลดข้อมูลพิกัดแนวกว้าง (วางตำแหน่งให้ Everest & Lhotse อยู่ทางฝั่งขวาของภาพ)
out_dir = os.path.dirname(os.path.abspath(__file__))
params = Topography.DEFAULT.copy()
params.update({
    "dem_type": "SRTMGL1",
    "south": 27.80,
    "north": 28.12,
    "west": 86.30,  # เริ่มจากทิศตะวันตกไกล (Gaurishankar / Cho Oyu) ทางฝั่งซ้าย
    "east": 87.22,  # จบเลย Lhotse / Makalu เล็กน้อย ทำให้ Everest อยู่ค่อนไปทางขวา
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
step_base = 5 # ความหนาแน่นของจุดโครงข่าย (ยิ่งน้อย ยิ่งละเอียด)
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

# ยอดเขาสำคัญเรียงจากซ้าย (ตะวันตก) -> ขวา (Everest & Lhotse)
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
    ("Makalu", "8,485 m", 87.0886, 27.8897, 8485, False),  # เพิ่มยอด Makalu ฝั่งขวา
    ("Chomo Lonzo", "7,804 m", 87.1053, 27.9472, 7804, False),  # เพิ่มยอด Chomo Lonzo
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

# 3. ตั้งค่าการเรนเดอร์ 51:11 (7650 x 1650 px) แบบ Full-Width Panorama
DPI = 150
W, H = 51 * DPI, 11 * DPI
fig = plt.figure(figsize=(51, 11), dpi=DPI, facecolor="#000000")
ax = fig.add_subplot(111, projection="3d", facecolor="#000000")

# ขยายขอบเขต Canvas ให้ล้นออกซ้าย-ขวา เพื่อให้ภูเขาเต็มเฟรมจากขอบซ้ายไปขอบขวา 100%
plt.subplots_adjust(left=-0.12, right=1.12, top=1.22, bottom=-0.22)
ax.set_axis_off()
ax.grid(False)
ax.set_proj_type("ortho")

custom_cmap = mcolors.LinearSegmentedColormap.from_list("theme_cmap", T["cmap"])
VMIN, VMAX = 4800, 8849
norm = mcolors.Normalize(vmin=VMIN, vmax=VMAX)

edge_colors = custom_cmap(norm(tri_z))
face_colors = custom_cmap(norm(tri_z))

# Subtle mesh/surface color separation:
# mesh lines are shifted slightly toward deep slate blue,
# while the surface keeps the original Glacier Crown color.
edge_tint = np.array(mcolors.to_rgb("#263B55"))
edge_mix = np.interp(
    tri_z,
    [4800, 7000, 8000, 8849],
    [0.22, 0.18, 0.08, 0.00],
)
edge_colors[:, :3] = (
    edge_colors[:, :3] * (1.0 - edge_mix[:, None])
    + edge_tint[None, :] * edge_mix[:, None]
)

# Keep the original transparency hierarchy.
# This changes hue/contrast, not overall brightness or glow.
base_edge_alpha = np.where(
    tri_z < 7800,
    np.clip(np.maximum((tri_z - 4800) / 4050, 0) * 0.45, 0.12, 0.40),
    np.clip((tri_z - 7500) / 1350, 0.68, 1.0),
)
edge_colors[:, 3] = base_edge_alpha * y_fade

base_face_alpha = np.where(
    tri_z < 7800,
    np.clip(np.maximum((tri_z - 4800) / 4050, 0) * 0.20, 0.04, 0.18),
    np.clip(((tri_z - 7600) / 1250) * 0.55, 0.20, 0.55),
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

# 4. ตั้งมุมกล้องมองตรงจากทิศใต้ (azim=-92) และบีบแกน Z ให้ฐาน 4,800m ชิดขอบล่างของภาพพอดี
gx_max_world = (params["east"] - params["west"]) * 100
gy_max_world = (params["north"] - params["south"]) * 111

ax.set_box_aspect((28.0, 2.5, 5.4))
ax.view_init(elev=-2, azim=-96)  # มองแนวขวางซ้าย-ขวา: Cho Oyu ซ้าย -> Everest/Lhotse ขวา
ax.set_xlim(2.0, gx_max_world - 2.0)
ax.set_ylim(2.0, gy_max_world - 2.0)
ax.set_zlim(3000, 9300)  # min height = 4,800m วางชิดขอบล่างของภาพพอดี

fig.canvas.draw()


def get_elev_pixel_y(elev_m):
  x2d, y2d, _ = proj3d.proj_transform(
      gx_max_world / 2.0, gy_max_world / 2.0, elev_m, ax.get_proj()
  )
  _, py_disp = ax.transData.transform((x2d, y2d))
  return int(H - py_disp)


y_8000 = get_elev_pixel_y(8000)
y_6000 = get_elev_pixel_y(6000)
y_5000 = get_elev_pixel_y(5000)
y_4000 = get_elev_pixel_y(4000)
y_3000 = get_elev_pixel_y(3000)

raw_mesh_path = os.path.join(out_dir, "temp_mesh_v14.png")
plt.savefig(raw_mesh_path, dpi=DPI, facecolor="#000000")

# 5. วาดเฉพาะป้ายชื่อยอดเขาในพิกัด 3D
for coll in list(ax.collections):
  coll.remove()

plt.rcParams["font.sans-serif"] = ("Inter", "Segoe UI", "Arial")
stem_offsets = {
    "Gaurishankar": 500,
    "Menlungtse": 500,
    "Cho Oyu": 420,
    "Gyachung Kang": 420,
    "Pumori": 450,
    "Nuptse": 680,
    "Mount Everest": 280,
    "Lhotse": 380,
    "Ama Dablam": 1550,
}

# คำนวณพิกัด Pixel 2D บนภาพดิบของยอดเขาแต่ละลูก (เพื่อนำไปวาดด้วย Pillow หลัง Resize)
raw_peak_pixels = []
for name, h_str, lon, lat, h_val, is_main in peaks_gps:
  x3d, y3d, z_pos = peak_exact_coords[name]
  x2d, y2d, _ = proj3d.proj_transform(x3d, y3d, z_pos, ax.get_proj())
  px_disp, py_disp = ax.transData.transform((x2d, y2d))
  raw_peak_pixels.append((name, h_str, int(px_disp), int(H - py_disp), is_main))

plt.close()  # ปิด Figure ทันที ไม่ต้องเซฟ temp_labels แล้ว


# 6. รวมเลเยอร์ + ครอปขยายภูเขาให้เต็มเฟรม 51:11 (Edge-to-Edge) + ตัวเลขชิดขอบซ้าย
lines_sharp = Image.open(raw_mesh_path).convert("RGB")

# --- หมุนเฉพาะตัวภูเขาให้เฉียงพุ่งขึ้น (เลขลบ = เอียงขึ้นไปทางขวา, เช่น -3 หรือ -4 องศา) ---
ROTATE_ANGLE = (
    4
)  # ปรับองศาได้ตามต้องการ (แนะนำช่วง -2.5 ถึง -5.0 เพื่อไม่ให้หลุดสเกลมากเกินไป)

# หมุนภาพภูเขาด้วยพื้นหลังสีดำสนิทก่อนนำไปบวกแสง Glow
lines_sharp = lines_sharp.rotate(
    ROTATE_ANGLE,
    resample=Image.Resampling.BICUBIC,
    expand=False,
    fillcolor=(0, 0, 0),
)

# หาขอบเขตพิกัด (Bounding Box) ของตัวภูเขาจริง เพื่อตัดพื้นที่ว่างสีดำรอบข้างออกทั้งหมด
gray_mask = lines_sharp.convert("L")
bbox = gray_mask.getbbox()  # (left, top, right, bottom) ของตัวภูเขาจริง

# คำนวณพิกัด Y ของระดับ 5,000m - 9,000m ก่อนครอป
y_9000_raw = get_elev_pixel_y(9000)
y_8000_raw = get_elev_pixel_y(8000)
y_7000_raw = get_elev_pixel_y(7000)
y_6000_raw = get_elev_pixel_y(6000)
y_5000_raw = get_elev_pixel_y(5000)
y_4000_raw = get_elev_pixel_y(4000)
y_3000_raw = get_elev_pixel_y(3000)

if bbox:
  bx1, by1, bx2, by2 = bbox
  crop_top = max(0, by1 - 190)
  crop_bot = min(H, y_3000_raw)
  crop_left = bx1
  crop_right = min(W, bx2)

  lines_cropped = lines_sharp.crop((crop_left, crop_top, crop_right, crop_bot))
  lines_sharp = lines_cropped.resize((W, H), Image.Resampling.LANCZOS)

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

# สร้างแสง Glow หลังขยายภาพให้คมชัดเต็มความละเอียด 7650x1650
glow_layer = lines_sharp.filter(ImageFilter.GaussianBlur(radius=8))
glow_layer = ImageEnhance.Brightness(glow_layer).enhance(0.42)

BG_RGB = T["bg"]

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


font_scale = load_inter_font(40, bold=False)
font_ev_tag = load_inter_font(44, bold=True)

label_x = W - 200
line_start_x = 3000
text_offset_y = 12

elev_levels = (
    (9000, y_9000),
    (8000, y_8000),
    (7000, y_7000),
    (6000, y_6000),
    (5000, y_5000),
    (4000, y_4000),
    (3000, y_3000),
)
# ประกาศฟังก์ชันหมุนพิกัด (วางไว้ก่อนหน้าลูปวาดเส้น Grid และป้ายชื่อ)
rad = math.radians(-ROTATE_ANGLE)
cx_img, cy_img = (W - 1) / 2.0, (H - 1) / 2.0

def rotate_point_exact(x, y):
  nx = cx_img + (x - cx_img) * math.cos(rad) - (y - cy_img) * math.sin(rad)
  ny = cy_img + (x - cx_img) * math.sin(rad) + (y - cy_img) * math.cos(rad)
  return int(round(nx)), int(round(ny))

#for m, py in elev_levels:
#  if 25 <= py <= H - 25:
#    if m == 8000:
      # วาดจุดไข่ปลา 8,000m ลงบนเลเยอร์ด้านหลัง (draw_back)
#      for dx in range(line_start_x, W, 24):
#        rx, ry = rotate_point_exact(dx, py)
#        rx, ry = int(round(rx)), int(round(ry))
#        if 0 <= rx <= W and 0 <= ry <= H:
#            draw_back.ellipse(
#            ((rx - 3, ry - 3), (rx + 3, ry + 3)), fill=(*T["accent_rgb"], 180)
#            )
      # วาดตัวเลข 8,000m ลงบนเลเยอร์ด้านหน้า (draw_front)
      #draw_front.text(
        #  (label_x, py - text_offset_y),
        #  "8,000m",
        #  fill=(*T["accent_rgb"], 255),
        #  font=font_ev_tag,
        #  anchor="rb",
      #)
    #else:
      # วาดเส้น Grid ปกติลงบนเลเยอร์ด้านหลัง (draw_back)
      #draw_back.line(
      #    ((line_start_x, py), (W, py)), fill=(148, 163, 184, 75), width=2
      #)
      # วาดตัวเลขสเกลลงบนเลเยอร์ด้านหน้า (draw_front)
      #draw_front.text(
      #    (label_x, py - text_offset_y),
      #    f"{m:,}m",
      #    fill=(148, 163, 184, 225),
      #    font=font_scale,
      #    anchor="rb",
      #)


# --- ลำดับการซ้อนภาพที่ถูกต้อง: พื้นหลัง -> เส้น Grid -> แสง Glow -> ตัวภูเขา -> ม่านเงา -> ตัวอักษร ---
bg_canvas = Image.new("RGBA", (W, H), (*BG_RGB, 255))
composed = Image.alpha_composite(bg_canvas, grid_back_layer).convert("RGB")
composed = ImageChops.add(composed, glow_layer)
composed = ImageChops.add(composed, lines_sharp)

# เพิ่ม Veil Shadow & Scanlines ตั้งแต่ 8,000m ลงไป
#VEIL_FOG_OPACITY = 140
#VEIL_LINE_OPACITY = 34
#veil_overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
#v_draw = ImageDraw.Draw(veil_overlay)

#for py in range(max(0, y_8000), H):
#  progress = (py - y_8000) / max(1, (H - y_8000))
#  fog_alpha = int(
#      np.clip((progress**0.9) * VEIL_FOG_OPACITY, 0, VEIL_FOG_OPACITY)
#  )
#  v_draw.line(((0, py), (W, py)), fill=(*BG_RGB, fog_alpha), width=1)

#for py in range(max(0, y_8000 + 10), H, 14):
#  progress = (py - y_8000) / max(1, (H - y_8000))
#  line_alpha = int(
#      np.clip(np.sin(progress * np.pi) * VEIL_LINE_OPACITY, 6, VEIL_LINE_OPACITY)
#  )
#  v_draw.line(((0, py), (W, py)), fill=(148, 163, 184, line_alpha), width=1)

#composed = Image.alpha_composite(composed.convert("RGBA"), veil_overlay)

# วาดป้ายชื่อยอดเขาลงบนเลเยอร์ด้านหน้าสุด (draw_front)
font_peak_everest = load_inter_font(56, bold=True)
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
    "Mount Everest": (0, -115),
    "Lhotse": (115, -85),
    "Makalu": (-45, -110),  # เยื้องซ้ายเล็กน้อย
    "Chomo Lonzo": (200, -95),  # เยื้องขวาหลบยอด Makalu
}

#วางฟังก์ชันคำนวณพิกัดหมุนจุดไว้ก่อนหน้า if bbox:
rad = math.radians(-ROTATE_ANGLE)
cx_img, cy_img = W / 2.0, (H-1) / 2.0

def rotate_point_exact(x, y):
  nx = cx_img + (x - cx_img) * math.cos(rad) - (y - cy_img) * math.sin(rad)
  ny = cy_img + (x - cx_img) * math.sin(rad) + (y - cy_img) * math.cos(rad)
  return int(round(nx)), int(round(ny))

# แปลงภาพภูเขาที่หมุนแล้วเป็นขาวดำเพื่อเช็กตำแหน่งปลายยอดแหลมจริงบนภาพ
gray_rotated = np.array(lines_sharp.convert("L"))

# ปรับขยับจุดปักหมุด (px, py) เฉพาะยอดที่ต้องการ (เช่น Makalu ขยับซ้าย -45px)
#peak_pin_offset = {
#    "Makalu": (0, 0), # ขยับซ้าย -500px, ขึ้นบน +150px
#    "Chomo Lonzo": (0, 0), # ขยับขวา +400px, ขึ้นบน +100px
#    }


if bbox:
  scale_ratio_x = W / float(crop_right - crop_left)
  for name, h_str, rx_raw, ry_raw, is_main in raw_peak_pixels:
    # 1. คำนวณพิกัดแบบทศนิยม (float) ก่อนหมุนเพื่อความแม่นยำสูงสุด
    px_f = (rx_raw - crop_left) * scale_ratio_x
    py_f = (ry_raw - crop_top) * scale_ratio_y

    # 2. หมุนพิกัดตามองศาภาพ
    px_rot, py_rot = rotate_point_exact(px_f, py_f)
    px, py = int(round(px_rot)), int(round(py_rot))

    # 3. Snap-to-Peak: สแกนหาจุดปลายยอดสว่างที่อยู่สูงที่สุดในรัศมี 28px รอบจุดหมุด
    r_search = 28
    x1, x2 = max(0, px - r_search), min(W, px + r_search + 1)
    y1, y2 = max(0, py - r_search), min(H, py + r_search + 1)
    patch = gray_rotated[y1:y2, x1:x2]

    # หาพิกเซลที่มีความสว่างเกินเกณฑ์ (เป็นเส้นตาข่ายภูเขา) แล้วเลือกจุดที่อยู่สูงที่สุด (y น้อยสุด)
    bright_ys, bright_xs = np.where(patch > 45)
    if len(bright_ys) > 0:
      top_idx = np.argmin(bright_ys)
      px = x1 + int(bright_xs[top_idx])
      py = y1 + int(bright_ys[top_idx])

    # 3. บวกค่า Offset ขยับหมุด Makalu
    #pin_dx, pin_dy = peak_pin_offset.get(name, (0, 0))
    #px += pin_dx
    #py += pin_dy

    dx, dy = label_adjust.get(name, (0, -90))
    tx, ty = px + dx, py + dy

    elev_num = int(h_str.replace(",", "").replace(" m", ""))
    is_8k = elev_num >= 8000

    if is_main:
      f_use = font_peak_everest
      #line_col = (*T["accent_rgb"], 200)
      #title_col = (*T["accent_rgb"],200)
      line_col = (226, 232, 240, 140)
      title_col = (248, 250, 252, 160)
      sub_col = (203, 213, 225, 160)
      #sub_col = (254, 240, 138, 230)
    elif is_8k:
      f_use = font_peak_8k
      line_col = (226, 232, 240,140)
      title_col = (248, 250, 252, 160)
      sub_col = (203, 213, 225, 160)
    else:
      f_use = font_peak_sub
      line_col = (148, 163, 184, 140)
      title_col = (148, 163, 184, 160)
      sub_col = (148, 163, 184, 160)
      #sub_col = (100, 116, 139, 190)

    draw_front.ellipse(((px - 6, py - 6), (px + 6, py + 6)), fill=line_col)
    draw_front.line(((px, py - 6), (tx, ty + 44)), fill=line_col, width=3)

    draw_front.text((tx, ty - 22), name, fill=title_col, font=f_use, anchor="mm")
    draw_front.text(
        (tx, ty + 24), h_str, fill=sub_col, font=font_peak_sub, anchor="mm"
    )

# แปะเลเยอร์ตัวอักษรทับเป็นชั้นสุดท้าย
final_img = Image.alpha_composite(
    composed.convert("RGBA"), text_front_layer
).convert("RGB")

final_path = os.path.join(out_dir, "everest_v15.png")
final_img.save(final_path)

if os.path.exists(raw_mesh_path):
  os.remove(raw_mesh_path)

print(f"Success! Saved True Full-Bleed 7650x1650 image to: {final_path}")
