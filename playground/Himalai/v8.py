from datetime import datetime
import os
from bmi_topography import Topography
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import rasterio
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, generic_gradient_magnitude, sobel

# ==============================================================================
# เลือกชุดสีที่ต้องการตรงนี้: "arctic_gold" | "emerald_mint" | "crimson_ember" | "glacial_ice" | "solar_horizon"
# ==============================================================================
COLOR_THEME = "obsidian_gold"

THEMES = {
    "arctic_gold": {
        "bg": (11, 17, 32),
        "base_plane": "#050914",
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
        "base_plane": "#060709",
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
        "base_plane": "#070512",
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
        "base_plane": "#080612",
        "cmap": [
            "#1e1b4b",
            "#701a75",
            "#e11d48",
            "#fb923c",
            "#fde047",
            "#ffffff",
        ],
        "accent": "#fb923c",
        "accent_rgb": (251, 146, 60),
        "title_main": "#fed7aa",
    },
    "glacial_ice": {
        "bg": (9, 18, 28),
        "base_plane": "#040a12",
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
        "base_plane": "#040d0b",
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
        "base_plane": "#0b0610",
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

# 2. สร้างจุดโครงข่ายความละเอียดสูง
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

# ค้นหาจุดยอดสูงสุดจริง (Local Maximum) รอบพิกัด GPS
peaks_gps = [
    ("Ama Dablam", "6,812 m", 86.8614, 27.8619, 6812, False),
    ("Pumori", "7,161 m", 86.8281, 28.0147, 7161, False),
    ("Nuptse", "7,861 m", 86.8886, 27.9664, 7861, False),
    ("Mount Everest", "8,849 m", 86.9250, 27.9881, 8849, True),
    ("Lhotse", "8,516 m", 86.9336, 27.9617, 8516, False),
]

peak_exact_coords = {}
search_radius = 18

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

cx, cy = (x_pts.min() + x_pts.max()) / 2, (y_pts.min() + y_pts.max()) / 2
rx, ry = (x_pts.max() - x_pts.min()) / 2, (y_pts.max() - y_pts.min()) / 2
dist_norm = np.sqrt(((tri_x - cx) / rx) ** 2 + ((tri_y - cy) / ry) ** 2)
edge_fade = np.clip(1.25 - (dist_norm**1.8), 0.0, 1.0)

# 3. ตั้งค่าการเรนเดอร์ 3300 x 1350 (22:9)
DPI = 150
W, H = 22 * DPI, 9 * DPI
fig = plt.figure(figsize=(22, 9), dpi=DPI, facecolor="#000000")
ax = fig.add_subplot(111, projection="3d", facecolor="#000000")
plt.subplots_adjust(left=-0.05, right=1.15, top=1.16, bottom=-0.16)
ax.set_axis_off()
ax.grid(False)
ax.set_proj_type("ortho")

custom_cmap = mcolors.LinearSegmentedColormap.from_list("theme_cmap", T["cmap"])
VMIN, VMAX = 0, 8849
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
# --- สร้างผนังตัดขวางโปร่งแสง (Terrain Skirt) ลากจากขอบภูเขาลงมาแตะพื้นฐาน 0m ---
Z_BASE = 0  # ระดับฐานล่างสุด (0m = ระดับน้ำทะเล)

# ดึงเส้นขอบรอบนอกทั้ง 4 ด้านของตาราง DEM มาสร้างเป็นผนังแนวตั้ง
skirt_edges = [
    (np.zeros(nx), np.arange(nx)),  # ขอบบน
    (np.full(nx, ny - 1), np.arange(nx)),  # ขอบล่าง
    (np.arange(ny), np.zeros(ny)),  # ขอบซ้าย
    (np.arange(ny), np.full(ny, nx - 1)),  # ขอบขวา
]

for r_idx, c_idx in skirt_edges:
  # ลดความถี่ลงเล็กน้อยเพื่อให้เส้นผนังดูสะอาดตา
  r_sub, c_sub = r_idx[::6], c_idx[::6]
  lons_s, lats_s = rasterio.transform.xy(transform, r_sub, c_sub)
  xs = (np.array(lons_s) - params["west"]) * 100
  ys = (np.array(lats_s) - params["south"]) * 111
  zs = elev_smooth[r_sub.astype(int), c_sub.astype(int)]

# วาดเส้นแนวดิ่งจากสันขอบภูเขาลงมาแตะพื้นฐาน Z_BASE (ไล่ความจางลงด้านล่าง)
 # วาดเส้นแนวดิ่งจากสันขอบภูเขาลงมาแตะพื้นฐาน Z_BASE ให้มองเห็นชัดเจน
  for k in range(len(xs)):
    ax.plot(
        [xs[k], xs[k]],
        [ys[k], ys[k]],
        [Z_BASE, zs[k]],
        color="#64748b",
        lw=0.65,
        alpha=0.32,
    )
  # วาดเส้นขอบฐานล่างสุดที่ระดับ 0m
  ax.plot(
      xs, ys, np.full_like(zs, Z_BASE), color="#94a3b8", lw=0.9, alpha=0.45
  )

# 4. ตั้งมุมกล้อง
ax.set_box_aspect((2.7, 1.9, 2.15))
ax.view_init(elev=5, azim=-148)
ax.set_xlim(-2.5, 18.5)
ax.set_ylim(0.0, 21.5)
#ax.set_zlim(4200, 9200)
ax.set_zlim(0, 9000)  # ลดฐานลงมาที่ 4,200m เพื่อไม่ให้ปลายภูเขาทะลุพื้น

fig.canvas.draw()

# --- พิกัดเสาแกน Scale ที่ Detach ออกมาทางซ้าย (x = -1.8, y = 21.5) ---
DETACH_X = -1.8
GRID_LEFT_X = 0.0
GRID_BACK_Y = 21.5


def get_detached_axis_pixel(elev_m):
  x2d, y2d, _ = proj3d.proj_transform(
      DETACH_X, GRID_BACK_Y, elev_m, ax.get_proj()
  )
  px_disp, py_disp = ax.transData.transform((x2d, y2d))
  return int(px_disp), int(H - py_disp)


y_8000 = get_detached_axis_pixel(8000)[1]
y_6000 = get_detached_axis_pixel(6000)[1]
y_5000 = get_detached_axis_pixel(5000)[1]

raw_mesh_path = os.path.join(out_dir, "temp_mesh_v11.png")
plt.savefig(raw_mesh_path, dpi=DPI, facecolor="#000000")

# 5. วาดเลเยอร์ Base Plane เข้ม + 3D Grid + Detached Scale Axis + ป้ายชื่อฟอนต์ Inter
for coll in list(ax.collections):
  coll.remove()

gx_min, gx_max = 0.0, 18.5
gy_min, gy_max = 0.0, 21.5
#gz_min, gz_max = 4200, 9000  # ลดฐานลงมาที่ 4,200m เพื่อไม่ให้ปลายภูเขาทะลุพื้น
gz_min, gz_max = 0, 9000  # ลดฐานลงมาที่ 4,200m เพื่อไม่ให้ปลายภูเขาทะลุพื้น
grid_col = "#64748b"

# วาดกรอบเส้นขอบฐานให้เข้มชัดขึ้นแทนแผ่นทึบ (ไม่บังปลายภูเขา)
ax.plot(
    [gx_min, gx_max, gx_max, gx_min, gx_min],
    [gy_min, gy_min, gy_max, gy_max, gy_min],
    [gz_min, gz_min, gz_min, gz_min, gz_min],
    color="#94a3b8",
    lw=0.2,
    alpha=0.25,
)

# เส้นตารางบนพื้น Base Plane (เข้มชัดเจน alpha=0.32)
for x_val in np.linspace(gx_min, gx_max, 10):
  ax.plot(
      [x_val, x_val],
      [gy_min, gy_max],
      [gz_min, gz_min],
      color=grid_col,
      lw=0.7,
      alpha=0.32,
  )
for y_val in np.linspace(gy_min, gy_max, 10):
  ax.plot(
      [gx_min, gx_max],
      [y_val, y_val],
      [gz_min, gz_min],
      color=grid_col,
      lw=0.7,
      alpha=0.32,
  )


# ตารางผนังด้านหลังทั้ง 2 ด้าน
for z_val in range(5000, 9500, 1000):
  if z_val == 8000:
    continue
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

# เส้นประสี Accent (8,000m) บนผนัง 3D Grid ทั้ง 2 ด้าน + เชื่อมไปหาเสา Scale ที่ Detach ออกมา
ax.plot(
    [DETACH_X, gx_max],
    [gy_max, gy_max],
    [8000, 8000],
    color=T["accent"],
    lw=1.3,
    ls="--",
    alpha=0.80,
)
ax.plot(
    [gx_max, gx_max],
    [gy_min, gy_max],
    [8000, 8000],
    color=T["accent"],
    lw=1.3,
    ls="--",
    alpha=0.80,
)

# --- แก้ไขจุดที่ 1: เสาแกน Scale ที่ Detach ออกมาด้านซ้าย พร้อมเส้นเชื่อมจางๆ เข้ามุมตาราง ---
ax.plot(
    [DETACH_X, DETACH_X],
    [gy_max, gy_max],
    [gz_min, gz_max],
    color="#94a3b8",
    lw=1.1,
    alpha=0.65,
)
for z_val in range(5000, 9500, 1000):
  ax.plot(
      [DETACH_X, gx_min],
      [gy_max, gy_max],
      [z_val, z_val],
      color="#64748b",
      lw=0.6,
      ls=":",
      alpha=0.35,
  )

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


# --- แก้ไขจุดที่ 3 & 4: ยกป้าย Ama Dablam ให้ลอยพ้นโซนสว่าง และตั้งฟอนต์ Inter ---

plt.rcParams["font.sans-serif"] = ["Inter", "Segoe UI", "Arial"]
stem_offsets = {
    "Ama Dablam": 2150,  # ยกสูงขึ้นให้ลอยพ้นไหล่เขาสีขาวด้านหลัง อ่านง่าย 100%
    "Pumori": 420,
    "Nuptse": 600,
    "Mount Everest": 380,
    "Lhotse": 340,
}
for name, h_str, lon, lat, h_val, is_main in peaks_gps:
    x3d, y3d, z_pos = peak_exact_coords[name]
    stem_top = z_pos + stem_offsets[name]
    is_high_peak = h_val >= 8000
    line_col = (
        T["accent"] if is_main else ("#bae6fd" if is_high_peak else "#94a3b8")
    )
    title_col = (
        T["title_main"] if is_main else ("#f1f5f9" if is_high_peak else "#cbd5e1")
    )
    f_size = 14.5 if is_main else (11 if is_high_peak else 10)
    f_weight = "bold" if is_main else "medium"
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
    )
raw_labels_path = os.path.join(out_dir, "temp_labels_v11.png")
plt.savefig(raw_labels_path, dpi=DPI, transparent=True)
plt.close()

# 6. รวมเลเยอร์ + Veil Shadow + ตัวเลขสเกลฟอนต์ Inter
lines_sharp = Image.open(raw_mesh_path).convert("RGB")
labels_layer = Image.open(raw_labels_path).convert("RGBA")
glow_layer = lines_sharp.filter(ImageFilter.GaussianBlur(radius=8))
glow_layer = ImageEnhance.Brightness(glow_layer).enhance(0.50)
BG_RGB = T["bg"]
bg_canvas = Image.new("RGB", lines_sharp.size, BG_RGB)
composed = ImageChops.add(bg_canvas, glow_layer)
composed = ImageChops.add(composed, lines_sharp)
VEIL_START_ELEV = 8000
VEIL_FOG_OPACITY = 145
VEIL_LINE_OPACITY = 38
veil_overlay = Image.new("RGBA", composed.size, (0, 0, 0, 0))
v_draw = ImageDraw.Draw(veil_overlay)
px_per_1000m = y_5000 - y_6000
y_cutoff = int(y_5000 - ((VEIL_START_ELEV - 5000) / 1000.0) * px_per_1000m)
y_bottom = y_5000 + int(px_per_1000m * 0.8)  # หยุดม่านหมอกที่ระดับ ~4,200m ไม่บังฐาน 0m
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
        [(780, py), (W - 350, py)], fill=(148, 163, 184, line_alpha), width=1
    )
composed = Image.alpha_composite(composed.convert("RGBA"), veil_overlay)

# โหลดฟอนต์ Inter (รองรับทั้งที่ติดตั้งใน Windows และไฟล์ในโฟลเดอร์)
scale_overlay = Image.new("RGBA", composed.size, (0, 0, 0, 0))
draw = ImageDraw.Draw(scale_overlay)


def load_inter_font(size, bold=False):
    candidates = (
        [
            os.path.join(out_dir, "Inter-Bold.ttf"),
            "Inter-Bold.ttf",
            "Inter",
            "segoeui.ttf",
            "arialbd.ttf",
        ]
        if bold
        else [
            os.path.join(out_dir, "Inter-Regular.ttf"),
            "Inter-Regular.ttf",
            "Inter",
            "segoeui.ttf",
            "arial.ttf",
        ]
    )
    for f in candidates:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


font_scale = load_inter_font(20, bold=False)
font_ev_tag = load_inter_font(21, bold=True)
for m in range(0, 10000, 2000):
    px, py = get_detached_axis_pixel(m)
    if m == 8000:
        draw.line([(px - 12, py), (px, py)], fill=(*T["accent_rgb"], 240), width=2)
        draw.text(
            (px - 18, py),
            "8,000m",
            fill=(*T["accent_rgb"], 245),
            font=font_ev_tag,
            anchor="rm",
        )
    else:
        draw.line([(px - 10, py), (px, py)], fill=(203, 213, 225, 160), width=1)
        draw.text(
            (px - 18, py),
            f"{m:,}m",
            fill=(148, 163, 184, 210),
            font=font_scale,
            anchor="rm",
        )
final_img = Image.alpha_composite(composed, scale_overlay)
final_img = Image.alpha_composite(final_img, labels_layer).convert("RGB")
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
final_path = os.path.join(out_dir, f"everest_v8.png")
final_img.save(final_path)
for p in [raw_mesh_path, raw_labels_path]:
    if os.path.exists(p):
        os.remove(p)
print(f"Success! Saved to: {final_path}")