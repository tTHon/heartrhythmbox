import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgba
import mpmath

# 1. คำนวณค่า zeta(0.5 + it)
mpmath.mp.dps = 15
t_dots = np.linspace(0, 24.6, 420)
t_solid = np.linspace(24.6, 48.0, 4500)

def get_zeta_coords(t_arr):
    re, im = [], []
    for t in t_arr:
        z = mpmath.zeta(0.5 + 1j * t)
        re.append(float(z.real))
        im.append(float(z.imag))
    return np.array(re), np.array(im)

x_d, y_d = get_zeta_coords(t_dots)
x_s, y_s = get_zeta_coords(t_solid)

# 2. ตั้งค่าหน้ากระดาษแนวนอน 16:9
bg_cream = '#F8F5EE'
fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
fig.patch.set_facecolor(bg_cream)
ax.set_facecolor(bg_cream)

# 3. ฟังก์ชันวาดเส้นกริดที่คำนวณความจาง (Gradient Alpha) ตามตำแหน่งแกน X โดยตรง
def add_fading_grid_line(x_pts, y_pts, hex_color, lw, max_alpha, dashed=True):
    if dashed:
        mask = (np.arange(len(x_pts) - 1) % 6) < 4
    else:
        mask = np.ones(len(x_pts) - 1, dtype=bool)

    points = np.column_stack([x_pts, y_pts])
    segments = np.stack([points[:-1], points[1:]], axis=1)[mask]
    mid_x = 0.5 * (segments[:, 0, 0] + segments[:, 1, 0])

    fade_factor = np.clip((15.0 - mid_x) / (15.0 - 1.0), 0.0, 1.0)
    alphas = max_alpha * (fade_factor ** 1.1)

    base_rgb = to_rgba(hex_color)[:3]
    rgba_colors = np.zeros((len(segments), 4))
    rgba_colors[:, :3] = base_rgb
    rgba_colors[:, 3] = alphas

    lc = LineCollection(segments, colors=rgba_colors, linewidths=lw, zorder=1)
    ax.add_collection(lc)

# วาดแกน X และ Y หลักแบบไล่จางลงทางขวา
x_axis_pts = np.linspace(-2.5, 15.0, 1000)
add_fading_grid_line(x_axis_pts, np.zeros_like(x_axis_pts), '#B5AC9E', lw=1.05, max_alpha=0.85, dashed=False)

y_axis_pts = np.linspace(-4.2, 3.3, 500)
add_fading_grid_line(np.zeros_like(y_axis_pts), y_axis_pts, '#B5AC9E', lw=1.05, max_alpha=0.85, dashed=False)

# วาดวงกลมพิกัดขั้ว
max_r = 15.0
theta_circle = np.linspace(0, 2 * np.pi, 800)
for r in np.arange(0.75, max_r, 0.75):
    cx = r * np.cos(theta_circle)
    cy = r * np.sin(theta_circle)
    add_fading_grid_line(cx, cy, '#C2B9AA', lw=0.85, max_alpha=0.75, dashed=True)

# วาดเส้นพิกัดตามองศาทุก 15 องศา
for deg in range(0, 360, 15):
    if deg % 90 == 0:
        continue
    rad = np.deg2rad(deg)
    r_pts = np.linspace(0, max_r, 600)
    rx = r_pts * np.cos(rad)
    ry = r_pts * np.sin(rad)
    add_fading_grid_line(rx, ry, '#C2B9AA', lw=0.8, max_alpha=0.70, dashed=True)

# 4. วาดตัวกราฟ Ribbon 3D สีแดง-ทอง
ribbon_colors = ['#3D070D', '#7A1620', '#C42838', '#E86A58', '#F5B86E']
cmap_ribbon = LinearSegmentedColormap.from_list("ribbon_3d", ribbon_colors)

def add_ribbon_line(x_arr, y_arr):
    points = np.column_stack([x_arr, y_arr])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    
    dist = np.sqrt(x_arr[:-1]**2 + y_arr[:-1]**2)
    ribbon_lw = 3.2 + (dist / 3.5) * 6.8

    dx = np.diff(x_arr)
    dy = np.diff(y_arr)
    angles = np.arctan2(dy, dx)
    light_angle = np.deg2rad(45)
    shading = 0.5 + 0.5 * np.sin(angles - light_angle)

    shadow_seg = segments + np.array([0.07, -0.09])
    ax.add_collection(LineCollection(shadow_seg, colors='#241214', linewidths=ribbon_lw * 1.15, alpha=0.14, zorder=3))

    lc_border = LineCollection(segments, colors='#4A0A11', linewidths=ribbon_lw, alpha=0.95, zorder=4)
    lc_border.set_capstyle('round')
    ax.add_collection(lc_border)

    lc_body = LineCollection(segments, cmap=cmap_ribbon, norm=plt.Normalize(0, 1), linewidths=ribbon_lw * 0.84, alpha=0.98, zorder=5)
    lc_body.set_array(shading)
    lc_body.set_capstyle('round')
    ax.add_collection(lc_body)

    lc_gloss = LineCollection(segments, colors='#FFE5A3', linewidths=ribbon_lw * 0.16, alpha=0.25, zorder=6)
    ax.add_collection(lc_gloss)

add_ribbon_line(x_s, y_s)
add_ribbon_line(x_s, -y_s)

import matplotlib.patheffects as path_effects

# 5. เพิ่มข้อความ CC2027 โค้งตามแนวเส้นริบบิ้น (ปรับขนาดใหญ่ขึ้น + ย้ายไปวางบนโซนสีแดงเข้ม)
def add_text_along_ribbon(x_arr, y_arr, text, start_idx, char_spacing=0.1, fontsize=9.0):
    dx = np.diff(x_arr)
    dy = np.diff(y_arr)
    arc_len = np.concatenate([[0], np.cumsum(np.sqrt(dx**2 + dy**2))])
    start_s = arc_len[start_idx]
    
    for i, char in enumerate(text):
        target_s = start_s + i * char_spacing
        idx = np.searchsorted(arc_len, target_s)
        if idx >= len(x_arr) - 1:
            break
            
        cx, cy = x_arr[idx], y_arr[idx]
        angle_deg = np.rad2deg(np.arctan2(y_arr[idx + 1] - y_arr[idx - 1], x_arr[idx + 1] - x_arr[idx - 1]))
        
        if angle_deg > 90:
            angle_deg -= 180
        elif angle_deg < -90:
            angle_deg += 180
            
        txt = ax.text(
            cx, cy, char,
            fontsize=fontsize,
            fontweight='bold',
            fontfamily='Inter',
            color='#FFF8E7',  # สีครีมขาวสว่าง
            #color='#3D070D',  # สีแดงเข้ม
            ha='center', va='center',
            rotation=angle_deg,
            zorder=8
        )
        # ใส่ขอบสีแดงเข้มรอบตัวอักษรบางๆ เพื่อให้ตัดกับพื้นริบบิ้นชัดเจน 100%
        txt.set_path_effects([
            path_effects.Stroke(linewidth=0.5, foreground='#ffffff'),
            path_effects.Normal()
        ])

# ย้ายตำแหน่งขึ้นไปช่วงโค้งบนที่เป็นสีแดงเข้ม (peak_idx - 240) และขยายขนาดตัวอักษร
#peak_idx = np.argmax(x_s)
#add_text_along_ribbon(x_s, y_s, "CC2027", start_idx=peak_idx +280, char_spacing=0.14, fontsize=7.8)

# หาจุดยอดสูงสุดด้านบนของวงโค้ง (ค่า Y มากที่สุด) โดยตรง
top_idx = np.argmax(y_s)

# วางคำว่า CC2027 กึ่งกลางยอดโค้งด้านบนสุดพอดี (ปรับเลข 75 เพื่อขยับซ้าย-ขวาได้ตามใจ)
add_text_along_ribbon(x_s, y_s, "CC2027", start_idx=top_idx - 75, char_spacing=0.14, fontsize=7.8)



# 6. วาดเส้นประจุดและจุดศูนย์กลาง
ax.scatter(x_d + 0.05, y_d - 0.06, color='#241214', s=34, alpha=0.14, edgecolors='none', zorder=3)
ax.scatter(x_d, y_d, color='#8B1E24', s=30, alpha=0.95, edgecolors='#F5B86E', linewidths=0.6, zorder=5)
ax.scatter(x_d + 0.05, -y_d - 0.06, color='#241214', s=34, alpha=0.14, edgecolors='none', zorder=3)
ax.scatter(x_d, -y_d, color='#8B1E24', s=30, alpha=0.95, edgecolors='#F5B86E', linewidths=0.6, zorder=5)

ax.scatter([0], [0], color='#4A0A11', s=180, alpha=0.45, zorder=6)
ax.scatter([0], [0], color='#D4A32B', s=110, edgecolors='#FFE5A3', linewidths=0.8, zorder=7)

# 7. ล็อกกรอบภาพ 16:9 และบันทึกไฟล์ตามพาธเดิมของคุณ
ax.set_aspect('equal')
ax.set_xlim(-2.4, 15.0)
ax.set_ylim(-4.2, 3.2)
ax.axis('off')

plt.savefig('playground/Prime Number/riemann_3d.png', transparent=True, bbox_inches='tight', pad_inches=0, dpi=300)
