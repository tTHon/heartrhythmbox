import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import mpmath

# 1. คำนวณค่า zeta(0.5 + it) แบ่งช่วงเส้นประ (0 ถึง 24.6) และเส้นทึบ (24.6 ถึง 50)
mpmath.mp.dps = 15
t_dots = np.linspace(0, 24.6, 500)       # เส้นประจุดช่วงนอก
t_solid = np.linspace(24.6, 50, 500)  # เส้นทึบเกลียวชั้นใน

def get_zeta_coords(t_arr):
    re, im = [], []
    for t in t_arr:
        z = mpmath.zeta(0.5 + 1j * t)
        re.append(float(z.real))
        im.append(float(z.imag))
    return np.array(re), np.array(im)

x_d, y_d = get_zeta_coords(t_dots)
x_s, y_s = get_zeta_coords(t_solid)

# 2. ชุดสีโทนครีม - แดง (แดงเบอร์กันดีเข้ม -> แดงชาด -> แดงอิฐ)
bg_cream = '#F8F5EE'  # สีพื้นหลังครีมอุ่น (Warm Cream)
colors_upper = ['#590D16', '#8B1E24', '#B8293D', '#D9434E']  # ฝั่งบน (+y)
colors_lower = ['#3D080E', '#6E141A', '#9E2231', '#C23640']  # ฝั่งล่าง (-y)

cmap_upper = LinearSegmentedColormap.from_list("cream_red_upper", colors_upper)
cmap_lower = LinearSegmentedColormap.from_list("cream_red_lower", colors_lower)

# 3. ตั้งค่าหน้ากระดาษพื้นหลังสีครีม
fig, ax = plt.subplots(figsize=(20, 10), dpi=300)
fig.patch.set_facecolor(bg_cream)
ax.set_facecolor(bg_cream)

# 4. วาดเส้นแกน X, Y และวงกลมพิกัดขั้ว (Polar Grid) ให้เห็นชัดเจนขึ้นอย่างพอดี
ax.axhline(0, color='#B5AC9E', linewidth=1.1, alpha=0.85, zorder=1)
ax.axvline(0, color='#B5AC9E', linewidth=1.1, alpha=0.85, zorder=1)

for r in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
    circle = plt.Circle(
        (0, 0), r,
        color='#C2B9AA',
        fill=False,
        linewidth=0.85,
        linestyle=(0, (4, 4)),  # เส้นประสม่ำเสมอ 4pt เว้น 4pt
        alpha=0.75,
        zorder=1
    )
    ax.add_patch(circle)

# เส้นพิกัดตามองศาทุก 30 องศา (ข้ามแกนหลัก 0, 90, 180, 270 เพื่อไม่ให้วาดทับ)
max_r = 4.0  # รัศมีวงนอกสุด
for deg in range(0, 360, 30):
    if deg % 90 == 0:
        continue
    rad = np.deg2rad(deg)
    ax.plot(
        [0, max_r * np.cos(rad)],
        [0, max_r * np.sin(rad)],
        color='#C2B9AA',
        linewidth=0.75,
        linestyle=(0, (4, 4)),
        alpha=0.65,
        zorder=1
    )


# 5. วาดเส้นประจุด (Dotted) สีแดงเข้มชัดเจน ไม่กลืนพื้นหลัง
ax.scatter(x_d, y_d, c=t_dots, cmap=cmap_upper, s=12, alpha=1.0, edgecolors='none', zorder=2)
ax.scatter(x_d, -y_d, c=t_dots, cmap=cmap_lower, s=12, alpha=1.0, edgecolors='none', zorder=2)

# 6. วาดเส้นทึบคมชัด (Solid Line) ตรงแกนกลางทั้งฝั่งบนและล่าง
def add_crisp_line(x_arr, y_arr, t_arr, cmap, lw=2.2):
    points = np.column_stack([x_arr, y_arr])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, cmap=cmap, norm=plt.Normalize(t_arr.min(), t_arr.max()))
    lc.set_array(t_arr)
    lc.set_linewidth(lw)
    lc.set_capstyle('round')
    ax.add_collection(lc)

add_crisp_line(x_s, y_s, t_solid, cmap_upper)
add_crisp_line(x_s, -y_s, t_solid, cmap_lower)

# 7. จุดเน้นสีทองมัสตาร์ดที่จุดกำเนิด (0,0) และจุดเริ่มต้น t=0
ax.scatter([0], [0], color='#C59B27', s=55, zorder=5)
ax.scatter([x_d[0]], [0], color='#8B1E24', s=45, zorder=5)

# ปรับสัดส่วนแกนให้สมมาตรและซ่อนกรอบตัวเลข
ax.set_aspect('equal')
ax.set_xlim(-4, 6)
ax.set_ylim(-4, 4)
ax.axis('off')

# บันทึกภาพพื้นหลังครีม และแบบพื้นหลังใส (สำหรับนำไปวางซ้อนบนพื้นหลังครีมใน PowerPoint)
#plt.savefig('riemann_cream_red.png', facecolor=bg_cream, bbox_inches='tight', pad_inches=0.2, dpi=300)
plt.savefig('playground/Prime Number/riemann_cream_red.png', transparent=True, bbox_inches='tight', pad_inches=0.2, dpi=300)
#plt.show()
