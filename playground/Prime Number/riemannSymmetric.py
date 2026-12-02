import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import mpmath

# 1. แบ่งช่วง t ให้ต่อกันพอดีเหมือนรูปตัวอย่าง (รวมทั้งหมด t = 0 ถึง 34.5)
mpmath.mp.dps = 15
t_dots = np.linspace(0, 24.6, 480)       # ช่วงแรก (0 ถึง 24.6): วาดเป็นเส้นประจุด
t_solid = np.linspace(24.6, 34.5, 2000)  # ช่วงหลัง (24.6 ถึง 34.5): วาดเป็นเส้นทึบเรืองแสง

def get_zeta_coords(t_arr):
    re, im = [], []
    for t in t_arr:
        z = mpmath.zeta(0.5 + 1j * t)
        re.append(float(z.real))
        im.append(float(z.imag))
    return np.array(re), np.array(im)

x_d, y_d = get_zeta_coords(t_dots)
x_s, y_s = get_zeta_coords(t_solid)

# 2. ชุดสีมงคลวันเสาร์ (แดงเข้ม -> แดงทับทิม -> ส้มทอง -> ทองสว่าง)
#colors_upper = ['#8B1E24', '#E63946', '#F4A261', '#FFD166']  # ฝั่งบวก (+y)
#colors_lower = ['#5C1018', '#B82535', '#E07A3F', '#F3D078']  # ฝั่งลบ (-y)

#colors_upper = ['#4A154B', '#9D4EDD', '#FF70A6', '#90E0EF']  # ม่วงเข้ม -> ม่วงสว่าง -> ชมพู -> ฟ้าอ่อน
#colors_lower = ['#2D0A31', '#7B2CBF', '#E05780', '#48CAE4']  # เงาสะท้อนโทนเข้มขึ้น

#colors_upper = ['#800F2F', '#C9184A', '#FF4D6D', '#FFCCD5']  # โทนแดง-ชมพู (ฝั่งบน)
#colors_lower = ['#03045E', '#0077B6', '#00B4D8', '#90E0EF']  # โทนน้ำเงิน-ฟ้า (ฝั่งล่าง)

colors_upper = ['#03045E', '#0077B6', '#00B4D8', '#CAF0F8']  # กรมท่า -> น้ำเงิน -> ฟ้าสด -> ฟ้าขาว
colors_lower = ['#02033B', '#005082', '#0096C7', '#90E0EF']  # เงาสะท้อนโทนลึก




cmap_upper = LinearSegmentedColormap.from_list("sat_upper", colors_upper)
cmap_lower = LinearSegmentedColormap.from_list("sat_lower", colors_lower)

# 3. ตั้งค่าพื้นหลังสีดำอมเทาเข้ม (#121215)
fig, ax = plt.subplots(figsize=(9, 9), dpi=300)
bg_color = '#121215'
fig.patch.set_facecolor(bg_color)
ax.set_facecolor(bg_color)

# วาดเส้นแกน X, Y บางๆ
ax.axhline(0, color='#FFFFFF', linewidth=0.8, alpha=0.25, zorder=1)
ax.axvline(0, color='#FFFFFF', linewidth=0.8, alpha=0.25, zorder=1)

# 4. วาดช่วงเส้นประจุด (t = 0 ถึง 24.6) ทั้งฝั่งบนและฝั่งล่าง
ax.scatter(x_d, y_d, c=t_dots, cmap=cmap_upper, s=14, alpha=0.9, edgecolors='none', zorder=2)
ax.scatter(x_d, -y_d, c=t_dots, cmap=cmap_lower, s=14, alpha=0.9, edgecolors='none', zorder=2)

# 5. วาดช่วงเส้นทึบเรืองแสง (t = 24.6 ถึง 34.5) ทั้งฝั่งบนและฝั่งล่าง
def add_glow_line(x_arr, y_arr, t_arr, cmap):
    points = np.column_stack([x_arr, y_arr])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    for lw, alpha in [
        (4.0, 0.08), 
        (2.0, 0.2), 
        (1.0, 0.95)
        ]:
        lc = LineCollection(segments, cmap=cmap, norm=plt.Normalize(t_arr.min(), t_arr.max()))
        lc.set_array(t_arr)
        lc.set_linewidth(lw)
        lc.set_alpha(alpha)
        lc.set_capstyle('round')
        ax.add_collection(lc)

add_glow_line(x_s, y_s, t_solid, cmap_upper)
add_glow_line(x_s, -y_s, t_solid, cmap_lower)

# 6. จุดเน้นที่จุดเริ่มต้น t=0 (-1.46, 0) และจุดศูนย์กลาง (0,0)
ax.scatter([x_d[0]], [0], color='#E63946', s=45, zorder=5)
ax.scatter([0], [0], color='#FFF3B0', s=35, zorder=5)

# ปรับกรอบภาพให้พอดีและสมมาตร
ax.set_aspect('equal')
ax.set_xlim(-1.8, 5.0)
ax.set_ylim(-3, 3)
ax.axis('off')

plt.savefig('playground/Prime Number/riemann_symmetric.png', facecolor='None', bbox_inches='tight', pad_inches=0.2, dpi=300)
#plt.show()
