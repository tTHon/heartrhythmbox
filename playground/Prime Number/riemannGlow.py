import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import mpmath

# 1. เพิ่มช่วง t จาก 34.5 เป็น 65 เพื่อให้ได้วงเกลียวซ้อนกัน 15 รอบ ดูมีมิติและซับซ้อนขึ้น
mpmath.mp.dps = 25
t_values = np.linspace(0, 65, 5000)

real_parts = []
imag_parts = []

for t in t_values:
    z = mpmath.zeta(0.5 + 1j * t)
    real_parts.append(float(z.real))
    imag_parts.append(float(z.imag))

x = np.array(real_parts)
y = np.array(imag_parts)

# แบ่งเส้นกราฟเป็นท่อนย่อยๆ
points = np.array([x, y]).T.reshape(-1, 1, 2) 
segments = np.concatenate([points[:-1], points[1:]], axis=1)

# 2. ชุดสีมงคลวันเสาร์ (แดงเข้ม -> แดงทับทิม -> ส้มทอง -> ทองสว่าง)
colors = ['#6E141A', '#D92638', '#F27D42', '#FFD166', '#FFF3B0']
custom_cmap = LinearSegmentedColormap.from_list("saturday_glow", colors)

# 3. ตั้งค่าพื้นหลังสีดำอมเทาเข้ม (#121215) เพื่อให้แสงสีทองและแดงเปล่งประกาย
fig, ax = plt.subplots(figsize=(35, 9), dpi=300)
bg_color = '#121215'
fig.patch.set_facecolor(bg_color)
ax.set_facecolor(bg_color)

# วาดเส้นแกน X, Y แบบเรืองแสงจางๆ
ax.axhline(0, color='#FFFFFF', linewidth=0.8, alpha=0.15, zorder=1)
ax.axvline(0, color='#FFFFFF', linewidth=0.8, alpha=0.15, zorder=1)

# 4. เทคนิคสร้างแสงฟุ้ง (Glow Effect) ด้วยการซ้อนเส้นหลายชั้นที่ความหนาและความโปร่งแสงต่างกัน
glow_layers = [
    (6.0, 0.04),  # แสงฟุ้งชั้นนอกสุด
    (7.0, 0.08),   # แสงฟุ้งชั้นกลาง
    (4.0, 0.18),   # แสงฟุ้งชั้นใน
    (1.0, 0.95)    # แกนเส้นกราฟหลักที่คมชัด
]

for lw, alpha in glow_layers:
    lc = LineCollection(segments, cmap=custom_cmap, norm=plt.Normalize(t_values.min(), t_values.max()))
    lc.set_array(t_values)
    lc.set_linewidth(lw)
    lc.set_alpha(alpha)
    lc.set_capstyle('round')
    ax.add_collection(lc)

# 5. เพิ่มจุดแสงสว่างที่จุดกำเนิด (0,0) จุดรวมของ Non-trivial Zeros
ax.scatter([0], [0], color='#FFF3B0', s=35, alpha=0.9, zorder=5)
ax.scatter([0], [0], color='#FFD166', s=180, alpha=0.25, zorder=4)

# ปรับกรอบภาพให้พอดีและซ่อนเส้นขอบ
ax.set_aspect('equal')
ax.set_xlim(-2.2, 4.8)
ax.set_ylim(-3.4, 3.4)
ax.axis('off')

plt.savefig('playground/Prime Number/riemann_polar_glow.png', facecolor=bg_color, bbox_inches='tight', pad_inches=0.2, dpi=300)
#plt.show()
