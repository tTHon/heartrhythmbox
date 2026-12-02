import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import mpmath

# 1. ตั้งค่าความละเอียดและคำนวณค่า zeta(0.5 + it)
mpmath.mp.dps = 15
t_values = np.linspace(0, 65, 5000)

real_parts = []
imag_parts = []

for t in t_values:
    z = mpmath.zeta(0.5 + 1j * t)
    real_parts.append(float(z.real))
    imag_parts.append(float(z.imag))

x = np.array(real_parts)
y = np.array(imag_parts)

# 2. แบ่งเส้นกราฟออกเป็นท่อนย่อยๆ (Segments) เพื่อไล่เฉดสี
points = np.array([x, y]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)

# 3. สร้างชุดสีไล่เฉด (โทนสีมงคลวันเสาร์: แดงเข้ม -> แดงสว่าง -> ทอง)
colors = ['#8B1E24', '#E63946', '#F4A261', '#F3D078']
custom_cmap = LinearSegmentedColormap.from_list("saturday_luxury", colors)

# 4. ตั้งค่าหน้ากระดาษและสร้าง LineCollection
fig, ax = plt.subplots(figsize=(35, 9), dpi=300)
fig.patch.set_alpha(0.0)  # พื้นหลังโปร่งใส
ax.set_facecolor('none')

lc = LineCollection(segments, cmap=custom_cmap, norm=plt.Normalize(t_values.min(), t_values.max()))
lc.set_array(t_values)
lc.set_linewidth(2.5)
lc.set_capstyle('round')

# 5. วาดแกน X, Y บางๆ และเพิ่มเส้นกราฟไล่เฉดสีลงไป
ax.axhline(0, color='#A89984', linewidth=1.0, alpha=0.5, zorder=1)
ax.axvline(0, color='#A89984', linewidth=1.0, alpha=0.5, zorder=1)
ax.add_collection(lc)

# ปรับสัดส่วนแกนให้สมมาตรและซ่อนกรอบตัวเลข
ax.set_aspect('equal')
ax.set_xlim(-2.2, 4.8)
ax.set_ylim(-3.0, 3.0)
ax.axis('off')

# 6. บันทึกเป็นไฟล์ PNG พื้นหลังใส และ SVG
plt.savefig('playground/Prime Number/riemann_polar_gradient.png', transparent=True, bbox_inches='tight', pad_inches=0.1, dpi=300)
#plt.savefig('riemann_polar_gradient.svg', transparent=True, bbox_inches='tight', pad_inches=0.1)
#plt.show()
