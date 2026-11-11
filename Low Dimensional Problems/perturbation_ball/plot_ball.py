import numpy as np
import matplotlib.pyplot as plt
import scipy

from pert_ball import perturbation_ball

points = perturbation_ball(d=3, r=0.2, N=2000)

# Plotting
fig1 = plt.figure(figsize=(16,9))
ax1 = fig1.add_subplot(111, projection='3d')

# Plot each point
ax1.scatter(points[:, 0], points[:, 1], points[:,2], c="#00489e", marker='o', alpha=0.5)

# Set labels
ax1.set_xlabel("X")
ax1.set_ylabel("Y")
ax1.set_zlabel("Z")
ax1.set_title('3D Ball')

# Set aspect ratio
ax1.set_box_aspect([2,2,2])
# Set background color
# ax.set_facecolor('black')  # Change background color of the 3D plot
# fig.patch.set_facecolor('black')
# plt.savefig("3d_ball.png", dpi=300, bbox_inches='tight')



# Parameters
pert_norm = 0.2
d = 2
N = 1
saddle = np.array([0.0, 0.0])

# Generate perturbation
perturbed_vec = perturbation_ball(d, pert_norm, N)[0]
perturbed_point = saddle + perturbed_vec
points = perturbation_ball(d=3, r=pert_norm, N=600, rseed=143)

# Plot the perturbation circle
theta = np.linspace(0, 2 * np.pi, 200)
circle_x = 0.2 * np.cos(theta)
circle_y = 0.2 * np.sin(theta)

fig2, ax2 = plt.subplots(figsize=(12, 7))
ax2.plot(circle_x, circle_y, 'k--')
ax2.scatter(*saddle, s=100, c='magenta', marker='X', label='Saddle Point', zorder=2)
ax2.scatter(*perturbed_point, s=80, c='#FF6E3A', label='Perturbed Point', zorder=2)
ax2.scatter(points[:, 0], points[:, 1], c="#00489e", marker='o', s=40, alpha=0.3, label="Other Perturbation points", zorder=0)

# Add an arrow from saddle to perturbed point
# ax.arrow(saddle[0], saddle[1], perturbed_vec[0], perturbed_vec[1],
#          head_width=0.005, head_length=0.03, fc='#005745', ec='#005745', linewidth=1.0)

# Adjust vector length to account for arrow head
vector = np.array(perturbed_vec)
head_length = 0.02
vector_length = np.linalg.norm(vector)

if vector_length > head_length:
    adjusted_vector = vector * ((vector_length - head_length) / vector_length)
else:
    adjusted_vector = vector  # Don't adjust if too short

# Draw the corrected arrow
ax2.arrow(
    saddle[0], saddle[1],
    adjusted_vector[0], adjusted_vector[1],
    head_width=0.01, head_length=head_length,
    fc='#005745', ec='#005745', linewidth=1.0
)

# Visual settings
ax2.set_xlabel(r'$x$', fontsize=15)
ax2.set_ylabel(r'$y$', fontsize=15)
ax2.set_aspect('equal')
ax2.grid(True)
legend = ax2.legend(loc='lower right', fontsize=13)
legend.get_frame().set_facecolor("#FFFFFF")
legend.get_frame().set_edgecolor("#000000")
legend.get_frame().set_alpha(0.9)
ax2.set_xlim(-0.25, 0.25)
ax2.set_ylim(-0.25, 0.25)
ax2.tick_params(axis="x", labelsize=15)
ax2.tick_params(axis="y", labelsize=15)
# plt.savefig("perturbation_circle.png", dpi=300, bbox_inches='tight')
plt.show()